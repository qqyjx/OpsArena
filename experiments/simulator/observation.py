"""
Observation Encoding for Agent Interface

Implements the observation schema from the experiment plan:
- ServiceMetrics: latency, error rate, CPU/memory utilization, RPS
- LogEntry: structured log events
- TraceSpan: distributed tracing data
- Observation: combined system state
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
import json
from datetime import datetime


class LogLevel(Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass
class LogEntry:
    """Structured log entry"""
    timestamp: float
    service_id: str
    level: LogLevel
    message: str
    context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "service_id": self.service_id,
            "level": self.level.value,
            "message": self.message,
            "context": self.context
        }

    def to_text(self) -> str:
        """Convert to human-readable log line"""
        ts = datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S.%f")[:-3]
        ctx = " ".join(f"{k}={v}" for k, v in self.context.items()) if self.context else ""
        return f"[{ts}] [{self.level.value}] {self.service_id}: {self.message} {ctx}".strip()


@dataclass
class TraceSpan:
    """Distributed trace span"""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    service_id: str
    operation: str
    start_time: float
    end_time: float
    status: str  # "OK", "ERROR"
    tags: Dict[str, str] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "service_id": self.service_id,
            "operation": self.operation,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "tags": self.tags
        }


@dataclass
class Observation:
    """Complete system observation at a point in time"""
    timestamp: float
    metrics: Dict[str, Dict[str, float]]  # service_id -> metrics
    logs: List[LogEntry]
    traces: List[TraceSpan]
    config: Dict[str, Any]
    alerts: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "metrics": self.metrics,
            "logs": [log.to_dict() for log in self.logs],
            "traces": [trace.to_dict() for trace in self.traces],
            "config": self.config,
            "alerts": self.alerts
        }

    def to_text(self, max_logs: int = 20, max_traces: int = 10) -> str:
        """
        Convert observation to LLM-friendly text format.
        Uses hierarchical summarization as specified in the experiment plan.
        """
        lines = []

        # System Overview
        lines.append("=== SYSTEM OBSERVATION ===")
        lines.append(f"Timestamp: {datetime.fromtimestamp(self.timestamp).isoformat()}")
        lines.append("")

        # Alerts (highest priority)
        if self.alerts:
            lines.append("--- ACTIVE ALERTS ---")
            for alert in self.alerts:
                lines.append(f"⚠️  [{alert.get('severity', 'UNKNOWN')}] {alert.get('message', 'Unknown alert')}")
            lines.append("")

        # Service Metrics Summary
        lines.append("--- SERVICE METRICS ---")
        for service_id, metrics in self.metrics.items():
            status = self._get_service_status(metrics)
            lines.append(f"\n[{service_id}] Status: {status}")

            # Highlight anomalies
            anomalies = []
            if metrics.get("error_rate", 0) > 0.01:
                anomalies.append(f"error_rate={metrics['error_rate']:.2%}")
            if metrics.get("cpu_util", 0) > 0.85:
                anomalies.append(f"cpu={metrics['cpu_util']:.1%}")
            if metrics.get("mem_util", 0) > 0.90:
                anomalies.append(f"mem={metrics['mem_util']:.1%}")
            if metrics.get("latency_p99", 0) > 500:
                anomalies.append(f"p99={metrics['latency_p99']:.0f}ms")

            if anomalies:
                lines.append(f"  ⚠️  ANOMALIES: {', '.join(anomalies)}")

            lines.append(f"  latency: p50={metrics.get('latency_p50', 0):.1f}ms, p99={metrics.get('latency_p99', 0):.1f}ms")
            lines.append(f"  resources: cpu={metrics.get('cpu_util', 0):.1%}, mem={metrics.get('mem_util', 0):.1%}")
            lines.append(f"  traffic: {metrics.get('requests_per_sec', 0):.0f} rps, errors={metrics.get('error_rate', 0):.2%}")

        # Recent Logs
        lines.append("\n--- RECENT LOGS ---")
        error_logs = [log for log in self.logs if log.level in [LogLevel.ERROR, LogLevel.CRITICAL]]
        warning_logs = [log for log in self.logs if log.level == LogLevel.WARNING]

        if error_logs:
            lines.append("\nErrors:")
            for log in error_logs[-max_logs//2:]:
                lines.append(f"  {log.to_text()}")

        if warning_logs:
            lines.append("\nWarnings:")
            for log in warning_logs[-max_logs//2:]:
                lines.append(f"  {log.to_text()}")

        # Trace Summary
        if self.traces:
            lines.append("\n--- TRACE SUMMARY ---")
            error_traces = [t for t in self.traces if t.status == "ERROR"]
            slow_traces = [t for t in self.traces if t.duration_ms > 500]

            if error_traces:
                lines.append(f"Failed traces: {len(error_traces)}")
                for trace in error_traces[-max_traces//2:]:
                    lines.append(f"  trace_id={trace.trace_id[:8]} {trace.service_id}:{trace.operation} -> {trace.status}")

            if slow_traces:
                lines.append(f"Slow traces (>500ms): {len(slow_traces)}")
                for trace in slow_traces[-max_traces//2:]:
                    lines.append(f"  trace_id={trace.trace_id[:8]} {trace.service_id}:{trace.operation} {trace.duration_ms:.0f}ms")

        # Configuration State
        lines.append("\n--- CONFIGURATION ---")
        for service_id, svc_config in self.config.items():
            if isinstance(svc_config, dict):
                replicas = svc_config.get("replicas", 1)
                rate_limit = svc_config.get("rate_limit")
                rl_str = f", rate_limit={rate_limit}" if rate_limit else ""
                lines.append(f"  {service_id}: replicas={replicas}{rl_str}")

        return "\n".join(lines)

    def _get_service_status(self, metrics: Dict[str, float]) -> str:
        """Determine service health status from metrics"""
        error_rate = metrics.get("error_rate", 0)
        cpu_util = metrics.get("cpu_util", 0)
        mem_util = metrics.get("mem_util", 0)

        if error_rate > 0.5 or cpu_util > 0.99 or mem_util > 0.99:
            return "🔴 DOWN"
        elif error_rate > 0.1 or cpu_util > 0.95 or mem_util > 0.95:
            return "🟠 UNHEALTHY"
        elif error_rate > 0.01 or cpu_util > 0.80 or mem_util > 0.85:
            return "🟡 DEGRADED"
        else:
            return "🟢 HEALTHY"

    def get_anomalous_services(self) -> List[str]:
        """Return list of services showing anomalous behavior"""
        anomalous = []
        for service_id, metrics in self.metrics.items():
            if (metrics.get("error_rate", 0) > 0.01 or
                metrics.get("cpu_util", 0) > 0.85 or
                metrics.get("mem_util", 0) > 0.90 or
                metrics.get("latency_p99", 0) > 500):
                anomalous.append(service_id)
        return anomalous

    def get_dependency_chain(self, service_id: str, config: Dict[str, Any]) -> List[str]:
        """Get downstream dependency chain for a service"""
        chain = []
        visited = set()

        def dfs(svc_id: str):
            if svc_id in visited:
                return
            visited.add(svc_id)
            chain.append(svc_id)

            svc_config = config.get(svc_id, {})
            deps = svc_config.get("dependencies", [])
            for dep in deps:
                dfs(dep)

        dfs(service_id)
        return chain


class ObservationEncoder:
    """
    Encodes observations for LLM consumption.
    Implements hierarchical summarization with anomaly highlighting.
    """

    def __init__(
        self,
        max_context_tokens: int = 4096,
        anomaly_thresholds: Optional[Dict[str, float]] = None
    ):
        self.max_context_tokens = max_context_tokens
        self.anomaly_thresholds = anomaly_thresholds or {
            "latency_p99": 500.0,
            "error_rate": 0.01,
            "cpu_util": 0.85,
            "mem_util": 0.90
        }
        self.observation_history: List[Observation] = []
        self.window_size = 5  # Keep last 5 observations

    def encode(self, observation: Observation) -> str:
        """Encode observation to text, maintaining context window"""
        self.observation_history.append(observation)
        if len(self.observation_history) > self.window_size:
            self.observation_history.pop(0)

        # Current observation
        current_text = observation.to_text()

        # Add trend information if we have history
        if len(self.observation_history) > 1:
            trend_text = self._compute_trends()
            current_text += "\n\n" + trend_text

        return current_text

    def _compute_trends(self) -> str:
        """Compute metric trends over observation history"""
        lines = ["--- TRENDS ---"]

        # Compare latest to average of previous observations
        if len(self.observation_history) < 2:
            return ""

        latest = self.observation_history[-1]
        previous = self.observation_history[-2]

        for service_id in latest.metrics:
            if service_id not in previous.metrics:
                continue

            curr_metrics = latest.metrics[service_id]
            prev_metrics = previous.metrics[service_id]

            changes = []
            for metric in ["error_rate", "cpu_util", "latency_p99"]:
                curr_val = curr_metrics.get(metric, 0)
                prev_val = prev_metrics.get(metric, 0)

                if prev_val > 0:
                    pct_change = (curr_val - prev_val) / prev_val * 100
                    if abs(pct_change) > 20:  # Only report significant changes
                        direction = "↑" if pct_change > 0 else "↓"
                        changes.append(f"{metric} {direction}{abs(pct_change):.0f}%")

            if changes:
                lines.append(f"  {service_id}: {', '.join(changes)}")

        return "\n".join(lines) if len(lines) > 1 else ""
