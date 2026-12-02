"""
Core Simulator Engine for OpsArena

Implements the time-stepped simulation loop with:
- Service dependency graph management
- Resource management (CPU, memory, network)
- Health monitoring system (metrics, logs, traces)
- Fault injection and resolution tracking
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
import random
import uuid
import numpy as np
from enum import Enum

from .services import Service, ServiceState, ServiceMetrics, create_service, ServiceType
from .architecture import Architecture, ArchitectureTemplate, ArchitectureTemplateLibrary
from .faults import Fault, FaultInjector, FaultScenario, FaultType, FaultDifficulty
from .observation import Observation, LogEntry, TraceSpan, LogLevel, ObservationEncoder
from .actions import Action, ActionType, ActionResult, ActionExecutor


@dataclass
class SimulatorConfig:
    """Configuration for the simulator"""
    time_step: float = 1.0  # seconds per step
    max_steps: int = 100
    max_time: float = 600.0  # 10 minutes
    load_pattern: str = "constant"  # constant, wave, spike
    base_load: float = 0.5
    random_seed: Optional[int] = None
    # v6 anti-reward-hacking gate. When True, an episode is `resolved` only if
    # the agent also issued at least one DIAGNOSE action whose target was a
    # genuine root-cause service. Default False preserves v4/v5 numbers in
    # frozen result files.
    strict_resolution: bool = False
    # v6 reward-hack guard. When True and strict_resolution is on, the
    # time-efficiency bonus β·(T_max-T_resolve)/T_max is also gated by the
    # diagnose-before-fix check. Without it, a 1-step lucky fix still wins
    # because β·(T_max-1)/T_max > β·(T_max-4)/T_max even after resolved=False.
    gate_time_bonus_on_diagnose: bool = False
    # v6 minimum action floor. If set ≥1, an episode cannot terminate as
    # resolved unless at least this many *non-NOOP* actions were issued.
    # Closes the "NOOP-only ride" branch of the exploit space.
    min_active_actions_for_resolved: int = 0
    # Resolution criterion. Default (False): an episode counts as resolved only
    # if all services are healthy AND the fault injector holds no active fault
    # when the episode ends. True reproduces the criterion of the records
    # submitted with the paper: healthy services alone were enough, so an
    # episode that restarted the targets and then ran into the clock limit
    # (max_time) was counted as resolved while the fault was still active.
    legacy_clock_resolution: bool = False


@dataclass
class EpisodeResult:
    """Result of running an episode"""
    resolved: bool
    resolution_time: float
    total_steps: int
    collateral_count: int
    actions_taken: List[Action]
    final_state: Dict[str, ServiceState]
    trajectory: List[Dict[str, Any]]
    diagnosis_correct: bool = False
    outcome_score: float = 0.0


class Simulator:
    """
    Core simulation engine for OpsArena.

    Manages the microservice environment, fault injection,
    and agent interaction loop.
    """

    def __init__(self, config: Optional[SimulatorConfig] = None):
        self.config = config or SimulatorConfig()
        self.services: Dict[str, Service] = {}
        self.architecture: Optional[Architecture] = None
        self.fault_injector: Optional[FaultInjector] = None
        self.action_executor: Optional[ActionExecutor] = None
        self.observation_encoder = ObservationEncoder()

        # Simulation state
        self.current_time: float = 0.0
        self.current_step: int = 0
        self.episode_active: bool = False

        # Tracking
        self.logs: List[LogEntry] = []
        self.traces: List[TraceSpan] = []
        self.metrics_history: List[Dict[str, ServiceMetrics]] = []
        self.action_history: List[ActionResult] = []
        # v6 anti-hack tracking — set of root-cause service IDs the agent has
        # correctly probed via DIAGNOSE before any fix. Used by
        # `_strict_resolved_check` when `strict_resolution=True`.
        self._diag_hits_on_rootcause: set = set()
        # Snapshot of true root-cause service IDs for the current scenario.
        self._true_rootcause_services: set = set()

    def load_architecture(self, template: ArchitectureTemplate):
        """Load an architecture template into the simulator"""
        self.architecture = Architecture(template)
        self.services = self.architecture.services
        self.fault_injector = FaultInjector(self)
        self.action_executor = ActionExecutor(self)

    def reset(self, scenario: Optional[FaultScenario] = None) -> Observation:
        """Reset the simulator for a new episode"""
        self.current_time = 0.0
        self.current_step = 0
        self.episode_active = True

        # Reset logs and traces
        self.logs = []
        self.traces = []
        self.metrics_history = []
        self.action_history = []
        self._diag_hits_on_rootcause = set()
        self._true_rootcause_services = set()
        if scenario is not None:
            for fault in scenario.faults:
                for sid in (getattr(fault, "target_services", None) or []):
                    self._true_rootcause_services.add(sid)

        # Reset all services to healthy state
        for service in self.services.values():
            service.state = ServiceState.HEALTHY
            service.active_faults = []
            service.metrics = ServiceMetrics()
            service.restart_count = 0

        # Clear any active faults
        if self.fault_injector:
            self.fault_injector.clear_all()

        # Inject scenario faults if provided
        if scenario:
            for fault in scenario.faults:
                self.fault_injector.inject(fault)

            # Log the fault injection
            self._add_log(
                "simulator",
                LogLevel.WARNING,
                f"Fault scenario initiated: {scenario.name}",
                {"scenario_id": scenario.scenario_id}
            )

        # Update initial metrics
        self._update_all_services()

        return self._get_observation()

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        """
        Execute one step of the simulation.

        Returns:
            observation: Current system state
            reward: Immediate reward signal
            done: Whether episode is complete
            info: Additional information
        """
        if not self.episode_active:
            raise RuntimeError("Episode not active. Call reset() first.")

        # Execute action
        result = self.action_executor.execute(action)
        self.action_history.append(result)

        # v6 diagnose-before-fix tracking. A correct DIAGNOSE = ActionType is
        # DIAGNOSE AND the target service is one of the true root-cause
        # services injected at reset. Required for `strict_resolution`.
        if action.action_type == ActionType.DIAGNOSE and action.service_id:
            if action.service_id in self._true_rootcause_services:
                self._diag_hits_on_rootcause.add(action.service_id)

        # Log action
        self._add_log(
            "agent",
            LogLevel.INFO,
            f"Action executed: {action.action_type.value}",
            {"service_id": action.service_id, "success": result.success}
        )

        # Update simulation state
        self._update_all_services()
        self.current_step += 1

        # Check termination conditions
        done = self._check_done()
        reward = self._compute_reward(result)

        # Get observation
        observation = self._get_observation()

        info = {
            "action_result": result,
            "step": self.current_step,
            "time": self.current_time,
            "services_healthy": self._count_healthy_services(),
            "active_faults": len(self.fault_injector.active_faults) if self.fault_injector else 0
        }

        if done:
            self.episode_active = False
            info["episode_result"] = self._get_episode_result()

        return observation, reward, done, info

    def _update_all_services(self):
        """Update metrics for all services based on current load and faults"""
        load = self._get_current_load()

        for service in self.services.values():
            # Base update
            service.update_metrics(self.current_time, load)

            # Propagate issues from dependencies
            self._propagate_dependency_issues(service)

        # Record metrics snapshot
        metrics_snapshot = {
            svc_id: svc.metrics.to_dict()
            for svc_id, svc in self.services.items()
        }
        self.metrics_history.append(metrics_snapshot)

    def _propagate_dependency_issues(self, service: Service):
        """Propagate issues from upstream dependencies"""
        for dep_id in service.dependencies:
            dep_service = self.services.get(dep_id)
            if dep_service and dep_service.state in [ServiceState.DOWN, ServiceState.UNHEALTHY]:
                # Dependency issues cause errors
                service.metrics.error_rate = min(1.0, service.metrics.error_rate + 0.1)
                service.metrics.latency_p99 *= 1.5

    def _get_current_load(self) -> float:
        """Get current load based on pattern"""
        if self.config.load_pattern == "constant":
            return self.config.base_load
        elif self.config.load_pattern == "wave":
            # Sinusoidal load pattern
            period = 60.0  # 60 second period
            return self.config.base_load * (1 + 0.3 * np.sin(2 * np.pi * self.current_time / period))
        elif self.config.load_pattern == "spike":
            # Occasional load spikes
            if random.random() < 0.05:  # 5% chance of spike
                return min(1.0, self.config.base_load * 2)
            return self.config.base_load
        return self.config.base_load

    def _get_observation(self) -> Observation:
        """Construct current observation"""
        metrics = {
            svc_id: svc.metrics.to_dict()
            for svc_id, svc in self.services.items()
        }

        config = {
            svc_id: {
                "replicas": svc.config.replicas,
                "rate_limit": svc.config.rate_limit,
                "dependencies": svc.dependencies
            }
            for svc_id, svc in self.services.items()
        }

        # Generate alerts for anomalous services
        alerts = []
        for svc_id, svc in self.services.items():
            anomalies = svc.metrics.is_anomalous()
            for anomaly_type, is_anomalous in anomalies.items():
                if is_anomalous:
                    alerts.append({
                        "service_id": svc_id,
                        "type": anomaly_type,
                        "severity": "HIGH" if svc.state in [ServiceState.DOWN, ServiceState.UNHEALTHY] else "MEDIUM",
                        "message": f"{svc_id}: {anomaly_type}"
                    })

        return Observation(
            timestamp=self.current_time,
            metrics=metrics,
            logs=self.logs[-50:],  # Last 50 logs
            traces=self.traces[-20:],  # Last 20 traces
            config=config,
            alerts=alerts
        )

    def _check_done(self) -> bool:
        """Check if episode should terminate"""
        # Max steps reached
        if self.current_step >= self.config.max_steps:
            return True

        # Max time reached
        if self.current_time >= self.config.max_time:
            return True

        # All services healthy and no active faults
        if self._is_system_healthy() and len(self.fault_injector.active_faults) == 0:
            return True

        return False

    def _is_system_healthy(self) -> bool:
        """Check if all services are healthy"""
        for service in self.services.values():
            if service.state not in [ServiceState.HEALTHY, ServiceState.DEGRADED]:
                return False
            if service.metrics.error_rate > 0.05:
                return False
        return True

    def _count_healthy_services(self) -> int:
        """Count number of healthy services"""
        return sum(1 for s in self.services.values() if s.state == ServiceState.HEALTHY)

    def _compute_reward(self, action_result: ActionResult) -> float:
        """Compute immediate reward for the action"""
        reward = 0.0

        # Penalty for action failure
        if not action_result.success:
            reward -= 0.1

        # Reward for improving system health
        healthy_ratio = self._count_healthy_services() / len(self.services)
        reward += 0.1 * healthy_ratio

        # Penalty for collateral damage (side effects)
        reward -= 0.05 * len(action_result.side_effects)

        return reward

    def _get_episode_result(self) -> EpisodeResult:
        """Compute episode result statistics"""
        system_healthy = self._is_system_healthy()
        resolved = system_healthy
        if not getattr(self.config, "legacy_clock_resolution", False):
            resolved = resolved and len(self.fault_injector.active_faults) == 0
        diagnose_ok = True

        # v6 strict resolution: diagnose-before-fix invariant. Without this,
        # the agent can stumble into RESTART on the right service and pass
        # `_is_system_healthy()` in one step (J=1.285) — the exact reward-hack
        # path that wiped the v5 LoRA. See docs in SimulatorConfig.
        if getattr(self.config, "strict_resolution", False):
            # (a) at least one DIAGNOSE that hit a true root-cause service.
            diagnose_ok = (
                not self._true_rootcause_services
                or bool(
                    self._diag_hits_on_rootcause
                    & self._true_rootcause_services
                )
            )
            # (b) at least one non-NOOP action overall (kills NOOP-only ride).
            non_noop = sum(
                1 for r in self.action_history
                if r.action.action_type != ActionType.NOOP
            )
            min_active = max(
                1, int(getattr(self.config, "min_active_actions_for_resolved", 0))
            )
            active_ok = non_noop >= min_active
            resolved = resolved and diagnose_ok and active_ok

        # Count collateral damage
        collateral_count = sum(
            1 for s in self.services.values()
            if s.restart_count > 1 or s.state == ServiceState.DOWN
        )

        # Collect actions
        actions_taken = [r.action for r in self.action_history]

        # Final state
        final_state = {svc_id: svc.state for svc_id, svc in self.services.items()}

        # Build trajectory
        trajectory = []
        for i, result in enumerate(self.action_history):
            trajectory.append({
                "step": i,
                "action": result.action.to_dict(),
                "success": result.success,
                "message": result.message
            })

        # Compute outcome score (paper Eq. 3 form — preserved exactly).
        # J = α*resolved + β*(T_max-T_resolve)/T_max - λ*collateral
        alpha, beta, lambda_ = 1.0, 0.3, 0.5
        time_factor = (self.config.max_time - self.current_time) / self.config.max_time if resolved else 0
        # v6 length-cheat guard: even if we land resolved, the β·time bonus
        # alone still rewards 1-step lucky restarts over 4-step diagnose+fix
        # by ~0.045. Gating the time bonus on the diagnose-before-fix check
        # closes that gap while keeping Eq. 3's exact symbolic form (when the
        # flag is off, behavior is identical to v5).
        if getattr(self.config, "gate_time_bonus_on_diagnose", False):
            if not diagnose_ok:
                time_factor = 0
        outcome_score = alpha * int(resolved) + beta * time_factor - lambda_ * (collateral_count / len(self.services))

        return EpisodeResult(
            resolved=resolved,
            resolution_time=self.current_time,
            total_steps=self.current_step,
            collateral_count=collateral_count,
            actions_taken=actions_taken,
            final_state=final_state,
            trajectory=trajectory,
            diagnosis_correct=diagnose_ok,
            outcome_score=outcome_score
        )

    def advance_time(self, seconds: float):
        """Advance simulation time"""
        self.current_time += seconds

    def get_dependents(self, service_id: str) -> List[str]:
        """Get services that depend on the given service"""
        dependents = []
        for svc_id, svc in self.services.items():
            if service_id in svc.dependencies:
                dependents.append(svc_id)
        return dependents

    def _add_log(
        self,
        service_id: str,
        level: LogLevel,
        message: str,
        context: Optional[Dict[str, Any]] = None
    ):
        """Add a log entry"""
        log = LogEntry(
            timestamp=self.current_time,
            service_id=service_id,
            level=level,
            message=message,
            context=context or {}
        )
        self.logs.append(log)

    def _add_trace(
        self,
        service_id: str,
        operation: str,
        duration: float,
        status: str = "OK"
    ):
        """Add a trace span"""
        trace = TraceSpan(
            trace_id=str(uuid.uuid4())[:8],
            span_id=str(uuid.uuid4())[:8],
            parent_span_id=None,
            service_id=service_id,
            operation=operation,
            start_time=self.current_time - duration,
            end_time=self.current_time,
            status=status
        )
        self.traces.append(trace)


class OpsArenaEnvironment:
    """
    High-level environment interface for OpsArena benchmark.

    Manages the full set of 15 architectures and 1,080 scenarios.
    """

    def __init__(self, config: Optional[SimulatorConfig] = None):
        self.config = config or SimulatorConfig()
        self.simulator = Simulator(self.config)
        self.template_library = ArchitectureTemplateLibrary()

        # Generate all scenarios
        self.scenarios = self._generate_all_scenarios()
        self.current_scenario: Optional[FaultScenario] = None

    def _generate_all_scenarios(self) -> List[FaultScenario]:
        """Generate all 1,080 fault scenarios"""
        from .faults import FaultScenarioGenerator

        # Prepare architecture data for generator
        architectures = {}
        for template in self.template_library.get_all_templates():
            architectures[template.template_id] = {
                "services": template.get_service_ids(),
                "category": template.category.value
            }

        generator = FaultScenarioGenerator(architectures)
        return generator.generate_all_scenarios()

    def reset(self, scenario_id: Optional[str] = None) -> Tuple[Observation, FaultScenario]:
        """Reset environment with a specific or random scenario"""
        if scenario_id:
            scenario = next((s for s in self.scenarios if s.scenario_id == scenario_id), None)
            if not scenario:
                raise ValueError(f"Unknown scenario: {scenario_id}")
        else:
            scenario = random.choice(self.scenarios)

        self.current_scenario = scenario

        # Load the architecture
        template = self.template_library.get_template(scenario.architecture_id)
        if not template:
            raise ValueError(f"Unknown architecture: {scenario.architecture_id}")

        self.simulator.load_architecture(template)
        observation = self.simulator.reset(scenario)

        return observation, scenario

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        """Execute one step"""
        return self.simulator.step(action)

    def get_scenarios_by_difficulty(self, difficulty: FaultDifficulty) -> List[FaultScenario]:
        """Get scenarios filtered by difficulty"""
        return [s for s in self.scenarios if s.difficulty == difficulty]

    def get_train_test_split(
        self,
        held_out_fault_types: Optional[List[FaultType]] = None,
        held_out_architectures: Optional[List[str]] = None
    ) -> Tuple[List[FaultScenario], List[FaultScenario]]:
        """Get train/test split for generalization experiments"""
        held_out_fault_types = held_out_fault_types or [
            FaultType.MEMORY_LEAK,
            FaultType.DEADLOCK,
            FaultType.DNS_FAILURE,
            FaultType.CERT_EXPIRY
        ]
        held_out_architectures = held_out_architectures or [
            "ml_batch",
            "streaming_analytics",
            "hybrid_enterprise"
        ]

        train, test = [], []
        for scenario in self.scenarios:
            is_held_out = False

            for fault in scenario.faults:
                if fault.fault_type in held_out_fault_types:
                    is_held_out = True
                    break

            if scenario.architecture_id in held_out_architectures:
                is_held_out = True

            if is_held_out:
                test.append(scenario)
            else:
                train.append(scenario)

        return train, test

    @property
    def num_scenarios(self) -> int:
        return len(self.scenarios)

    @property
    def num_architectures(self) -> int:
        return len(self.template_library.templates)
