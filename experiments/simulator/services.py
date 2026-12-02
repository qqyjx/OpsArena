"""
Service Archetypes for Microservice Simulation

Implements 8 service types as specified in the experiment plan:
1. API Gateway - rate limiting, routing
2. Web Server - request handling, sessions
3. Database - connection pools, queries
4. Cache - Redis-like, TTL, eviction
5. Message Queue - Kafka-like, partitions, consumer groups
6. Load Balancer - round-robin, health checks
7. Worker - async processing, retries
8. ML Inference - batching, GPU simulation
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any, Set
import random
import numpy as np
from abc import ABC, abstractmethod


class ServiceType(Enum):
    API_GATEWAY = "api_gateway"
    WEB_SERVER = "web_server"
    DATABASE = "database"
    CACHE = "cache"
    MESSAGE_QUEUE = "message_queue"
    LOAD_BALANCER = "load_balancer"
    WORKER = "worker"
    ML_INFERENCE = "ml_inference"


@dataclass
class ServiceMetrics:
    """Per-service metrics for observation encoding"""
    latency_p50: float = 0.0
    latency_p99: float = 0.0
    error_rate: float = 0.0
    cpu_util: float = 0.0
    mem_util: float = 0.0
    requests_per_sec: float = 0.0
    queue_depth: int = 0
    connection_count: int = 0
    saturation: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "latency_p50": self.latency_p50,
            "latency_p99": self.latency_p99,
            "error_rate": self.error_rate,
            "cpu_util": self.cpu_util,
            "mem_util": self.mem_util,
            "requests_per_sec": self.requests_per_sec,
            "queue_depth": self.queue_depth,
            "connection_count": self.connection_count,
            "saturation": self.saturation
        }

    def is_anomalous(self, thresholds: Optional[Dict[str, float]] = None) -> Dict[str, bool]:
        """Check which metrics exceed anomaly thresholds"""
        default_thresholds = {
            "latency_p99": 500.0,  # ms
            "error_rate": 0.01,    # 1%
            "cpu_util": 0.85,      # 85%
            "mem_util": 0.90,      # 90%
            "saturation": 0.80     # 80%
        }
        thresholds = thresholds or default_thresholds

        return {
            "latency_high": self.latency_p99 > thresholds.get("latency_p99", 500),
            "error_high": self.error_rate > thresholds.get("error_rate", 0.01),
            "cpu_high": self.cpu_util > thresholds.get("cpu_util", 0.85),
            "mem_high": self.mem_util > thresholds.get("mem_util", 0.90),
            "saturated": self.saturation > thresholds.get("saturation", 0.80)
        }


@dataclass
class ServiceConfig:
    """Configuration for a service instance"""
    replicas: int = 1
    cpu_limit: float = 1.0  # cores
    mem_limit: float = 1024.0  # MB
    max_connections: int = 100
    timeout_ms: float = 30000.0
    rate_limit: Optional[float] = None  # requests/sec, None = no limit
    custom_params: Dict[str, Any] = field(default_factory=dict)


class ServiceState(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    DOWN = "down"
    STARTING = "starting"
    STOPPING = "stopping"


class Service(ABC):
    """Base class for all service types"""

    def __init__(
        self,
        service_id: str,
        service_type: ServiceType,
        config: Optional[ServiceConfig] = None,
        dependencies: Optional[List[str]] = None
    ):
        self.service_id = service_id
        self.service_type = service_type
        self.config = config or ServiceConfig()
        self.dependencies = dependencies or []

        # Runtime state
        self.state = ServiceState.HEALTHY
        self.metrics = ServiceMetrics()
        self.active_faults: List[str] = []
        self.restart_count = 0
        self.last_restart_time: Optional[float] = None

        # Simulation state
        self._base_latency = self._get_base_latency()
        self._base_error_rate = 0.001
        self._load_factor = 0.0

    @abstractmethod
    def _get_base_latency(self) -> float:
        """Return base latency in ms for this service type"""
        pass

    @abstractmethod
    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        """Process an incoming request and return response"""
        pass

    def update_metrics(self, sim_time: float, load: float = 1.0):
        """Update service metrics based on current state and load"""
        self._load_factor = load

        # Base metrics
        base_cpu = 0.2 + 0.5 * load
        base_mem = 0.3 + 0.4 * load

        # Apply fault effects
        fault_cpu_mult = 1.0
        fault_mem_mult = 1.0
        fault_latency_mult = 1.0
        fault_error_add = 0.0

        for fault_id in self.active_faults:
            # Faults increase resource usage and latency
            fault_cpu_mult *= 1.5
            fault_mem_mult *= 1.3
            fault_latency_mult *= 2.0
            fault_error_add += 0.05

        # Compute metrics
        self.metrics.cpu_util = min(1.0, base_cpu * fault_cpu_mult)
        self.metrics.mem_util = min(1.0, base_mem * fault_mem_mult)
        self.metrics.latency_p50 = self._base_latency * fault_latency_mult * (1 + load * 0.5)
        self.metrics.latency_p99 = self.metrics.latency_p50 * (2.0 + load)
        self.metrics.error_rate = min(1.0, self._base_error_rate + fault_error_add)
        self.metrics.requests_per_sec = 100 * load * self.config.replicas
        self.metrics.saturation = max(self.metrics.cpu_util, self.metrics.mem_util)

        # Update state based on metrics
        self._update_state()

    def _update_state(self):
        """Update service state based on current metrics"""
        if self.state in [ServiceState.STARTING, ServiceState.STOPPING]:
            return

        if self.metrics.error_rate > 0.5 or self.metrics.saturation > 0.99:
            self.state = ServiceState.DOWN
        elif self.metrics.error_rate > 0.1 or self.metrics.saturation > 0.95:
            self.state = ServiceState.UNHEALTHY
        elif self.metrics.error_rate > 0.01 or self.metrics.saturation > 0.80:
            self.state = ServiceState.DEGRADED
        else:
            self.state = ServiceState.HEALTHY

    def apply_fault(self, fault_id: str):
        """Apply a fault to this service"""
        if fault_id not in self.active_faults:
            self.active_faults.append(fault_id)

    def clear_fault(self, fault_id: str):
        """Clear a fault from this service"""
        if fault_id in self.active_faults:
            self.active_faults.remove(fault_id)

    def restart(self, sim_time: float) -> float:
        """Restart the service, returns downtime in seconds"""
        self.state = ServiceState.STARTING
        self.restart_count += 1
        self.last_restart_time = sim_time

        # Clear some faults on restart
        self.active_faults = [f for f in self.active_faults if "persistent" in f]

        downtime = 30.0  # Base 30 seconds downtime
        return downtime

    def scale(self, delta: int, sim_time: float) -> float:
        """Scale the service, returns provisioning time in seconds"""
        new_replicas = max(1, self.config.replicas + delta)
        provisioning_time = abs(delta) * 10.0
        self.config.replicas = new_replicas
        return provisioning_time

    def to_dict(self) -> Dict[str, Any]:
        """Serialize service state for observation"""
        return {
            "service_id": self.service_id,
            "service_type": self.service_type.value,
            "state": self.state.value,
            "metrics": self.metrics.to_dict(),
            "config": {
                "replicas": self.config.replicas,
                "cpu_limit": self.config.cpu_limit,
                "mem_limit": self.config.mem_limit,
                "rate_limit": self.config.rate_limit
            },
            "active_faults": len(self.active_faults),
            "dependencies": self.dependencies
        }


class APIGateway(Service):
    """API Gateway service with rate limiting and routing"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.API_GATEWAY, config, dependencies)
        self.routes: Dict[str, str] = {}  # path -> target service
        self.rate_limit_counters: Dict[str, int] = {}

    def _get_base_latency(self) -> float:
        return 5.0  # 5ms base latency

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        client_id = request.get("client_id", "unknown")

        # Rate limiting check
        if self.config.rate_limit:
            count = self.rate_limit_counters.get(client_id, 0)
            if count > self.config.rate_limit:
                return {"status": 429, "error": "Rate limit exceeded"}
            self.rate_limit_counters[client_id] = count + 1

        # Route to target
        path = request.get("path", "/")
        target = self.routes.get(path, self.dependencies[0] if self.dependencies else None)

        return {
            "status": 200,
            "routed_to": target,
            "latency_added": self._base_latency
        }


class WebServer(Service):
    """Web server handling HTTP requests and sessions"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.WEB_SERVER, config, dependencies)
        self.active_sessions: Dict[str, float] = {}  # session_id -> last_access

    def _get_base_latency(self) -> float:
        return 20.0  # 20ms base latency

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        session_id = request.get("session_id")

        if session_id:
            self.active_sessions[session_id] = sim_time

        # Simulate processing
        processing_time = self._base_latency * (1 + random.random() * 0.2)

        return {
            "status": 200,
            "processing_time": processing_time,
            "session_active": session_id is not None
        }


class Database(Service):
    """Database service with connection pools and query processing"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.DATABASE, config, dependencies)
        self.connection_pool_size = config.max_connections if config else 100
        self.active_connections = 0
        self.query_queue: List[Dict] = []

    def _get_base_latency(self) -> float:
        return 10.0  # 10ms base latency for simple queries

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        query_type = request.get("query_type", "select")

        # Connection pool check
        if self.active_connections >= self.connection_pool_size:
            self.query_queue.append(request)
            return {"status": 503, "error": "Connection pool exhausted", "queued": True}

        self.active_connections += 1

        # Query latency depends on type
        latency_multiplier = {
            "select": 1.0,
            "insert": 1.5,
            "update": 2.0,
            "delete": 1.5,
            "complex": 5.0
        }.get(query_type, 1.0)

        query_time = self._base_latency * latency_multiplier

        return {
            "status": 200,
            "query_time": query_time,
            "connections_used": self.active_connections
        }


class Cache(Service):
    """Redis-like cache with TTL and eviction"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.CACHE, config, dependencies)
        self.cache_size = 10000
        self.cache_entries: Dict[str, tuple] = {}  # key -> (value, expiry)
        self.hit_rate = 0.85

    def _get_base_latency(self) -> float:
        return 1.0  # 1ms base latency

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        operation = request.get("operation", "get")
        key = request.get("key", "")

        if operation == "get":
            hit = random.random() < self.hit_rate
            return {
                "status": 200,
                "hit": hit,
                "latency": self._base_latency if hit else self._base_latency * 0.5
            }
        elif operation == "set":
            ttl = request.get("ttl", 3600)
            self.cache_entries[key] = (request.get("value"), sim_time + ttl)
            return {"status": 200, "stored": True}

        return {"status": 400, "error": "Unknown operation"}


class MessageQueue(Service):
    """Kafka-like message queue with partitions"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.MESSAGE_QUEUE, config, dependencies)
        self.partitions = 8
        self.consumer_groups: Dict[str, Set[str]] = {}
        self.message_backlog: Dict[int, int] = {i: 0 for i in range(self.partitions)}

    def _get_base_latency(self) -> float:
        return 2.0  # 2ms base latency

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        operation = request.get("operation", "produce")

        if operation == "produce":
            partition = hash(request.get("key", "")) % self.partitions
            self.message_backlog[partition] += 1
            return {
                "status": 200,
                "partition": partition,
                "latency": self._base_latency
            }
        elif operation == "consume":
            partition = request.get("partition", 0)
            if self.message_backlog[partition] > 0:
                self.message_backlog[partition] -= 1
                return {"status": 200, "message": True}
            return {"status": 200, "message": None}

        return {"status": 400, "error": "Unknown operation"}


class LoadBalancer(Service):
    """Load balancer with round-robin and health checks"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.LOAD_BALANCER, config, dependencies)
        self.backend_health: Dict[str, bool] = {}
        self.round_robin_index = 0

    def _get_base_latency(self) -> float:
        return 1.0  # 1ms base latency

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        # Get healthy backends
        healthy_backends = [b for b, h in self.backend_health.items() if h]

        if not healthy_backends:
            healthy_backends = self.dependencies

        if not healthy_backends:
            return {"status": 503, "error": "No healthy backends"}

        # Round-robin selection
        backend = healthy_backends[self.round_robin_index % len(healthy_backends)]
        self.round_robin_index += 1

        return {
            "status": 200,
            "backend": backend,
            "latency": self._base_latency
        }


class Worker(Service):
    """Async worker for background processing"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.WORKER, config, dependencies)
        self.job_queue: List[Dict] = []
        self.processing_jobs: List[Dict] = []
        self.retry_count: Dict[str, int] = {}
        self.max_retries = 3

    def _get_base_latency(self) -> float:
        return 100.0  # 100ms base processing time

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        job_id = request.get("job_id", f"job_{sim_time}")

        # Check retry limit
        retries = self.retry_count.get(job_id, 0)
        if retries >= self.max_retries:
            return {"status": 500, "error": "Max retries exceeded", "job_id": job_id}

        self.job_queue.append({"job_id": job_id, "data": request, "queued_at": sim_time})

        return {
            "status": 202,
            "job_id": job_id,
            "queue_position": len(self.job_queue)
        }


class MLInference(Service):
    """ML inference service with batching and GPU simulation"""

    def __init__(self, service_id: str, config: Optional[ServiceConfig] = None,
                 dependencies: Optional[List[str]] = None):
        super().__init__(service_id, ServiceType.ML_INFERENCE, config, dependencies)
        self.batch_size = 32
        self.pending_requests: List[Dict] = []
        self.gpu_util = 0.0
        self.model_loaded = True

    def _get_base_latency(self) -> float:
        return 50.0  # 50ms base inference time

    def process_request(self, request: Dict[str, Any], sim_time: float) -> Dict[str, Any]:
        if not self.model_loaded:
            return {"status": 503, "error": "Model not loaded"}

        self.pending_requests.append(request)

        # Batch when we have enough requests
        if len(self.pending_requests) >= self.batch_size:
            batch_time = self._base_latency * 1.5  # Slight overhead for batching
            results = [{"prediction": random.random()} for _ in range(len(self.pending_requests))]
            self.pending_requests.clear()
            return {
                "status": 200,
                "batched": True,
                "batch_latency": batch_time,
                "results": results
            }

        return {
            "status": 202,
            "queued": True,
            "queue_size": len(self.pending_requests)
        }


# Factory function to create services
def create_service(
    service_id: str,
    service_type: ServiceType,
    config: Optional[ServiceConfig] = None,
    dependencies: Optional[List[str]] = None
) -> Service:
    """Factory function to create service instances"""
    service_classes = {
        ServiceType.API_GATEWAY: APIGateway,
        ServiceType.WEB_SERVER: WebServer,
        ServiceType.DATABASE: Database,
        ServiceType.CACHE: Cache,
        ServiceType.MESSAGE_QUEUE: MessageQueue,
        ServiceType.LOAD_BALANCER: LoadBalancer,
        ServiceType.WORKER: Worker,
        ServiceType.ML_INFERENCE: MLInference
    }

    service_class = service_classes.get(service_type)
    if service_class is None:
        raise ValueError(f"Unknown service type: {service_type}")

    return service_class(service_id, config, dependencies)
