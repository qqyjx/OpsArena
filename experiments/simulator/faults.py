"""
Fault Injection Library

Implements fault types from the experiment plan:
- Resource faults: CPU throttle, memory pressure, disk I/O
- Network faults: Latency, packet loss, partition
- Application faults: Exceptions, deadlocks, config errors
- Cascading scenarios: Compound fault chains

Total: 1,080 fault scenarios across 15 architectures
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Any, Optional, Callable
import random
import hashlib


def stable_hash(value: Any) -> int:
    """Process-independent hash: first 8 bytes of sha256(repr(value)), big-endian, unsigned.

    Python's built-in hash() of a str changes with PYTHONHASHSEED. This function
    does not, so one scenario id gives one instance in every process.
    """
    return int.from_bytes(hashlib.sha256(repr(value).encode("utf-8")).digest()[:8], "big")


class FaultType(Enum):
    # Resource faults
    CPU_THROTTLE = "cpu_throttle"
    MEMORY_PRESSURE = "memory_pressure"
    MEMORY_LEAK = "memory_leak"
    DISK_IO_SLOW = "disk_io_slow"
    DISK_FULL = "disk_full"

    # Network faults
    NETWORK_LATENCY = "network_latency"
    PACKET_LOSS = "packet_loss"
    NETWORK_PARTITION = "network_partition"
    DNS_FAILURE = "dns_failure"
    CONNECTION_TIMEOUT = "connection_timeout"

    # Application faults
    EXCEPTION_SPIKE = "exception_spike"
    DEADLOCK = "deadlock"
    CONFIG_ERROR = "config_error"
    DEPENDENCY_TIMEOUT = "dependency_timeout"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    CERT_EXPIRY = "cert_expiry"

    # Cascading faults
    CASCADE_RESOURCE = "cascade_resource"
    CASCADE_NETWORK = "cascade_network"
    CASCADE_MIXED = "cascade_mixed"


class FaultSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FaultDifficulty(Enum):
    EASY = "easy"        # Single-service, clear symptoms
    MEDIUM = "medium"    # Multi-service, dependencies
    HARD = "hard"        # Cascading, misleading symptoms


@dataclass
class Fault:
    """Definition of a fault that can be injected"""
    fault_id: str
    fault_type: FaultType
    severity: FaultSeverity
    target_services: List[str]
    parameters: Dict[str, Any] = field(default_factory=dict)
    duration: Optional[float] = None  # None = until resolved
    persistent: bool = False  # Survives restarts

    def get_effects(self) -> Dict[str, Any]:
        """Return the effects this fault has on service metrics"""
        base_effects = {
            FaultType.CPU_THROTTLE: {
                "cpu_util_add": 0.3 + 0.2 * (self.severity == FaultSeverity.HIGH),
                "latency_mult": 1.5
            },
            FaultType.MEMORY_PRESSURE: {
                "mem_util_add": 0.4 + 0.2 * (self.severity == FaultSeverity.HIGH),
                "error_rate_add": 0.02
            },
            FaultType.MEMORY_LEAK: {
                "mem_util_add": 0.01,  # Gradual increase
                "progressive": True
            },
            FaultType.NETWORK_LATENCY: {
                "latency_mult": 3.0 + 2.0 * (self.severity == FaultSeverity.HIGH),
            },
            FaultType.PACKET_LOSS: {
                "error_rate_add": 0.1 * (1 + (self.severity == FaultSeverity.HIGH)),
            },
            FaultType.NETWORK_PARTITION: {
                "error_rate_add": 0.9,
                "latency_mult": 10.0
            },
            FaultType.EXCEPTION_SPIKE: {
                "error_rate_add": 0.15,
                "latency_mult": 1.2
            },
            FaultType.DEADLOCK: {
                "error_rate_add": 0.3,
                "latency_mult": 5.0,
                "cpu_util_add": 0.2
            },
            FaultType.CONFIG_ERROR: {
                "error_rate_add": 0.25,
            },
            FaultType.DNS_FAILURE: {
                "error_rate_add": 0.8,
                "latency_mult": 20.0
            },
            FaultType.CERT_EXPIRY: {
                "error_rate_add": 0.95,
            }
        }

        return base_effects.get(self.fault_type, {})


@dataclass
class FaultScenario:
    """A complete fault scenario for testing"""
    scenario_id: str
    name: str
    description: str
    architecture_id: str
    difficulty: FaultDifficulty
    faults: List[Fault]
    ground_truth_root_cause: str
    plausible_root_causes: List[str]
    expected_resolution_steps: List[str]
    max_time: float = 600.0  # 10 minutes default

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "name": self.name,
            "description": self.description,
            "architecture_id": self.architecture_id,
            "difficulty": self.difficulty.value,
            "ground_truth_root_cause": self.ground_truth_root_cause,
            "plausible_root_causes": self.plausible_root_causes,
            "expected_resolution_steps": self.expected_resolution_steps,
            "max_time": self.max_time
        }


class FaultInjector:
    """Injects and manages faults in the simulation"""

    def __init__(self, simulator):
        self.simulator = simulator
        self.active_faults: Dict[str, Fault] = {}
        self.fault_history: List[Dict[str, Any]] = []

    def inject(self, fault: Fault) -> bool:
        """Inject a fault into the simulation"""
        if fault.fault_id in self.active_faults:
            return False  # Already active

        self.active_faults[fault.fault_id] = fault

        # Apply to target services
        for service_id in fault.target_services:
            service = self.simulator.services.get(service_id)
            if service:
                service.apply_fault(fault.fault_id)

        self.fault_history.append({
            "event": "inject",
            "fault_id": fault.fault_id,
            "time": self.simulator.current_time,
            "targets": fault.target_services
        })

        return True

    def clear(self, fault_id: str) -> bool:
        """Clear a fault from the simulation"""
        if fault_id not in self.active_faults:
            return False

        fault = self.active_faults.pop(fault_id)

        # Remove from target services
        for service_id in fault.target_services:
            service = self.simulator.services.get(service_id)
            if service:
                service.clear_fault(fault_id)

        self.fault_history.append({
            "event": "clear",
            "fault_id": fault_id,
            "time": self.simulator.current_time
        })

        return True

    def clear_all(self):
        """Clear all active faults"""
        for fault_id in list(self.active_faults.keys()):
            self.clear(fault_id)

    def get_active_faults(self) -> List[Fault]:
        """Return list of currently active faults"""
        return list(self.active_faults.values())


class FaultScenarioGenerator:
    """Generates the 1,080 fault scenarios for OpsArena"""

    # Fault type templates
    FAULT_TEMPLATES = {
        # Resource faults - Easy
        "resource_easy": [
            (FaultType.CPU_THROTTLE, FaultSeverity.MEDIUM, FaultDifficulty.EASY),
            (FaultType.MEMORY_PRESSURE, FaultSeverity.MEDIUM, FaultDifficulty.EASY),
            (FaultType.DISK_IO_SLOW, FaultSeverity.LOW, FaultDifficulty.EASY),
        ],
        # Resource faults - Medium
        "resource_medium": [
            (FaultType.MEMORY_LEAK, FaultSeverity.HIGH, FaultDifficulty.MEDIUM),
            (FaultType.DISK_FULL, FaultSeverity.HIGH, FaultDifficulty.MEDIUM),
            (FaultType.RESOURCE_EXHAUSTION, FaultSeverity.HIGH, FaultDifficulty.MEDIUM),
        ],
        # Network faults - Easy
        "network_easy": [
            (FaultType.NETWORK_LATENCY, FaultSeverity.MEDIUM, FaultDifficulty.EASY),
            (FaultType.PACKET_LOSS, FaultSeverity.LOW, FaultDifficulty.EASY),
        ],
        # Network faults - Medium
        "network_medium": [
            (FaultType.NETWORK_PARTITION, FaultSeverity.HIGH, FaultDifficulty.MEDIUM),
            (FaultType.DNS_FAILURE, FaultSeverity.HIGH, FaultDifficulty.MEDIUM),
            (FaultType.CONNECTION_TIMEOUT, FaultSeverity.MEDIUM, FaultDifficulty.MEDIUM),
        ],
        # Application faults - Easy
        "app_easy": [
            (FaultType.EXCEPTION_SPIKE, FaultSeverity.MEDIUM, FaultDifficulty.EASY),
            (FaultType.CONFIG_ERROR, FaultSeverity.MEDIUM, FaultDifficulty.EASY),
        ],
        # Application faults - Medium
        "app_medium": [
            (FaultType.DEADLOCK, FaultSeverity.HIGH, FaultDifficulty.MEDIUM),
            (FaultType.DEPENDENCY_TIMEOUT, FaultSeverity.HIGH, FaultDifficulty.MEDIUM),
            (FaultType.CERT_EXPIRY, FaultSeverity.CRITICAL, FaultDifficulty.MEDIUM),
        ],
        # Cascading faults - Hard
        "cascade_hard": [
            (FaultType.CASCADE_RESOURCE, FaultSeverity.CRITICAL, FaultDifficulty.HARD),
            (FaultType.CASCADE_NETWORK, FaultSeverity.CRITICAL, FaultDifficulty.HARD),
            (FaultType.CASCADE_MIXED, FaultSeverity.CRITICAL, FaultDifficulty.HARD),
        ],
    }

    def __init__(self, architectures: Dict[str, Any]):
        self.architectures = architectures
        self.scenarios: List[FaultScenario] = []

    def generate_all_scenarios(self) -> List[FaultScenario]:
        """Generate all 1,080 fault scenarios"""
        self.scenarios = []
        scenario_count = 0

        for arch_id, arch in self.architectures.items():
            services = arch.get("services", [])

            # Generate scenarios for each fault category
            for category, templates in self.FAULT_TEMPLATES.items():
                for fault_type, severity, difficulty in templates:
                    # Generate multiple variations per template
                    num_variations = self._get_variation_count(difficulty)

                    for var_idx in range(num_variations):
                        scenario = self._create_scenario(
                            arch_id=arch_id,
                            services=services,
                            fault_type=fault_type,
                            severity=severity,
                            difficulty=difficulty,
                            variation=var_idx,
                            scenario_idx=scenario_count
                        )
                        self.scenarios.append(scenario)
                        scenario_count += 1

        return self.scenarios

    def _get_variation_count(self, difficulty: FaultDifficulty) -> int:
        """Get number of variations based on difficulty"""
        return {
            FaultDifficulty.EASY: 3,
            FaultDifficulty.MEDIUM: 4,
            FaultDifficulty.HARD: 5
        }.get(difficulty, 3)

    def _create_scenario(
        self,
        arch_id: str,
        services: List[str],
        fault_type: FaultType,
        severity: FaultSeverity,
        difficulty: FaultDifficulty,
        variation: int,
        scenario_idx: int
    ) -> FaultScenario:
        """Create a single fault scenario"""

        # Determine target services based on difficulty
        if difficulty == FaultDifficulty.EASY:
            num_targets = 1
        elif difficulty == FaultDifficulty.MEDIUM:
            num_targets = min(2, len(services))
        else:  # HARD
            num_targets = min(3, len(services))

        # Select target services (deterministic based on variation)
        random.seed(stable_hash(f"{arch_id}_{fault_type.value}_{variation}"))
        target_services = random.sample(services, num_targets) if services else ["service_1"]

        # Create fault
        fault_id = f"fault_{scenario_idx}_{fault_type.value}"
        fault = Fault(
            fault_id=fault_id,
            fault_type=fault_type,
            severity=severity,
            target_services=target_services,
            persistent=difficulty == FaultDifficulty.HARD
        )

        # Generate scenario metadata
        scenario_id = f"scenario_{scenario_idx:04d}"
        name = f"{arch_id}_{fault_type.value}_{variation}"

        # Generate plausible root causes (for evaluation)
        plausible_causes = self._generate_plausible_causes(fault_type, target_services)

        # Expected resolution steps
        resolution_steps = self._generate_resolution_steps(fault_type, target_services)

        return FaultScenario(
            scenario_id=scenario_id,
            name=name,
            description=f"{fault_type.value} affecting {', '.join(target_services)} in {arch_id}",
            architecture_id=arch_id,
            difficulty=difficulty,
            faults=[fault],
            ground_truth_root_cause=f"{fault_type.value} on {target_services[0]}",
            plausible_root_causes=plausible_causes,
            expected_resolution_steps=resolution_steps,
            max_time=300.0 if difficulty == FaultDifficulty.EASY else 600.0
        )

    def _generate_plausible_causes(
        self,
        fault_type: FaultType,
        target_services: List[str]
    ) -> List[str]:
        """Generate list of plausible root causes"""
        causes = [f"{fault_type.value} on {target_services[0]}"]

        # Add related causes
        related = {
            FaultType.CPU_THROTTLE: ["high load", "resource contention", "noisy neighbor"],
            FaultType.MEMORY_PRESSURE: ["memory leak", "cache miss spike", "GC pressure"],
            FaultType.MEMORY_LEAK: ["memory pressure", "resource exhaustion"],
            FaultType.NETWORK_LATENCY: ["network congestion", "DNS slow", "routing issue"],
            FaultType.PACKET_LOSS: ["network partition", "NIC issues", "switch problem"],
            FaultType.EXCEPTION_SPIKE: ["code bug", "bad deploy", "config error"],
            FaultType.DEADLOCK: ["resource contention", "lock ordering", "timeout"],
            FaultType.CONFIG_ERROR: ["bad deploy", "env mismatch", "feature flag"],
        }

        for cause in related.get(fault_type, []):
            causes.append(f"{cause} on {target_services[0]}")

        return causes[:5]  # Limit to 5 causes

    def _generate_resolution_steps(
        self,
        fault_type: FaultType,
        target_services: List[str]
    ) -> List[str]:
        """Generate expected resolution steps"""
        primary_target = target_services[0]

        steps_map = {
            FaultType.CPU_THROTTLE: [
                f"DIAGNOSE {primary_target}",
                f"SCALE {primary_target} delta=2",
            ],
            FaultType.MEMORY_PRESSURE: [
                f"DIAGNOSE {primary_target}",
                f"RESTART {primary_target}",
            ],
            FaultType.MEMORY_LEAK: [
                f"DIAGNOSE {primary_target}",
                f"RESTART {primary_target}",
                f"SCALE {primary_target} delta=1",
            ],
            FaultType.NETWORK_LATENCY: [
                f"DIAGNOSE {primary_target}",
                f"ISOLATE {primary_target}",
            ],
            FaultType.PACKET_LOSS: [
                f"DIAGNOSE {primary_target}",
                f"RESTART {primary_target}",
            ],
            FaultType.EXCEPTION_SPIKE: [
                f"DIAGNOSE {primary_target}",
                f"ROLLBACK {primary_target}",
            ],
            FaultType.CONFIG_ERROR: [
                f"DIAGNOSE {primary_target}",
                f"ROLLBACK {primary_target}",
            ],
            FaultType.DEADLOCK: [
                f"DIAGNOSE {primary_target}",
                f"RESTART {primary_target}",
            ],
        }

        return steps_map.get(fault_type, [
            f"DIAGNOSE {primary_target}",
            f"RESTART {primary_target}"
        ])

    def get_scenarios_by_difficulty(
        self,
        difficulty: FaultDifficulty
    ) -> List[FaultScenario]:
        """Filter scenarios by difficulty"""
        return [s for s in self.scenarios if s.difficulty == difficulty]

    def get_held_out_scenarios(
        self,
        held_out_fault_types: Optional[List[FaultType]] = None,
        held_out_architectures: Optional[List[str]] = None
    ) -> tuple[List[FaultScenario], List[FaultScenario]]:
        """Split scenarios into train and held-out sets"""
        held_out_fault_types = held_out_fault_types or [
            FaultType.MEMORY_LEAK,
            FaultType.DEADLOCK,
            FaultType.DNS_FAILURE,
            FaultType.CERT_EXPIRY
        ]
        held_out_architectures = held_out_architectures or [
            "ml_serving_v2",
            "streaming_analytics",
            "hybrid_enterprise"
        ]

        train = []
        held_out = []

        for scenario in self.scenarios:
            is_held_out = False

            # Check fault types
            for fault in scenario.faults:
                if fault.fault_type in held_out_fault_types:
                    is_held_out = True
                    break

            # Check architectures
            if scenario.architecture_id in held_out_architectures:
                is_held_out = True

            if is_held_out:
                held_out.append(scenario)
            else:
                train.append(scenario)

        return train, held_out
