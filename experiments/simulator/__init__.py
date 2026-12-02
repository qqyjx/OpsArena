"""
OpsArena: Microservice Simulation Environment for AIOps Agent Training

This module implements the simulation environment described in the SandboxEvol paper.
It provides:
- Microservice topology simulation with realistic dependencies
- Fault injection library with 1,080 scenarios
- Observation and action interfaces for agent interaction
- Reward computation for EGPO training
"""

from .core import Simulator, SimulatorConfig
from .services import (
    Service, ServiceType, ServiceMetrics,
    APIGateway, WebServer, Database, Cache,
    MessageQueue, LoadBalancer, Worker, MLInference
)
from .architecture import Architecture, ArchitectureTemplate
from .faults import Fault, FaultType, FaultInjector, FaultScenario
from .observation import Observation, LogEntry, TraceSpan
from .actions import Action, ActionType, ActionResult

__version__ = "1.0.0"
__all__ = [
    "Simulator", "SimulatorConfig",
    "Service", "ServiceType", "ServiceMetrics",
    "APIGateway", "WebServer", "Database", "Cache",
    "MessageQueue", "LoadBalancer", "Worker", "MLInference",
    "Architecture", "ArchitectureTemplate",
    "Fault", "FaultType", "FaultInjector", "FaultScenario",
    "Observation", "LogEntry", "TraceSpan",
    "Action", "ActionType", "ActionResult"
]
