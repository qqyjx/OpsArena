"""
Action Space for Agent Interventions

Implements the action types from the experiment plan:
- RESTART: Restart a service (30s downtime)
- SCALE: Scale service replicas (10s per delta)
- RATELIMIT: Apply rate limiting (immediate)
- ROLLBACK: Rollback to previous version (20s)
- ISOLATE: Isolate service from traffic (immediate)
- CONFIG: Modify configuration parameter
- DIAGNOSE: Run diagnostics (5s, no side effect)
- NOOP: Observe and wait
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, Optional, List


class ActionType(Enum):
    RESTART = "RESTART"
    SCALE = "SCALE"
    RATELIMIT = "RATELIMIT"
    ROLLBACK = "ROLLBACK"
    ISOLATE = "ISOLATE"
    CONFIG = "CONFIG"
    DIAGNOSE = "DIAGNOSE"
    NOOP = "NOOP"


@dataclass
class Action:
    """Agent action with parameters"""
    action_type: ActionType
    service_id: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""  # Agent's reasoning for this action

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type.value,
            "service_id": self.service_id,
            "parameters": self.parameters,
            "reasoning": self.reasoning
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Action":
        return cls(
            action_type=ActionType(data["action_type"]),
            service_id=data.get("service_id"),
            parameters=data.get("parameters", {}),
            reasoning=data.get("reasoning", "")
        )

    def to_text(self) -> str:
        """Convert action to human-readable format"""
        if self.action_type == ActionType.NOOP:
            return "NOOP: Observe and wait"

        parts = [f"{self.action_type.value}"]
        if self.service_id:
            parts.append(f"service={self.service_id}")

        for key, value in self.parameters.items():
            parts.append(f"{key}={value}")

        action_str = " ".join(parts)
        if self.reasoning:
            action_str += f"\n  Reasoning: {self.reasoning}"

        return action_str

    def validate(self, available_services: List[str]) -> tuple[bool, str]:
        """Validate action parameters"""
        if self.action_type == ActionType.NOOP:
            return True, ""

        if not self.service_id:
            return False, "service_id is required for this action"

        if self.service_id not in available_services:
            return False, f"Unknown service: {self.service_id}"

        # Action-specific validation
        if self.action_type == ActionType.SCALE:
            delta = self.parameters.get("delta", 0)
            if not isinstance(delta, int) or delta == 0:
                return False, "SCALE requires non-zero integer 'delta' parameter"
            if abs(delta) > 10:
                return False, "SCALE delta cannot exceed 10"

        if self.action_type == ActionType.RATELIMIT:
            threshold = self.parameters.get("threshold")
            if threshold is not None and threshold <= 0:
                return False, "RATELIMIT threshold must be positive"

        if self.action_type == ActionType.CONFIG:
            if "param" not in self.parameters or "value" not in self.parameters:
                return False, "CONFIG requires 'param' and 'value' parameters"

        return True, ""


@dataclass
class ActionResult:
    """Result of executing an action"""
    success: bool
    action: Action
    execution_time: float  # seconds
    side_effects: List[str] = field(default_factory=list)
    message: str = ""
    metrics_delta: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "action": self.action.to_dict(),
            "execution_time": self.execution_time,
            "side_effects": self.side_effects,
            "message": self.message,
            "metrics_delta": self.metrics_delta
        }

    def to_text(self) -> str:
        """Convert result to human-readable format"""
        status = "✓ SUCCESS" if self.success else "✗ FAILED"
        lines = [
            f"Action Result: {status}",
            f"  Action: {self.action.action_type.value} on {self.action.service_id or 'N/A'}",
            f"  Execution time: {self.execution_time:.1f}s",
            f"  Message: {self.message}"
        ]

        if self.side_effects:
            lines.append("  Side effects:")
            for effect in self.side_effects:
                lines.append(f"    - {effect}")

        return "\n".join(lines)


class ActionExecutor:
    """Executes actions on the simulated environment"""

    # Action timing constants (from experiment plan)
    RESTART_DOWNTIME = 30.0
    SCALE_TIME_PER_REPLICA = 10.0
    ROLLBACK_TIME = 20.0
    DIAGNOSE_TIME = 5.0

    def __init__(self, simulator):
        self.simulator = simulator

    def execute(self, action: Action) -> ActionResult:
        """Execute an action and return the result"""
        # Validate action
        available_services = list(self.simulator.services.keys())
        valid, error_msg = action.validate(available_services)

        if not valid:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Invalid action: {error_msg}"
            )

        # Execute based on action type
        handler = getattr(self, f"_execute_{action.action_type.value.lower()}", None)
        if handler is None:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Unknown action type: {action.action_type}"
            )

        return handler(action)

    def _execute_restart(self, action: Action) -> ActionResult:
        """Execute RESTART action. Clears non-persistent faults targeting
        this service from the global fault_injector AND resets the service's
        own active_faults list — both were tracked separately and out-of-sync,
        which prevented `_is_system_healthy()` from ever returning True.
        """
        service = self.simulator.services.get(action.service_id)
        if not service:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Service not found: {action.service_id}"
            )

        downtime = service.restart(self.simulator.current_time)
        self.simulator.advance_time(downtime)

        side_effects = [
            f"Service {action.service_id} was offline for {downtime}s",
            f"Active connections were reset"
        ]

        cleared = []
        fi = getattr(self.simulator, "fault_injector", None)
        if fi is not None:
            # Clear any non-persistent fault whose target_services contains this service.
            for fid in list(fi.active_faults.keys()):
                f = fi.active_faults[fid]
                targets = getattr(f, "target_services", []) or []
                if action.service_id in targets and not getattr(f, "persistent", False):
                    fi.clear(fid)
                    cleared.append(fid)
        # Reset service-level fault list too (RESTART is a full process restart).
        service.active_faults = []
        # Bring service back to healthy if no global faults remain on it.
        from .services import ServiceState  # local import to avoid circular
        service.state = ServiceState.HEALTHY
        if cleared:
            side_effects.append(f"Cleared {len(cleared)} fault(s): {','.join(cleared)}")

        return ActionResult(
            success=True,
            action=action,
            execution_time=downtime,
            side_effects=side_effects,
            message=f"Service {action.service_id} restarted; {len(cleared)} fault(s) cleared"
        )

    def _execute_scale(self, action: Action) -> ActionResult:
        """Execute SCALE action"""
        service = self.simulator.services.get(action.service_id)
        if not service:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Service not found: {action.service_id}"
            )

        delta = action.parameters.get("delta", 1)
        old_replicas = service.config.replicas
        provisioning_time = service.scale(delta, self.simulator.current_time)
        new_replicas = service.config.replicas

        self.simulator.advance_time(provisioning_time)

        return ActionResult(
            success=True,
            action=action,
            execution_time=provisioning_time,
            side_effects=[
                f"Replicas changed: {old_replicas} -> {new_replicas}",
                f"Provisioning took {provisioning_time}s"
            ],
            message=f"Scaled {action.service_id} by {delta:+d} replicas"
        )

    def _execute_ratelimit(self, action: Action) -> ActionResult:
        """Execute RATELIMIT action"""
        service = self.simulator.services.get(action.service_id)
        if not service:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Service not found: {action.service_id}"
            )

        threshold = action.parameters.get("threshold")
        old_limit = service.config.rate_limit
        service.config.rate_limit = threshold

        side_effects = []
        if threshold:
            side_effects.append(f"Rate limit set to {threshold} req/s")
            side_effects.append("Excess requests will be queued or rejected")
        else:
            side_effects.append("Rate limiting disabled")

        return ActionResult(
            success=True,
            action=action,
            execution_time=0.1,  # Nearly instant
            side_effects=side_effects,
            message=f"Rate limit {'applied' if threshold else 'removed'} for {action.service_id}"
        )

    def _execute_rollback(self, action: Action) -> ActionResult:
        """Execute ROLLBACK action — clears CONFIG/DEPENDENCY/CERT-class
        faults targeting this service from the global fault_injector."""
        service = self.simulator.services.get(action.service_id)
        if not service:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Service not found: {action.service_id}"
            )

        cleared = []
        fi = getattr(self.simulator, "fault_injector", None)
        rollback_clearable = {"config_error", "dependency_failure", "cert_expiry",
                              "race_condition", "deadlock"}
        if fi is not None:
            for fid in list(fi.active_faults.keys()):
                f = fi.active_faults[fid]
                targets = getattr(f, "target_services", []) or []
                ftype = getattr(getattr(f, "fault_type", None), "value", "")
                if action.service_id in targets and ftype.lower() in rollback_clearable:
                    fi.clear(fid)
                    cleared.append(fid)
        service.active_faults = []
        from .services import ServiceState
        service.state = ServiceState.HEALTHY

        self.simulator.advance_time(self.ROLLBACK_TIME)

        return ActionResult(
            success=True,
            action=action,
            execution_time=self.ROLLBACK_TIME,
            side_effects=[
                f"Rolled back to previous version",
                f"Cleared {len(cleared)} config/dependency-related fault(s)"
            ],
            message=f"Rollback completed for {action.service_id}; {len(cleared)} fault(s) cleared"
        )

    def _execute_isolate(self, action: Action) -> ActionResult:
        """Execute ISOLATE action"""
        service = self.simulator.services.get(action.service_id)
        if not service:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Service not found: {action.service_id}"
            )

        # Mark service as isolated
        service.config.rate_limit = 0  # Block all traffic

        # Find dependent services
        dependents = self.simulator.get_dependents(action.service_id)

        side_effects = [
            f"All traffic to {action.service_id} blocked",
            f"Affected downstream services: {', '.join(dependents) if dependents else 'none'}"
        ]

        return ActionResult(
            success=True,
            action=action,
            execution_time=0.1,
            side_effects=side_effects,
            message=f"Service {action.service_id} isolated from traffic"
        )

    def _execute_config(self, action: Action) -> ActionResult:
        """Execute CONFIG action. Applies the requested change AND clears any
        CONFIG_ERROR-type fault targeting this service (the canonical 'fix
        config' semantic that the prior implementation forgot)."""
        service = self.simulator.services.get(action.service_id)
        if not service:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Service not found: {action.service_id}"
            )

        param = action.parameters.get("param")
        value = action.parameters.get("value")

        # Apply configuration change.
        #
        # 2026-07-24: the value is coerced to the existing attribute's type and
        # the action is rejected when that fails. Without this, an agent could
        # write an arbitrary string into a numeric field — e.g. CONFIG
        # param=replicas value=<word> — and the next metrics update crashed the
        # simulator (100 * load * replicas with replicas a str), taking the whole
        # training run down. Surfaced when GiGPO's group rollouts were made
        # genuinely independent and one of them explored that action. Valid
        # actions are unaffected, so previously released runs are unchanged.
        side_effects = []
        if param is not None and hasattr(service.config, param):
            old_value = getattr(service.config, param)
            coerced = value
            if old_value is not None and not isinstance(value, type(old_value)):
                if isinstance(old_value, bool):
                    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0", "yes", "no"):
                        coerced = value.strip().lower() in ("true", "1", "yes")
                    elif isinstance(value, (int, float)):
                        coerced = bool(value)
                    else:
                        return ActionResult(
                            success=False, action=action, execution_time=0,
                            message=f"Invalid value for {param}: {value!r} (expected bool)")
                else:
                    try:
                        coerced = type(old_value)(value)
                    except (TypeError, ValueError):
                        return ActionResult(
                            success=False, action=action, execution_time=0,
                            message=f"Invalid value for {param}: {value!r} "
                                    f"(expected {type(old_value).__name__})")
            setattr(service.config, param, coerced)
            side_effects.append(f"Config {param}: {old_value} -> {coerced}")
        elif param is not None:
            service.config.custom_params[param] = value
            side_effects.append(f"Custom param {param} set to {value}")

        # Clear CONFIG_ERROR faults on this service.
        cleared = []
        fi = getattr(self.simulator, "fault_injector", None)
        if fi is not None:
            for fid in list(fi.active_faults.keys()):
                f = fi.active_faults[fid]
                targets = getattr(f, "target_services", []) or []
                ftype = getattr(getattr(f, "fault_type", None), "value", "")
                if action.service_id in targets and ftype.lower() == "config_error":
                    fi.clear(fid)
                    cleared.append(fid)
        if cleared:
            from .services import ServiceState
            service.state = ServiceState.HEALTHY
            service.active_faults = []
            side_effects.append(f"Cleared {len(cleared)} config_error fault(s)")

        return ActionResult(
            success=True,
            action=action,
            execution_time=1.0,
            side_effects=side_effects,
            message=f"Configuration applied to {action.service_id}; {len(cleared)} fault(s) cleared"
        )

    def _execute_diagnose(self, action: Action) -> ActionResult:
        """Execute DIAGNOSE action"""
        service = self.simulator.services.get(action.service_id)
        if not service:
            return ActionResult(
                success=False,
                action=action,
                execution_time=0,
                message=f"Service not found: {action.service_id}"
            )

        self.simulator.advance_time(self.DIAGNOSE_TIME)

        # Gather diagnostic information
        diagnostics = {
            "service_state": service.state.value,
            "active_faults": len(service.active_faults),
            "restart_count": service.restart_count,
            "dependencies_status": {}
        }

        for dep_id in service.dependencies:
            dep_service = self.simulator.services.get(dep_id)
            if dep_service:
                diagnostics["dependencies_status"][dep_id] = dep_service.state.value

        return ActionResult(
            success=True,
            action=action,
            execution_time=self.DIAGNOSE_TIME,
            side_effects=[],
            message=f"Diagnostics for {action.service_id}: state={service.state.value}, faults={len(service.active_faults)}"
        )

    def _execute_noop(self, action: Action) -> ActionResult:
        """Execute NOOP action - just observe"""
        self.simulator.advance_time(1.0)  # Small time step

        return ActionResult(
            success=True,
            action=action,
            execution_time=1.0,
            side_effects=[],
            message="Observation step completed"
        )


# Action parsing utilities
def parse_action_from_text(text: str) -> Optional[Action]:
    """Parse an action from LLM text output"""
    text = text.strip().upper()

    # Try to find action type
    for action_type in ActionType:
        if text.startswith(action_type.value):
            # Parse parameters
            parts = text.split()
            params = {}
            service_id = None

            for part in parts[1:]:
                if "=" in part:
                    key, value = part.split("=", 1)
                    key = key.lower()
                    if key == "service" or key == "service_id":
                        service_id = value.lower()
                    else:
                        # Try to parse as number
                        try:
                            if "." in value:
                                params[key] = float(value)
                            else:
                                params[key] = int(value)
                        except ValueError:
                            params[key] = value.lower()

            return Action(
                action_type=action_type,
                service_id=service_id,
                parameters=params
            )

    return None
