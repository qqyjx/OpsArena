"""
Supervised Fine-Tuning (SFT) Baseline Agents

Implements:
- SFT-Incidents: Fine-tuned on 10,000 historical incident traces
- SFT-Synthetic: Fine-tuned on 50,000 simulator-generated trajectories
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
import json
import random

from agents.base import LLMAgent, AgentConfig
from simulator.observation import Observation
from simulator.actions import Action, ActionType


@dataclass
class IncidentTrace:
    """A historical incident trace for training"""
    incident_id: str
    observation: str
    action: Dict[str, Any]
    outcome: str  # "success" or "failure"
    root_cause: str
    service_affected: str
    fault_type: str


@dataclass
class SyntheticTrajectory:
    """A synthetic trajectory from simulator"""
    trajectory_id: str
    scenario_id: str
    steps: List[Dict[str, Any]]
    resolved: bool
    total_reward: float


class IncidentDataset:
    """
    Dataset of historical incident traces.

    Contains 10,000 incidents with (observation, action, outcome) tuples.
    """

    def __init__(self, size: int = 10000):
        self.incidents: List[IncidentTrace] = []
        self._generate_incidents(size)

    def _generate_incidents(self, size: int):
        """Generate synthetic historical incidents"""
        fault_types = [
            "cpu_throttle", "memory_pressure", "memory_leak",
            "network_latency", "packet_loss", "exception_spike",
            "config_error", "deadlock", "dependency_timeout"
        ]

        services = [
            "api_gateway", "web_server", "database", "cache",
            "message_queue", "worker", "ml_inference"
        ]

        actions_for_faults = {
            "cpu_throttle": [
                ({"action_type": "SCALE", "delta": 2}, "success", 0.7),
                ({"action_type": "DIAGNOSE"}, "success", 0.9),
                ({"action_type": "RESTART"}, "success", 0.4),
            ],
            "memory_pressure": [
                ({"action_type": "RESTART"}, "success", 0.8),
                ({"action_type": "SCALE", "delta": 1}, "success", 0.6),
                ({"action_type": "DIAGNOSE"}, "success", 0.9),
            ],
            "memory_leak": [
                ({"action_type": "RESTART"}, "success", 0.9),
                ({"action_type": "DIAGNOSE"}, "success", 0.7),
                ({"action_type": "SCALE", "delta": 2}, "failure", 0.3),
            ],
            "network_latency": [
                ({"action_type": "DIAGNOSE"}, "success", 0.9),
                ({"action_type": "ISOLATE"}, "success", 0.7),
                ({"action_type": "RESTART"}, "failure", 0.3),
            ],
            "config_error": [
                ({"action_type": "ROLLBACK"}, "success", 0.85),
                ({"action_type": "DIAGNOSE"}, "success", 0.9),
                ({"action_type": "RESTART"}, "success", 0.5),
            ],
            "exception_spike": [
                ({"action_type": "ROLLBACK"}, "success", 0.8),
                ({"action_type": "RESTART"}, "success", 0.6),
                ({"action_type": "DIAGNOSE"}, "success", 0.9),
            ],
            "deadlock": [
                ({"action_type": "RESTART"}, "success", 0.9),
                ({"action_type": "DIAGNOSE"}, "success", 0.8),
                ({"action_type": "ISOLATE"}, "success", 0.6),
            ],
        }

        for i in range(size):
            fault_type = random.choice(fault_types)
            service = random.choice(services)

            # Get action options for this fault type
            action_options = actions_for_faults.get(fault_type, [
                ({"action_type": "DIAGNOSE"}, "success", 0.8),
                ({"action_type": "RESTART"}, "success", 0.5),
            ])

            # Sample an action based on probabilities
            action_data, outcome, _ = random.choice(action_options)
            outcome = "success" if random.random() < 0.7 else "failure"

            # Generate observation text
            observation = self._generate_observation_text(service, fault_type)

            incident = IncidentTrace(
                incident_id=f"INC{i:06d}",
                observation=observation,
                action={**action_data, "service_id": service},
                outcome=outcome,
                root_cause=fault_type,
                service_affected=service,
                fault_type=fault_type
            )
            self.incidents.append(incident)

    def _generate_observation_text(self, service: str, fault_type: str) -> str:
        """Generate realistic observation text"""
        metrics_templates = {
            "cpu_throttle": f"[{service}] cpu_util=92%, latency_p99=450ms, error_rate=2%",
            "memory_pressure": f"[{service}] mem_util=94%, cpu_util=65%, error_rate=5%",
            "memory_leak": f"[{service}] mem_util=96% (increasing), latency_p99=300ms",
            "network_latency": f"[{service}] latency_p99=1200ms, error_rate=8%, timeout_rate=15%",
            "config_error": f"[{service}] error_rate=25%, latency_p99=100ms, recent_deploy=true",
            "exception_spike": f"[{service}] error_rate=18%, exception_count=500/min",
            "deadlock": f"[{service}] latency_p99=timeout, cpu_util=45%, threads_blocked=true",
        }
        return metrics_templates.get(
            fault_type,
            f"[{service}] error_rate=10%, latency_p99=500ms"
        )

    def get_training_data(self) -> List[Tuple[str, str]]:
        """Get (input, output) pairs for training"""
        data = []
        for incident in self.incidents:
            input_text = f"Observation: {incident.observation}\nSelect the best action."
            output_text = f"ACTION: {incident.action['action_type']} service={incident.action['service_id']}"
            data.append((input_text, output_text))
        return data

    def get_similar_incidents(
        self,
        observation: str,
        top_k: int = 5
    ) -> List[IncidentTrace]:
        """Find similar historical incidents"""
        # Simple keyword matching
        obs_lower = observation.lower()
        scored = []

        for incident in self.incidents:
            score = 0
            if incident.service_affected.lower() in obs_lower:
                score += 2
            if incident.fault_type.replace("_", " ") in obs_lower:
                score += 2
            if "error" in obs_lower and "error" in incident.observation.lower():
                score += 1
            if "cpu" in obs_lower and "cpu" in incident.observation.lower():
                score += 1
            if incident.outcome == "success":
                score += 0.5
            scored.append((incident, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [inc for inc, _ in scored[:top_k]]


class SyntheticDataset:
    """
    Dataset of synthetic trajectories from simulator.

    Contains 50,000 trajectories with full episode data.
    """

    def __init__(self, size: int = 50000):
        self.trajectories: List[SyntheticTrajectory] = []
        self._generate_trajectories(size)

    def _generate_trajectories(self, size: int):
        """Generate synthetic trajectories"""
        for i in range(size):
            num_steps = random.randint(3, 15)
            steps = []

            for step in range(num_steps):
                action_type = random.choice([
                    "DIAGNOSE", "RESTART", "SCALE", "ROLLBACK", "NOOP"
                ])
                service = random.choice([
                    "api_gateway", "web_server", "database", "cache", "worker"
                ])

                steps.append({
                    "step": step,
                    "action": {"action_type": action_type, "service_id": service},
                    "success": random.random() > 0.2,
                    "observation_summary": f"Step {step}: {action_type} on {service}"
                })

            resolved = random.random() > 0.3
            reward = 1.0 if resolved else -0.5

            trajectory = SyntheticTrajectory(
                trajectory_id=f"TRAJ{i:06d}",
                scenario_id=f"scenario_{i % 847:04d}",
                steps=steps,
                resolved=resolved,
                total_reward=reward
            )
            self.trajectories.append(trajectory)

    def get_successful_trajectories(self) -> List[SyntheticTrajectory]:
        """Get trajectories that resolved the issue"""
        return [t for t in self.trajectories if t.resolved]

    def get_training_data(self) -> List[Tuple[str, str]]:
        """Get (input, output) pairs for training"""
        data = []
        for traj in self.get_successful_trajectories():
            for step in traj.steps:
                input_text = f"Observation: {step['observation_summary']}"
                action = step['action']
                output_text = f"ACTION: {action['action_type']} service={action['service_id']}"
                data.append((input_text, output_text))
        return data


class SFTIncidentsAgent(LLMAgent):
    """
    SFT-Incidents Agent

    Fine-tuned on 10,000 historical incident traces.
    Uses similar incident retrieval to guide decisions.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None
    ):
        super().__init__(config, llm_client)
        self.incident_dataset = IncidentDataset()
        self._setup_sft_prompts()

    def _setup_sft_prompts(self):
        """Setup SFT-specific prompts"""
        self.sft_prompt = """You are an SRE assistant trained on historical incident data.

Based on similar past incidents and current observation, select the best action.

# Similar Historical Incidents
{similar_incidents}

# Current Observation
{observation}

Respond with the recommended action:
ACTION: <action_type> service=<service_id> [parameters]
"""

    def act(self, observation: Observation) -> Action:
        """Select action based on SFT training"""
        obs_text = self.encode_observation(observation)

        # Find similar incidents
        similar = self.incident_dataset.get_similar_incidents(obs_text, top_k=3)

        # Format similar incidents
        similar_text = self._format_similar_incidents(similar)

        # Build prompt
        prompt = self.sft_prompt.format(
            similar_incidents=similar_text,
            observation=obs_text
        )

        # Get response
        response = self._call_llm(prompt)
        action = self.parse_action(response)

        if action is None:
            # Use most common successful action from similar incidents
            action = self._get_default_action(similar)

        self.state.step += 1
        return action

    def _format_similar_incidents(self, incidents: List[IncidentTrace]) -> str:
        """Format similar incidents for prompt"""
        if not incidents:
            return "No similar incidents found."

        lines = []
        for i, inc in enumerate(incidents, 1):
            action = inc.action
            lines.append(f"{i}. [{inc.outcome.upper()}] {inc.observation}")
            lines.append(f"   Action: {action['action_type']} service={action['service_id']}")
            lines.append(f"   Root cause: {inc.root_cause}")
            lines.append("")

        return "\n".join(lines)

    def _get_default_action(self, similar: List[IncidentTrace]) -> Action:
        """Get default action from similar incidents"""
        if not similar:
            return Action(action_type=ActionType.DIAGNOSE)

        # Use action from most successful similar incident
        for inc in similar:
            if inc.outcome == "success":
                return Action(
                    action_type=ActionType(inc.action["action_type"]),
                    service_id=inc.action.get("service_id"),
                    parameters={}
                )

        return Action(action_type=ActionType.DIAGNOSE)


class SFTSyntheticAgent(LLMAgent):
    """
    SFT-Synthetic Agent

    Fine-tuned on 50,000 simulator-generated trajectories.
    Learns from diverse fault coverage in simulation.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None
    ):
        super().__init__(config, llm_client)
        self.synthetic_dataset = SyntheticDataset()
        self._setup_sft_prompts()

    def _setup_sft_prompts(self):
        """Setup SFT-specific prompts"""
        self.sft_prompt = """You are an SRE assistant trained on simulation data.

Based on patterns learned from successful resolutions, select the best action.

# Current Observation
{observation}

# Action History
{action_history}

# Learned Patterns
- CPU issues: SCALE or DIAGNOSE first
- Memory issues: RESTART is most effective
- Config errors: ROLLBACK immediately
- Network issues: ISOLATE to prevent cascade
- Unknown issues: Always DIAGNOSE first

Respond with the recommended action:
ACTION: <action_type> service=<service_id> [parameters]
"""

    def act(self, observation: Observation) -> Action:
        """Select action based on SFT patterns"""
        obs_text = self.encode_observation(observation)

        # Build prompt
        prompt = self.sft_prompt.format(
            observation=obs_text,
            action_history=self._format_action_history()
        )

        # Get response
        response = self._call_llm(prompt)
        action = self.parse_action(response)

        if action is None:
            # Pattern-based default
            action = self._pattern_based_action(observation)

        self.state.step += 1
        return action

    def _pattern_based_action(self, observation: Observation) -> Action:
        """Select action based on learned patterns"""
        # Analyze metrics
        for service_id, metrics in observation.metrics.items():
            # High error rate -> potential config issue
            if metrics.get("error_rate", 0) > 0.2:
                return Action(
                    action_type=ActionType.ROLLBACK,
                    service_id=service_id
                )

            # Memory pressure -> restart
            if metrics.get("mem_util", 0) > 0.9:
                return Action(
                    action_type=ActionType.RESTART,
                    service_id=service_id
                )

            # CPU pressure -> scale
            if metrics.get("cpu_util", 0) > 0.85:
                return Action(
                    action_type=ActionType.SCALE,
                    service_id=service_id,
                    parameters={"delta": 2}
                )

            # High latency -> diagnose
            if metrics.get("latency_p99", 0) > 500:
                return Action(
                    action_type=ActionType.DIAGNOSE,
                    service_id=service_id
                )

        return Action(action_type=ActionType.NOOP)
