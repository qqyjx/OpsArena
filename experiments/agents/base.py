"""
Base Agent Architecture for AIOps

Implements the agent framework from the experiment plan:
- Observation Encoder: Hierarchical summarization, anomaly highlighting
- Reasoning Protocol: Structured decision making
- Memory Module: Episodic memory, hypothesis tracking
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
import json
import re

from simulator.observation import Observation
from simulator.actions import Action, ActionType


@dataclass
class AgentConfig:
    """Configuration for agent behavior"""
    model_name: str = "meta-llama/Llama-3-70B"
    max_context_length: int = 4096
    temperature: float = 0.7
    max_steps_per_episode: int = 100
    use_memory: bool = True
    use_reasoning: bool = True
    verbose: bool = False


@dataclass
class AgentState:
    """Internal state of the agent"""
    step: int = 0
    hypotheses: List[str] = field(default_factory=list)
    investigated_services: List[str] = field(default_factory=list)
    actions_taken: List[Dict[str, Any]] = field(default_factory=list)
    observations_seen: List[str] = field(default_factory=list)


class BaseAgent(ABC):
    """
    Base class for all AIOps agents.

    Provides common infrastructure for observation processing,
    action selection, and memory management.
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig()
        self.state = AgentState()
        self.memory = None
        self.hypothesis_tracker = None

    def reset(self):
        """Reset agent state for new episode"""
        self.state = AgentState()
        if self.memory:
            self.memory.clear()
        if self.hypothesis_tracker:
            self.hypothesis_tracker.clear()

    @abstractmethod
    def act(self, observation: Observation) -> Action:
        """
        Select an action given the current observation.

        Args:
            observation: Current system state observation

        Returns:
            action: Selected action to execute
        """
        pass

    def observe_result(self, action: Action, result: Dict[str, Any]):
        """
        Process the result of an action.

        Args:
            action: The action that was executed
            result: The result of the action execution
        """
        self.state.actions_taken.append({
            "action": action.to_dict(),
            "result": result,
            "step": self.state.step
        })

        if self.memory:
            self.memory.add_episode(action, result)

    def encode_observation(self, observation: Observation) -> str:
        """
        Encode observation into text for LLM processing.

        Uses hierarchical summarization with anomaly highlighting.
        """
        return observation.to_text()

    def parse_action(self, llm_output: str) -> Optional[Action]:
        """
        Parse LLM output into an action.

        Expects format like:
        [ACTION] RESTART service=api_gateway
        or
        ACTION: SCALE service=db delta=2

        Priority: a line with an explicit "ACTION:" prefix wins over a bare
        leading verb. Llama-3.1-8B-Instruct sometimes prefixes a fallback
        verb on line 1 ("DIAGNOSE service=X") and emits the intended
        ACTION later ("ACTION: RESTART service=X"); without priority
        matching, the parser silently kept the wrong action.
        """
        # Clean the output
        text = llm_output.strip().upper()

        explicit_pattern = r"ACTION[:\s]+([A-Z]+)(?:\s+SERVICE[=:\s]*(\w+))?(?:\s+([^\n\r]+))?"
        match = re.search(explicit_pattern, text)
        if match is None:
            # Fallback: bare leading verb (legacy templates).
            action_pattern = r"(?:ACTION[:\s]*)?(\w+)(?:\s+SERVICE[=:\s]*(\w+))?(?:\s+(.+))?"
            match = re.search(action_pattern, text)
            if not match:
                return None

        action_type_str = match.group(1)
        service_id = match.group(2)
        params_str = match.group(3) or ""

        # Parse action type
        try:
            action_type = ActionType(action_type_str)
        except ValueError:
            # Try to match partial
            for at in ActionType:
                if at.value.startswith(action_type_str) or action_type_str.startswith(at.value):
                    action_type = at
                    break
            else:
                return None

        # Parse parameters
        params = {}
        for param in params_str.split():
            if "=" in param:
                key, value = param.split("=", 1)
                key = key.lower()
                try:
                    if "." in value:
                        params[key] = float(value)
                    else:
                        params[key] = int(value)
                except ValueError:
                    params[key] = value.lower()

        # Extract service_id from params if not in main match
        if not service_id and "service" in params:
            service_id = params.pop("service")
        if not service_id and "service_id" in params:
            service_id = params.pop("service_id")

        return Action(
            action_type=action_type,
            service_id=service_id.lower() if service_id else None,
            parameters=params
        )

    def get_action_space_description(self) -> str:
        """Return description of available actions for prompting"""
        return """Available Actions:
- RESTART service=<service_id>: Restart a service (30s downtime, clears non-persistent faults)
- SCALE service=<service_id> delta=<n>: Scale service replicas (+n or -n, 10s per replica)
- RATELIMIT service=<service_id> threshold=<n>: Apply rate limiting (n requests/sec)
- ROLLBACK service=<service_id>: Rollback to previous version (20s)
- ISOLATE service=<service_id>: Block all traffic to service (immediate)
- CONFIG service=<service_id> param=<name> value=<val>: Modify configuration
- DIAGNOSE service=<service_id>: Run diagnostics (5s, no side effects)
- NOOP: Observe and wait (1s)
"""


class LLMAgent(BaseAgent):
    """
    Agent that uses an LLM for decision making.

    This is the base class for RAG, SFT, and RL-trained agents.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None
    ):
        super().__init__(config)
        self.llm_client = llm_client
        self._setup_prompts()

    def _setup_prompts(self):
        """Setup system and task prompts"""
        self.system_prompt = """You are an expert Site Reliability Engineer (SRE) responsible for diagnosing and resolving incidents in a microservice system.

Your goal is to:
1. Analyze the system observation to identify anomalies
2. Form hypotheses about the root cause
3. Take actions to diagnose and resolve the issue
4. Minimize collateral damage (avoid unnecessary restarts/changes)

You should follow a systematic approach:
- First understand the system state
- Identify which services are affected
- Consider the dependency chain
- Start with least disruptive diagnostics
- Only take corrective actions when you have confidence in the root cause
"""

        self.task_prompt_template = """Current System Observation:
{observation}

Previous Actions (last 5):
{action_history}

Current Hypotheses:
{hypotheses}

{action_space}

Based on the observation, select the next action to diagnose or resolve the issue.

Respond in this format:
[SITUATION] Brief assessment of current system state
[HYPOTHESES] List of potential root causes (ranked by likelihood)
[ANALYSIS] What you expect each action to reveal or fix
[ACTION] The action to take (e.g., DIAGNOSE service=api_gateway)
"""

    def act(self, observation: Observation) -> Action:
        """Select action using LLM"""
        # Encode observation
        obs_text = self.encode_observation(observation)
        self.state.observations_seen.append(obs_text)

        # Format action history
        action_history = self._format_action_history()

        # Format hypotheses
        hypotheses = self._format_hypotheses()

        # Build prompt
        prompt = self.task_prompt_template.format(
            observation=obs_text,
            action_history=action_history,
            hypotheses=hypotheses,
            action_space=self.get_action_space_description()
        )

        # Get LLM response
        response = self._call_llm(prompt)

        # Parse action from response
        action = self.parse_action(response)
        if action is None:
            # Default to NOOP if parsing fails
            action = Action(action_type=ActionType.NOOP)

        # Extract reasoning for memory
        action.reasoning = self._extract_reasoning(response)

        # Update state
        self.state.step += 1
        if action.service_id and action.service_id not in self.state.investigated_services:
            self.state.investigated_services.append(action.service_id)

        return action

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM with the prompt"""
        if self.llm_client:
            # Use actual LLM client
            return self.llm_client.generate(
                prompt,
                system_prompt=self.system_prompt,
                temperature=self.config.temperature
            )
        else:
            # Simulated response for testing
            return self._simulate_llm_response(prompt)

    def _simulate_llm_response(self, prompt: str) -> str:
        """Simulate LLM response for testing without actual LLM"""
        # Simple heuristic-based response
        if "error_rate" in prompt and "high" in prompt.lower():
            # High error rate detected
            services = re.findall(r"\[(\w+)\].*?error", prompt, re.IGNORECASE)
            if services:
                return f"""[SITUATION] High error rate detected in system
[HYPOTHESES] 1. {services[0]} experiencing issues 2. Dependency failure
[ANALYSIS] DIAGNOSE will reveal detailed service state
[ACTION] DIAGNOSE service={services[0]}"""

        if "cpu" in prompt.lower() and ("high" in prompt.lower() or "85" in prompt):
            services = re.findall(r"\[(\w+)\].*?cpu", prompt, re.IGNORECASE)
            if services:
                return f"""[SITUATION] CPU pressure detected
[HYPOTHESES] 1. Load spike 2. Resource leak
[ANALYSIS] Scaling may help reduce pressure
[ACTION] SCALE service={services[0]} delta=1"""

        # Default: diagnose first anomalous service
        return """[SITUATION] Analyzing system state
[HYPOTHESES] Need more information
[ANALYSIS] Starting diagnostic process
[ACTION] NOOP"""

    def _format_action_history(self) -> str:
        """Format recent action history for prompt"""
        if not self.state.actions_taken:
            return "No actions taken yet"

        recent = self.state.actions_taken[-5:]
        lines = []
        for item in recent:
            action = item["action"]
            result = item.get("result", {})
            lines.append(f"- Step {item['step']}: {action['action_type']} on {action.get('service_id', 'N/A')} -> {result.get('success', 'unknown')}")

        return "\n".join(lines)

    def _format_hypotheses(self) -> str:
        """Format current hypotheses"""
        if not self.state.hypotheses:
            return "No hypotheses formed yet"

        return "\n".join(f"- {h}" for h in self.state.hypotheses)

    def _extract_reasoning(self, response: str) -> str:
        """Extract reasoning from LLM response"""
        # Try to extract ANALYSIS section
        match = re.search(r"\[ANALYSIS\](.*?)(?:\[ACTION\]|$)", response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""


class RuleBasedAgent(BaseAgent):
    """
    Simple rule-based agent for baseline comparison.

    Uses predefined rules to select actions based on metrics.
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        super().__init__(config)
        self.rules = self._define_rules()

    def _define_rules(self) -> List[Dict[str, Any]]:
        """Define decision rules"""
        return [
            {
                "condition": lambda m: m.get("error_rate", 0) > 0.5,
                "action": ActionType.RESTART,
                "priority": 1
            },
            {
                "condition": lambda m: m.get("cpu_util", 0) > 0.95,
                "action": ActionType.SCALE,
                "params": {"delta": 2},
                "priority": 2
            },
            {
                "condition": lambda m: m.get("error_rate", 0) > 0.1,
                "action": ActionType.DIAGNOSE,
                "priority": 3
            },
            {
                "condition": lambda m: m.get("latency_p99", 0) > 1000,
                "action": ActionType.SCALE,
                "params": {"delta": 1},
                "priority": 4
            },
            {
                "condition": lambda m: m.get("mem_util", 0) > 0.95,
                "action": ActionType.RESTART,
                "priority": 5
            }
        ]

    def act(self, observation: Observation) -> Action:
        """Select action using rules"""
        # Find services with issues
        for service_id, metrics in observation.metrics.items():
            for rule in sorted(self.rules, key=lambda r: r["priority"]):
                if rule["condition"](metrics):
                    params = rule.get("params", {})
                    return Action(
                        action_type=rule["action"],
                        service_id=service_id,
                        parameters=params,
                        reasoning=f"Rule triggered: {rule['action'].value}"
                    )

        # Default: NOOP
        return Action(action_type=ActionType.NOOP, reasoning="No rules triggered")
