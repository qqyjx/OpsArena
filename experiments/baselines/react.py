"""
ReAct Baseline Agent

Implements zero-shot prompting with the ReAct (Reasoning + Acting) framework.
"""

from typing import Dict, List, Any, Optional
import re

from agents.base import LLMAgent, AgentConfig
from simulator.observation import Observation
from simulator.actions import Action, ActionType


class ReActAgent(LLMAgent):
    """
    ReAct Agent

    Uses zero-shot prompting with the standard ReAct format:
    Thought -> Action -> Observation loop
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None
    ):
        super().__init__(config, llm_client)
        self._setup_react_prompts()
        self.thought_history: List[str] = []

    def _setup_react_prompts(self):
        """Setup ReAct-specific prompts"""
        self.system_prompt = """You are an expert Site Reliability Engineer (SRE) using the ReAct framework to diagnose and resolve incidents.

For each step, you will:
1. THINK about the current situation and what action to take
2. ACT by selecting an intervention
3. Observe the results

Your goal is to resolve the incident with minimal disruption.

Available Actions:
- RESTART service=<id>: Restart a service (30s downtime)
- SCALE service=<id> delta=<n>: Add/remove replicas
- RATELIMIT service=<id> threshold=<n>: Apply rate limiting
- ROLLBACK service=<id>: Rollback to previous version
- ISOLATE service=<id>: Block traffic to service
- CONFIG service=<id> param=<p> value=<v>: Change config
- DIAGNOSE service=<id>: Run diagnostics (5s)
- NOOP: Wait and observe

Format your response as:
Thought: <your reasoning about the situation>
Action: <the action to take>
"""

        self.react_template = """Current System State:
{observation}

Previous Thoughts and Actions:
{history}

Continue the diagnosis. What should be done next?

Thought: """

    def reset(self):
        """Reset agent state"""
        super().reset()
        self.thought_history = []

    def act(self, observation: Observation) -> Action:
        """Select action using ReAct reasoning"""
        obs_text = self.encode_observation(observation)

        # Format history
        history_text = self._format_history()

        # Build prompt
        prompt = self.react_template.format(
            observation=obs_text,
            history=history_text
        )

        # Get LLM response
        response = self._call_llm(prompt)

        # Parse thought and action
        thought, action = self._parse_react_response(response)

        # Store thought
        if thought:
            self.thought_history.append({
                "step": self.state.step,
                "thought": thought,
                "action": action.to_dict() if action else None
            })

        if action is None:
            action = Action(action_type=ActionType.NOOP)

        self.state.step += 1
        return action

    def _parse_react_response(self, response: str) -> tuple:
        """Parse ReAct format response"""
        thought = ""
        action = None

        # Extract thought
        thought_match = re.search(
            r"(?:Thought:?\s*)(.+?)(?:Action:|$)",
            response,
            re.DOTALL | re.IGNORECASE
        )
        if thought_match:
            thought = thought_match.group(1).strip()

        # Extract action
        action_match = re.search(
            r"Action:?\s*(.+?)(?:\n|$)",
            response,
            re.IGNORECASE
        )
        if action_match:
            action_text = action_match.group(1).strip()
            action = self.parse_action(action_text)

        return thought, action

    def _format_history(self) -> str:
        """Format thought/action history"""
        if not self.thought_history:
            return "No previous actions taken."

        lines = []
        for item in self.thought_history[-5:]:  # Last 5 steps
            lines.append(f"Step {item['step']}:")
            lines.append(f"  Thought: {item['thought'][:200]}...")
            if item['action']:
                action = item['action']
                lines.append(f"  Action: {action['action_type']} on {action.get('service_id', 'N/A')}")
            lines.append("")

        return "\n".join(lines)

    def observe_result(self, action: Action, result: Dict[str, Any]):
        """Process action result and update history"""
        super().observe_result(action, result)

        # Add observation to history
        if self.thought_history:
            self.thought_history[-1]["observation"] = result.get("message", "")

    def _simulate_llm_response(self, prompt: str) -> str:
        """Simulate ReAct-style response"""
        # Analyze prompt for key indicators
        prompt_lower = prompt.lower()

        thought = "Analyzing the current system state. "
        action_str = "NOOP"

        # Error rate analysis
        if "error" in prompt_lower and any(
            x in prompt_lower for x in ["high", "spike", "elevated", ">0.1", ">0.2"]
        ):
            thought += "High error rate detected, suggesting a potential configuration or application issue. "
            # Find affected service
            services = re.findall(r"\[(\w+)\]", prompt)
            if services:
                thought += f"Service {services[0]} appears to be affected. "
                if "recent_deploy" in prompt_lower or "config" in prompt_lower:
                    thought += "Recent deployment detected - recommend rollback."
                    action_str = f"ROLLBACK service={services[0]}"
                else:
                    thought += "Need more information - running diagnostics."
                    action_str = f"DIAGNOSE service={services[0]}"

        # CPU analysis
        elif "cpu" in prompt_lower and any(
            x in prompt_lower for x in ["high", "92", "95", ">0.85", ">0.9"]
        ):
            thought += "CPU pressure detected. This could indicate insufficient capacity or a resource leak. "
            services = re.findall(r"\[(\w+)\]", prompt)
            if services:
                thought += f"Scaling {services[0]} to add capacity."
                action_str = f"SCALE service={services[0]} delta=2"

        # Memory analysis
        elif "mem" in prompt_lower and any(
            x in prompt_lower for x in ["high", "94", "96", ">0.9"]
        ):
            thought += "Memory pressure detected. This often indicates a memory leak or insufficient resources. "
            services = re.findall(r"\[(\w+)\]", prompt)
            if services:
                thought += f"Restarting {services[0]} to clear memory."
                action_str = f"RESTART service={services[0]}"

        # Latency analysis
        elif "latency" in prompt_lower and any(
            x in prompt_lower for x in ["high", "slow", "timeout", ">500", ">1000"]
        ):
            thought += "High latency detected. Could be due to resource constraints, dependency issues, or network problems. "
            services = re.findall(r"\[(\w+)\]", prompt)
            if services:
                thought += f"Running diagnostics on {services[0]} to identify root cause."
                action_str = f"DIAGNOSE service={services[0]}"

        # Default case
        else:
            thought += "No clear symptoms detected. Continuing to monitor."

        return f"Thought: {thought}\nAction: {action_str}"
