"""
Reflexion Baseline Agent

Implements ReAct with episodic memory and self-reflection after failed episodes.
"""

from typing import Dict, List, Any, Optional
import re

from agents.base import AgentConfig
from agents.memory import EpisodicMemory
from agents.reasoning import ReflexionProtocol
from baselines.react import ReActAgent
from simulator.observation import Observation
from simulator.actions import Action, ActionType


class ReflexionAgent(ReActAgent):
    """
    Reflexion Agent

    Extends ReAct with:
    - Episodic memory for tracking actions and outcomes
    - Self-reflection after failed episodes
    - Learning from past mistakes (max 3 retries per scenario)
    """

    MAX_RETRIES = 3

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None
    ):
        super().__init__(config, llm_client)
        self.memory = EpisodicMemory(max_episodes=50)
        self.reasoning_protocol = ReflexionProtocol(max_reflections=3)
        self.retry_count = 0
        self.episode_trajectory: List[Dict[str, Any]] = []
        self._setup_reflexion_prompts()

    def _setup_reflexion_prompts(self):
        """Setup Reflexion-specific prompts"""
        self.reflexion_template = """Current System State:
{observation}

Previous Thoughts and Actions:
{history}

Episodic Memory:
{memory_summary}

Lessons from Past Attempts:
{reflections}

Continue the diagnosis. What should be done next?

Thought: """

    def reset(self):
        """Reset for new episode"""
        super().reset()
        self.episode_trajectory = []

    def reset_for_retry(self, reflection: str = ""):
        """Reset for retry with reflection"""
        self.retry_count += 1
        self.thought_history = []
        self.episode_trajectory = []
        self.state.step = 0

        if reflection:
            self.reasoning_protocol.add_reflection(reflection)

    def act(self, observation: Observation) -> Action:
        """Select action using Reflexion reasoning"""
        obs_text = self.encode_observation(observation)

        # Format components
        history_text = self._format_history()
        memory_summary = self.memory.summarize()
        reflections = self.reasoning_protocol.get_reflection_context()

        # Build prompt
        prompt = self.reflexion_template.format(
            observation=obs_text,
            history=history_text,
            memory_summary=memory_summary,
            reflections=reflections if reflections else "No previous attempts."
        )

        # Get LLM response
        response = self._call_llm(prompt)

        # Parse thought and action
        thought, action = self._parse_react_response(response)

        # Store in trajectory
        self.episode_trajectory.append({
            "step": self.state.step,
            "observation": obs_text[:500],
            "thought": thought,
            "action": action.to_dict() if action else None
        })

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

    def observe_result(self, action: Action, result: Dict[str, Any]):
        """Process action result"""
        super().observe_result(action, result)

        # Add to episodic memory
        self.memory.add_episode(action, result)

        # Update trajectory
        if self.episode_trajectory:
            self.episode_trajectory[-1]["result"] = result

    def reflect_on_failure(self, outcome: Dict[str, Any]) -> str:
        """Generate reflection after failed episode"""
        # Summarize the approach
        approach_summary = self._summarize_approach()

        # Format outcome
        outcome_text = f"Resolution: {'Success' if outcome.get('resolved') else 'Failed'}\n"
        outcome_text += f"Time taken: {outcome.get('time', 0):.0f}s\n"
        outcome_text += f"Collateral damage: {outcome.get('collateral', 0)} services affected"

        # Generate reflection prompt
        prompt = self.reasoning_protocol.create_reflection_prompt(
            approach_summary=approach_summary,
            outcome=outcome_text
        )

        # Get reflection from LLM
        response = self._call_llm(prompt)

        # Parse reflection
        reflection = self._parse_reflection(response)

        return reflection

    def _summarize_approach(self) -> str:
        """Summarize the approach taken in this episode"""
        if not self.episode_trajectory:
            return "No actions taken."

        lines = ["Approach Summary:"]

        # Group actions by type
        action_counts = {}
        for item in self.episode_trajectory:
            if item.get("action"):
                action_type = item["action"]["action_type"]
                action_counts[action_type] = action_counts.get(action_type, 0) + 1

        lines.append(f"Total steps: {len(self.episode_trajectory)}")
        lines.append("Actions taken:")
        for action_type, count in action_counts.items():
            lines.append(f"  - {action_type}: {count} times")

        # Key decisions
        lines.append("\nKey decisions:")
        for item in self.episode_trajectory[:5]:
            if item.get("thought"):
                lines.append(f"  - Step {item['step']}: {item['thought'][:100]}...")

        return "\n".join(lines)

    def _parse_reflection(self, response: str) -> str:
        """Parse reflection from LLM response"""
        # Extract key lessons
        lessons_match = re.search(
            r"\[LESSONS LEARNED\](.*?)(?:\[NEW STRATEGY\]|$)",
            response,
            re.DOTALL | re.IGNORECASE
        )

        if lessons_match:
            lessons = lessons_match.group(1).strip()
            # Condense to key points
            lines = [l.strip() for l in lessons.split("\n") if l.strip()]
            return "; ".join(lines[:3])

        # Fallback: extract first substantive sentence
        sentences = response.split(".")
        for sent in sentences:
            if len(sent.strip()) > 20:
                return sent.strip()

        return "Need to try a different approach."

    def should_retry(self) -> bool:
        """Check if should retry the scenario"""
        return self.retry_count < self.MAX_RETRIES

    def get_retry_count(self) -> int:
        """Get current retry count"""
        return self.retry_count

    def _simulate_llm_response(self, prompt: str) -> str:
        """Simulate Reflexion-style response with memory awareness"""
        base_response = super()._simulate_llm_response(prompt)

        # Check for memory lessons
        if "lessons" in prompt.lower() or "past attempts" in prompt.lower():
            # Modify response based on lessons
            if "restart failed" in prompt.lower():
                # Avoid restart if it failed before
                if "RESTART" in base_response:
                    base_response = base_response.replace("RESTART", "SCALE")
                    base_response = base_response.replace(
                        "Restarting",
                        "Previous restart attempts failed. Trying to scale instead"
                    )

            if "diagnose first" in prompt.lower():
                # Prioritize diagnosis
                if "NOOP" in base_response or "SCALE" in base_response:
                    services = re.findall(r"service=(\w+)", base_response)
                    if services:
                        base_response = f"Thought: Learning from past attempts - should diagnose first before taking action.\nAction: DIAGNOSE service={services[0]}"

        return base_response
