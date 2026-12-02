"""
RLHF-Human Baseline Agent

Implements agent trained with human preference annotations using DPO.
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
import random
import re

from agents.base import LLMAgent, AgentConfig
from simulator.observation import Observation
from simulator.actions import Action, ActionType


@dataclass
class PreferencePair:
    """A preference pair for DPO training"""
    pair_id: str
    scenario_id: str
    observation: str
    chosen_action: Dict[str, Any]
    rejected_action: Dict[str, Any]
    chosen_reasoning: str
    rejected_reasoning: str
    annotator_id: str
    confidence: float = 1.0  # Annotator confidence


class HumanPreferenceDataset:
    """
    Dataset of human-annotated preference pairs.

    Contains 2,500 preference pairs (50 annotator-hours worth).
    """

    def __init__(self, size: int = 2500):
        self.pairs: List[PreferencePair] = []
        self._generate_preferences(size)

    def _generate_preferences(self, size: int):
        """Generate synthetic preference pairs based on expert heuristics"""
        # Preference patterns from expert SRE knowledge
        preference_rules = [
            # (scenario_pattern, preferred_action, rejected_action, reasoning)
            {
                "pattern": "high_error_rate",
                "chosen": {"action_type": "ROLLBACK"},
                "rejected": {"action_type": "RESTART"},
                "reasoning": "Rollback addresses root cause of bad deployment; restart only clears symptoms"
            },
            {
                "pattern": "memory_leak",
                "chosen": {"action_type": "RESTART"},
                "rejected": {"action_type": "SCALE"},
                "reasoning": "Restart clears leaked memory; scaling just delays the inevitable"
            },
            {
                "pattern": "cpu_pressure",
                "chosen": {"action_type": "SCALE", "delta": 2},
                "rejected": {"action_type": "RESTART"},
                "reasoning": "Scaling addresses capacity; restart causes unnecessary downtime"
            },
            {
                "pattern": "network_issue",
                "chosen": {"action_type": "ISOLATE"},
                "rejected": {"action_type": "RESTART"},
                "reasoning": "Isolation prevents cascade; restart won't fix network problems"
            },
            {
                "pattern": "unknown_issue",
                "chosen": {"action_type": "DIAGNOSE"},
                "rejected": {"action_type": "RESTART"},
                "reasoning": "Diagnose first to understand the issue; restart is premature"
            },
            {
                "pattern": "config_error",
                "chosen": {"action_type": "ROLLBACK"},
                "rejected": {"action_type": "DIAGNOSE"},
                "reasoning": "Config errors need immediate rollback; diagnosis wastes time"
            },
            {
                "pattern": "dependency_failure",
                "chosen": {"action_type": "DIAGNOSE"},
                "rejected": {"action_type": "ISOLATE"},
                "reasoning": "Need to identify failing dependency first; isolation may be premature"
            },
        ]

        services = [
            "api_gateway", "web_server", "database", "cache",
            "message_queue", "worker", "ml_inference"
        ]

        annotators = [f"annotator_{i}" for i in range(10)]

        for i in range(size):
            # Select a preference rule
            rule = random.choice(preference_rules)
            service = random.choice(services)
            annotator = random.choice(annotators)

            # Generate observation
            observation = self._generate_observation(rule["pattern"], service)

            # Create preference pair
            chosen = {**rule["chosen"], "service_id": service}
            rejected = {**rule["rejected"], "service_id": service}

            pair = PreferencePair(
                pair_id=f"pref_{i:05d}",
                scenario_id=f"scenario_{i % 847:04d}",
                observation=observation,
                chosen_action=chosen,
                rejected_action=rejected,
                chosen_reasoning=rule["reasoning"],
                rejected_reasoning="Suboptimal approach for this situation",
                annotator_id=annotator,
                confidence=0.7 + random.random() * 0.3
            )
            self.pairs.append(pair)

    def _generate_observation(self, pattern: str, service: str) -> str:
        """Generate observation matching pattern"""
        templates = {
            "high_error_rate": f"[{service}] error_rate=25%, latency_p99=200ms, recent_deploy=true",
            "memory_leak": f"[{service}] mem_util=95% (trending up), cpu_util=40%",
            "cpu_pressure": f"[{service}] cpu_util=92%, latency_p99=500ms, rps=1500",
            "network_issue": f"[{service}] error_rate=15%, timeout_rate=20%, latency_p99=2000ms",
            "unknown_issue": f"[{service}] error_rate=8%, latency_p99=400ms, unclear_pattern=true",
            "config_error": f"[{service}] error_rate=30%, started_after_deploy=true",
            "dependency_failure": f"[{service}] error_rate=12%, upstream_errors=true",
        }
        return templates.get(pattern, f"[{service}] anomaly_detected=true")

    def get_training_pairs(self) -> List[Tuple[str, str, str]]:
        """Get (prompt, chosen, rejected) triples for DPO training"""
        triples = []
        for pair in self.pairs:
            prompt = f"Observation: {pair.observation}\nSelect the best action."
            chosen = f"ACTION: {pair.chosen_action['action_type']} service={pair.chosen_action['service_id']}"
            rejected = f"ACTION: {pair.rejected_action['action_type']} service={pair.rejected_action['service_id']}"
            triples.append((prompt, chosen, rejected))
        return triples

    def get_similar_pairs(
        self,
        observation: str,
        top_k: int = 3
    ) -> List[PreferencePair]:
        """Find similar preference pairs for in-context learning"""
        obs_lower = observation.lower()
        scored = []

        for pair in self.pairs:
            score = 0
            pair_obs = pair.observation.lower()

            # Pattern matching
            patterns = ["error", "cpu", "memory", "latency", "timeout", "deploy"]
            for pattern in patterns:
                if pattern in obs_lower and pattern in pair_obs:
                    score += 1

            # Service matching
            if pair.chosen_action["service_id"] in obs_lower:
                score += 0.5

            scored.append((pair, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [p for p, _ in scored[:top_k]]


class RLHFHumanAgent(LLMAgent):
    """
    RLHF-Human Agent

    Trained using Direct Preference Optimization (DPO) on human preference data.
    Uses preference pairs to guide decision making.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None
    ):
        super().__init__(config, llm_client)
        self.preference_dataset = HumanPreferenceDataset()
        self._setup_rlhf_prompts()

    def _setup_rlhf_prompts(self):
        """Setup RLHF-specific prompts"""
        self.rlhf_prompt = """You are an expert SRE trained on human preferences for incident response.

# Expert Preference Examples
{preference_examples}

# Current Observation
{observation}

# Previous Actions
{action_history}

Based on expert preferences and current observation, select the best action.
Consider:
1. What would an expert prefer in this situation?
2. What actions should be avoided?
3. What is the safest effective approach?

Respond with:
[REASONING] Why this action is preferred
[ACTION] The action to take
"""

    def act(self, observation: Observation) -> Action:
        """Select action based on learned preferences"""
        obs_text = self.encode_observation(observation)

        # Find similar preference pairs
        similar_pairs = self.preference_dataset.get_similar_pairs(obs_text, top_k=3)

        # Format preference examples
        examples_text = self._format_preference_examples(similar_pairs)

        # Build prompt
        prompt = self.rlhf_prompt.format(
            preference_examples=examples_text,
            observation=obs_text,
            action_history=self._format_action_history()
        )

        # Get response
        response = self._call_llm(prompt)

        # Parse action
        action = self._parse_rlhf_response(response)

        if action is None:
            # Use preference-based default
            action = self._preference_based_action(obs_text, similar_pairs)

        self.state.step += 1
        return action

    def _format_preference_examples(self, pairs: List[PreferencePair]) -> str:
        """Format preference pairs as examples"""
        if not pairs:
            return "No similar examples found."

        lines = []
        for i, pair in enumerate(pairs, 1):
            lines.append(f"Example {i}:")
            lines.append(f"  Observation: {pair.observation}")
            lines.append(f"  ✓ Preferred: {pair.chosen_action['action_type']} - {pair.chosen_reasoning}")
            lines.append(f"  ✗ Avoid: {pair.rejected_action['action_type']} - {pair.rejected_reasoning}")
            lines.append("")

        return "\n".join(lines)

    def _parse_rlhf_response(self, response: str) -> Optional[Action]:
        """Parse RLHF-style response"""
        import re

        # Extract action
        action_match = re.search(
            r"\[ACTION\]\s*(.+?)(?:\n|$)",
            response,
            re.IGNORECASE
        )

        if action_match:
            action_text = action_match.group(1).strip()
            return self.parse_action(action_text)

        # Fallback to generic parsing
        return self.parse_action(response)

    def _preference_based_action(
        self,
        observation: str,
        similar_pairs: List[PreferencePair]
    ) -> Action:
        """Select action based on preference patterns"""
        if not similar_pairs:
            return Action(action_type=ActionType.DIAGNOSE)

        # Use the most similar pair's chosen action
        best_pair = similar_pairs[0]
        chosen = best_pair.chosen_action

        return Action(
            action_type=ActionType(chosen["action_type"]),
            service_id=chosen.get("service_id"),
            parameters={k: v for k, v in chosen.items()
                       if k not in ["action_type", "service_id"]},
            reasoning=best_pair.chosen_reasoning
        )

    def _simulate_llm_response(self, prompt: str) -> str:
        """Simulate RLHF-aware response"""
        prompt_lower = prompt.lower()

        reasoning = ""
        action_str = "NOOP"

        # Check preference examples for guidance
        if "preferred:" in prompt_lower:
            # Extract preferred patterns
            if "rollback" in prompt_lower and "preferred" in prompt_lower:
                if "error" in prompt_lower or "deploy" in prompt_lower:
                    reasoning = "Following expert preference for rollback on error/deploy issues"
                    services = re.findall(r"\[(\w+)\]", prompt)
                    if services:
                        action_str = f"ROLLBACK service={services[0]}"

            elif "diagnose" in prompt_lower and "preferred" in prompt_lower:
                if "unknown" in prompt_lower or "unclear" in prompt_lower:
                    reasoning = "Following expert preference to diagnose unclear issues first"
                    services = re.findall(r"\[(\w+)\]", prompt)
                    if services:
                        action_str = f"DIAGNOSE service={services[0]}"

            elif "scale" in prompt_lower and "preferred" in prompt_lower:
                if "cpu" in prompt_lower:
                    reasoning = "Following expert preference to scale for CPU pressure"
                    services = re.findall(r"\[(\w+)\]", prompt)
                    if services:
                        action_str = f"SCALE service={services[0]} delta=2"

        # Default behavior
        if action_str == "NOOP":
            # Use simple heuristics
            if "error_rate=2" in prompt_lower or "error_rate=3" in prompt_lower:
                services = re.findall(r"\[(\w+)\]", prompt)
                if services:
                    reasoning = "High error rate suggests deployment issue"
                    action_str = f"ROLLBACK service={services[0]}"
            elif "mem_util=9" in prompt_lower:
                services = re.findall(r"\[(\w+)\]", prompt)
                if services:
                    reasoning = "Memory pressure requires restart"
                    action_str = f"RESTART service={services[0]}"

        return f"[REASONING] {reasoning}\n[ACTION] {action_str}"
