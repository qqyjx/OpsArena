"""
Reasoning Protocol for Agent Decision Making

Implements structured reasoning as per the experiment plan:
[SITUATION] Current system state summary
[HYPOTHESES] Candidate root causes
[ANALYSIS] Impact prediction for actions
[ACTION] Selected intervention with rationale
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import re


@dataclass
class StructuredReasoning:
    """Structured reasoning output"""
    situation: str = ""
    hypotheses: List[str] = field(default_factory=list)
    analysis: str = ""
    action: str = ""
    confidence: float = 0.5
    raw_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "situation": self.situation,
            "hypotheses": self.hypotheses,
            "analysis": self.analysis,
            "action": self.action,
            "confidence": self.confidence
        }

    def to_text(self) -> str:
        lines = [
            f"[SITUATION] {self.situation}",
            "[HYPOTHESES]"
        ]
        for i, h in enumerate(self.hypotheses, 1):
            lines.append(f"  {i}. {h}")
        lines.extend([
            f"[ANALYSIS] {self.analysis}",
            f"[ACTION] {self.action}"
        ])
        return "\n".join(lines)


class ReasoningProtocol:
    """
    Implements the reasoning protocol for agent decision making.

    Provides structured prompts and parses structured responses.
    """

    REASONING_TEMPLATE = """Based on the current system observation, reason through the following steps:

[SITUATION]
Summarize the current system state in 1-2 sentences. Focus on:
- Which services show anomalies
- What metrics are concerning
- Any patterns in the errors or logs

[HYPOTHESES]
List 2-4 potential root causes, ranked by likelihood. Consider:
- Direct causes (service-specific issues)
- Indirect causes (dependency failures)
- Systemic causes (resource exhaustion, network issues)

[ANALYSIS]
For each reasonable action, predict:
- What information would it reveal?
- What would be fixed if successful?
- What are the risks/costs?

[ACTION]
Select the single best action and explain why. Consider:
- Diagnostic value vs. intervention risk
- Time cost of the action
- Potential for collateral damage
"""

    REACT_TEMPLATE = """Thought: {thought}
Action: {action}
Observation: {observation}
"""

    def __init__(self):
        self.history: List[StructuredReasoning] = []

    def create_prompt(
        self,
        observation_text: str,
        memory_summary: str = "",
        hypothesis_summary: str = ""
    ) -> str:
        """Create a reasoning prompt from observation"""
        prompt_parts = [
            "# Current System Observation",
            observation_text,
            "",
            self.REASONING_TEMPLATE
        ]

        if memory_summary:
            prompt_parts.insert(2, f"\n# Memory\n{memory_summary}")

        if hypothesis_summary:
            prompt_parts.insert(2, f"\n# Working Hypotheses\n{hypothesis_summary}")

        return "\n".join(prompt_parts)

    def parse_response(self, response: str) -> StructuredReasoning:
        """Parse LLM response into structured reasoning"""
        reasoning = StructuredReasoning(raw_output=response)

        # Extract SITUATION
        situation_match = re.search(
            r"\[SITUATION\](.*?)(?:\[HYPOTHESES\]|\[ANALYSIS\]|\[ACTION\]|$)",
            response,
            re.DOTALL | re.IGNORECASE
        )
        if situation_match:
            reasoning.situation = situation_match.group(1).strip()

        # Extract HYPOTHESES
        hypotheses_match = re.search(
            r"\[HYPOTHESES\](.*?)(?:\[ANALYSIS\]|\[ACTION\]|$)",
            response,
            re.DOTALL | re.IGNORECASE
        )
        if hypotheses_match:
            hypotheses_text = hypotheses_match.group(1).strip()
            # Parse numbered or bulleted list
            hyp_lines = re.findall(r"(?:^|\n)\s*(?:\d+\.|\-|\*)\s*(.+)", hypotheses_text)
            reasoning.hypotheses = [h.strip() for h in hyp_lines if h.strip()]

        # Extract ANALYSIS
        analysis_match = re.search(
            r"\[ANALYSIS\](.*?)(?:\[ACTION\]|$)",
            response,
            re.DOTALL | re.IGNORECASE
        )
        if analysis_match:
            reasoning.analysis = analysis_match.group(1).strip()

        # Extract ACTION
        action_match = re.search(
            r"\[ACTION\](.*?)$",
            response,
            re.DOTALL | re.IGNORECASE
        )
        if action_match:
            reasoning.action = action_match.group(1).strip()

        # Estimate confidence based on reasoning quality
        reasoning.confidence = self._estimate_confidence(reasoning)

        self.history.append(reasoning)
        return reasoning

    def _estimate_confidence(self, reasoning: StructuredReasoning) -> float:
        """Estimate confidence based on reasoning structure"""
        confidence = 0.5

        # More hypotheses considered = more thorough
        if len(reasoning.hypotheses) >= 2:
            confidence += 0.1
        if len(reasoning.hypotheses) >= 3:
            confidence += 0.05

        # Longer analysis = more thorough
        if len(reasoning.analysis) > 100:
            confidence += 0.1
        if len(reasoning.analysis) > 200:
            confidence += 0.05

        # Clear action = more decisive
        if reasoning.action and len(reasoning.action) > 10:
            confidence += 0.1

        return min(0.95, confidence)

    def extract_dependencies_mentioned(
        self,
        reasoning: StructuredReasoning,
        architecture_deps: Dict[str, List[str]]
    ) -> float:
        """
        Compute dependency mention rate for emergent behavior analysis.

        This metric measures how often the agent considers service
        dependencies in its reasoning.
        """
        total_text = f"{reasoning.situation} {reasoning.analysis}"
        total_text = total_text.lower()

        mentions = 0
        total_deps = 0

        for service_id, deps in architecture_deps.items():
            for dep in deps:
                total_deps += 1
                # Check if dependency relationship is mentioned
                if dep.lower() in total_text and service_id.lower() in total_text:
                    mentions += 1

        if total_deps == 0:
            return 0.0

        return mentions / total_deps

    def classify_strategy(self, reasoning: StructuredReasoning) -> str:
        """
        Classify the reasoning strategy for emergent behavior analysis.

        Categories:
        - reactive: Responds to immediate symptoms
        - systematic: Follows structured diagnostic process
        - adaptive: Adjusts approach based on feedback
        """
        analysis = reasoning.analysis.lower()
        situation = reasoning.situation.lower()

        # Check for systematic indicators
        systematic_indicators = [
            "dependency", "upstream", "downstream",
            "investigate", "diagnose", "before",
            "step by step", "first", "then"
        ]
        systematic_score = sum(1 for ind in systematic_indicators if ind in analysis)

        # Check for adaptive indicators
        adaptive_indicators = [
            "previously", "based on", "given that",
            "since", "because", "after trying"
        ]
        adaptive_score = sum(1 for ind in adaptive_indicators if ind in analysis)

        # Check for reactive indicators
        reactive_indicators = [
            "immediately", "urgent", "critical",
            "fix", "restart", "quick"
        ]
        reactive_score = sum(1 for ind in reactive_indicators if ind in analysis)

        # Classify based on highest score
        if adaptive_score > systematic_score and adaptive_score > reactive_score:
            return "adaptive"
        elif systematic_score > reactive_score:
            return "systematic"
        else:
            return "reactive"

    def get_strategy_distribution(self) -> Dict[str, float]:
        """Get distribution of strategies across reasoning history"""
        if not self.history:
            return {"reactive": 0.0, "systematic": 0.0, "adaptive": 0.0}

        counts = {"reactive": 0, "systematic": 0, "adaptive": 0}
        for reasoning in self.history:
            strategy = self.classify_strategy(reasoning)
            counts[strategy] += 1

        total = len(self.history)
        return {k: v / total for k, v in counts.items()}

    def clear(self):
        """Clear reasoning history"""
        self.history = []


class ReflexionProtocol(ReasoningProtocol):
    """
    Extended reasoning protocol with reflection capabilities.

    Implements self-reflection after failed episodes as in Reflexion.
    """

    REFLECTION_TEMPLATE = """The previous attempt to resolve the incident failed.

Previous approach summary:
{approach_summary}

Outcome:
{outcome}

Reflect on what went wrong and how to improve:

[WHAT WENT WRONG]
Identify the key mistakes or missed opportunities in the previous approach.

[LESSONS LEARNED]
What patterns or insights should inform future attempts?

[NEW STRATEGY]
How should the approach change for the next attempt?
"""

    def __init__(self, max_reflections: int = 3):
        super().__init__()
        self.max_reflections = max_reflections
        self.reflections: List[str] = []

    def create_reflection_prompt(
        self,
        approach_summary: str,
        outcome: str
    ) -> str:
        """Create a reflection prompt after failed episode"""
        return self.REFLECTION_TEMPLATE.format(
            approach_summary=approach_summary,
            outcome=outcome
        )

    def add_reflection(self, reflection: str):
        """Add a reflection to inform future attempts"""
        self.reflections.append(reflection)

        # Keep only recent reflections
        if len(self.reflections) > self.max_reflections:
            self.reflections.pop(0)

    def get_reflection_context(self) -> str:
        """Get reflection context for prompting"""
        if not self.reflections:
            return ""

        lines = ["# Lessons from Previous Attempts:"]
        for i, ref in enumerate(self.reflections, 1):
            lines.append(f"{i}. {ref}")

        return "\n".join(lines)

    def create_prompt(
        self,
        observation_text: str,
        memory_summary: str = "",
        hypothesis_summary: str = ""
    ) -> str:
        """Create reasoning prompt with reflection context"""
        base_prompt = super().create_prompt(
            observation_text,
            memory_summary,
            hypothesis_summary
        )

        reflection_context = self.get_reflection_context()
        if reflection_context:
            # Insert reflection context before reasoning template
            parts = base_prompt.split(self.REASONING_TEMPLATE)
            return parts[0] + reflection_context + "\n\n" + self.REASONING_TEMPLATE

        return base_prompt
