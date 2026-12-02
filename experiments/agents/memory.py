"""
Memory Modules for Agent

Implements:
- Episodic Memory: Actions taken, effects observed
- Hypothesis Tracker: Active/confirmed/refuted hypotheses
- Service State Cache: Investigation history
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Set
from collections import defaultdict
import json


@dataclass
class Episode:
    """A single experience episode"""
    step: int
    observation_summary: str
    action: Dict[str, Any]
    result: Dict[str, Any]
    reward: float = 0.0
    hypotheses_at_time: List[str] = field(default_factory=list)


class EpisodicMemory:
    """
    Episodic memory for tracking actions and their effects.

    Helps the agent:
    - Avoid repeating failed actions
    - Learn from successful interventions
    - Track the evolution of system state
    """

    def __init__(self, max_episodes: int = 100):
        self.max_episodes = max_episodes
        self.episodes: List[Episode] = []
        self.action_effects: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.service_history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def add_episode(self, action: Any, result: Dict[str, Any], reward: float = 0.0):
        """Add a new episode to memory"""
        episode = Episode(
            step=len(self.episodes),
            observation_summary="",  # Will be filled by agent
            action=action.to_dict() if hasattr(action, 'to_dict') else action,
            result=result,
            reward=reward
        )
        self.episodes.append(episode)

        # Track action effects
        action_type = episode.action.get("action_type", "unknown")
        self.action_effects[action_type].append({
            "service_id": episode.action.get("service_id"),
            "success": result.get("success", False),
            "result": result
        })

        # Track service history
        service_id = episode.action.get("service_id")
        if service_id:
            self.service_history[service_id].append({
                "step": episode.step,
                "action": action_type,
                "success": result.get("success", False)
            })

        # Maintain size limit
        if len(self.episodes) > self.max_episodes:
            self.episodes.pop(0)

    def get_recent_episodes(self, n: int = 5) -> List[Episode]:
        """Get the n most recent episodes"""
        return self.episodes[-n:]

    def get_action_success_rate(self, action_type: str) -> float:
        """Get success rate for a specific action type"""
        effects = self.action_effects.get(action_type, [])
        if not effects:
            return 0.5  # Prior assumption

        successes = sum(1 for e in effects if e.get("success", False))
        return successes / len(effects)

    def get_service_action_count(self, service_id: str) -> int:
        """Get number of actions taken on a service"""
        return len(self.service_history.get(service_id, []))

    def was_action_tried(self, action_type: str, service_id: str) -> bool:
        """Check if an action was already tried on a service"""
        history = self.service_history.get(service_id, [])
        return any(h["action"] == action_type for h in history)

    def get_failed_actions(self) -> List[Dict[str, Any]]:
        """Get list of failed actions"""
        return [
            e.action for e in self.episodes
            if not e.result.get("success", False)
        ]

    def summarize(self) -> str:
        """Generate a text summary of memory"""
        if not self.episodes:
            return "No actions taken yet."

        lines = ["Episode Memory Summary:"]

        # Recent actions
        lines.append("\nRecent Actions:")
        for ep in self.get_recent_episodes(5):
            action = ep.action
            status = "✓" if ep.result.get("success", False) else "✗"
            lines.append(f"  {status} Step {ep.step}: {action['action_type']} on {action.get('service_id', 'N/A')}")

        # Action statistics
        lines.append("\nAction Success Rates:")
        for action_type, effects in self.action_effects.items():
            rate = self.get_action_success_rate(action_type)
            lines.append(f"  {action_type}: {rate:.1%} ({len(effects)} attempts)")

        return "\n".join(lines)

    def clear(self):
        """Clear all memory"""
        self.episodes = []
        self.action_effects = defaultdict(list)
        self.service_history = defaultdict(list)


class HypothesisState:
    ACTIVE = "active"
    CONFIRMED = "confirmed"
    REFUTED = "refuted"


@dataclass
class Hypothesis:
    """A hypothesis about the root cause"""
    hypothesis_id: str
    description: str
    service_id: Optional[str]
    state: str = HypothesisState.ACTIVE
    confidence: float = 0.5
    evidence_for: List[str] = field(default_factory=list)
    evidence_against: List[str] = field(default_factory=list)
    created_at_step: int = 0
    updated_at_step: int = 0


class HypothesisTracker:
    """
    Tracks hypotheses about root causes.

    Helps the agent:
    - Systematically eliminate possibilities
    - Track confidence in different explanations
    - Avoid fixating on unlikely causes
    """

    def __init__(self):
        self.hypotheses: Dict[str, Hypothesis] = {}
        self.current_step = 0

    def add_hypothesis(
        self,
        description: str,
        service_id: Optional[str] = None,
        initial_confidence: float = 0.5
    ) -> str:
        """Add a new hypothesis"""
        hypothesis_id = f"h_{len(self.hypotheses)}"

        self.hypotheses[hypothesis_id] = Hypothesis(
            hypothesis_id=hypothesis_id,
            description=description,
            service_id=service_id,
            confidence=initial_confidence,
            created_at_step=self.current_step,
            updated_at_step=self.current_step
        )

        return hypothesis_id

    def add_evidence(
        self,
        hypothesis_id: str,
        evidence: str,
        supports: bool,
        strength: float = 0.1
    ):
        """Add evidence for or against a hypothesis"""
        if hypothesis_id not in self.hypotheses:
            return

        hyp = self.hypotheses[hypothesis_id]
        hyp.updated_at_step = self.current_step

        if supports:
            hyp.evidence_for.append(evidence)
            hyp.confidence = min(0.99, hyp.confidence + strength)
        else:
            hyp.evidence_against.append(evidence)
            hyp.confidence = max(0.01, hyp.confidence - strength)

        # Update state based on confidence
        if hyp.confidence > 0.9:
            hyp.state = HypothesisState.CONFIRMED
        elif hyp.confidence < 0.1:
            hyp.state = HypothesisState.REFUTED

    def get_active_hypotheses(self) -> List[Hypothesis]:
        """Get all active hypotheses sorted by confidence"""
        active = [h for h in self.hypotheses.values() if h.state == HypothesisState.ACTIVE]
        return sorted(active, key=lambda h: h.confidence, reverse=True)

    def get_top_hypothesis(self) -> Optional[Hypothesis]:
        """Get the most likely hypothesis"""
        active = self.get_active_hypotheses()
        return active[0] if active else None

    def get_hypotheses_for_service(self, service_id: str) -> List[Hypothesis]:
        """Get hypotheses related to a specific service"""
        return [
            h for h in self.hypotheses.values()
            if h.service_id == service_id
        ]

    def refute_hypothesis(self, hypothesis_id: str, reason: str):
        """Explicitly refute a hypothesis"""
        if hypothesis_id in self.hypotheses:
            hyp = self.hypotheses[hypothesis_id]
            hyp.state = HypothesisState.REFUTED
            hyp.evidence_against.append(f"Refuted: {reason}")
            hyp.confidence = 0.0
            hyp.updated_at_step = self.current_step

    def confirm_hypothesis(self, hypothesis_id: str, reason: str):
        """Explicitly confirm a hypothesis"""
        if hypothesis_id in self.hypotheses:
            hyp = self.hypotheses[hypothesis_id]
            hyp.state = HypothesisState.CONFIRMED
            hyp.evidence_for.append(f"Confirmed: {reason}")
            hyp.confidence = 1.0
            hyp.updated_at_step = self.current_step

    def get_coverage_ratio(self, plausible_causes: List[str]) -> float:
        """
        Compute hypothesis coverage ratio.

        This is used for evaluating emergent behavior (RQ3).
        """
        if not plausible_causes:
            return 0.0

        mentioned = set()
        for hyp in self.hypotheses.values():
            for cause in plausible_causes:
                if cause.lower() in hyp.description.lower():
                    mentioned.add(cause)

        return len(mentioned) / len(plausible_causes)

    def summarize(self) -> str:
        """Generate text summary of hypotheses"""
        lines = ["Hypothesis Summary:"]

        active = self.get_active_hypotheses()
        if active:
            lines.append("\nActive Hypotheses (by confidence):")
            for hyp in active[:5]:
                lines.append(f"  [{hyp.confidence:.0%}] {hyp.description}")

        confirmed = [h for h in self.hypotheses.values() if h.state == HypothesisState.CONFIRMED]
        if confirmed:
            lines.append("\nConfirmed:")
            for hyp in confirmed:
                lines.append(f"  ✓ {hyp.description}")

        refuted = [h for h in self.hypotheses.values() if h.state == HypothesisState.REFUTED]
        if refuted:
            lines.append(f"\nRefuted: {len(refuted)} hypotheses")

        return "\n".join(lines) if len(lines) > 1 else "No hypotheses yet"

    def step(self):
        """Advance step counter"""
        self.current_step += 1

    def clear(self):
        """Clear all hypotheses"""
        self.hypotheses = {}
        self.current_step = 0


class ServiceStateCache:
    """
    Cache for service investigation history.

    Tracks what we know about each service to avoid redundant investigations.
    """

    def __init__(self):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.investigation_count: Dict[str, int] = defaultdict(int)

    def update_service(self, service_id: str, info: Dict[str, Any]):
        """Update cached information about a service"""
        if service_id not in self.cache:
            self.cache[service_id] = {}

        self.cache[service_id].update(info)
        self.cache[service_id]["last_updated"] = info.get("step", 0)

    def record_investigation(self, service_id: str):
        """Record that a service was investigated"""
        self.investigation_count[service_id] += 1

    def get_service_info(self, service_id: str) -> Dict[str, Any]:
        """Get cached information about a service"""
        return self.cache.get(service_id, {})

    def get_uninvestigated_services(self, all_services: List[str]) -> List[str]:
        """Get services that haven't been investigated"""
        return [s for s in all_services if self.investigation_count[s] == 0]

    def get_investigation_priority(self, service_id: str) -> float:
        """
        Get investigation priority for a service.

        Lower values = higher priority (less investigated)
        """
        return self.investigation_count.get(service_id, 0)

    def clear(self):
        """Clear the cache"""
        self.cache = {}
        self.investigation_count = defaultdict(int)
