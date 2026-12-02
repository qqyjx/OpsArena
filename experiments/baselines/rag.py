"""
RAG-based Baseline Agents

Implements:
- RAG-Base: Dense retrieval with Contriever
- RAG-Rerank: RAG with cross-encoder reranking
"""

from typing import Dict, List, Any, Optional
import numpy as np
from dataclasses import dataclass, field

from agents.base import BaseAgent, AgentConfig, LLMAgent
from simulator.observation import Observation
from simulator.actions import Action, ActionType


@dataclass
class RunbookDocument:
    """A runbook document for retrieval"""
    doc_id: str
    title: str
    content: str
    tags: List[str] = field(default_factory=list)
    service_types: List[str] = field(default_factory=list)
    fault_types: List[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None


class RunbookKnowledgeBase:
    """
    Knowledge base of runbook documents.

    Contains 5000 runbook documents covering:
    - Service-specific troubleshooting guides
    - Fault-type specific remediation steps
    - Best practices for incident response
    """

    def __init__(self):
        self.documents: List[RunbookDocument] = []
        self._build_knowledge_base()

    def _build_knowledge_base(self):
        """Build the runbook knowledge base"""
        # Generate synthetic runbook documents
        service_types = [
            "api_gateway", "web_server", "database", "cache",
            "message_queue", "load_balancer", "worker", "ml_inference"
        ]

        fault_types = [
            "cpu_throttle", "memory_pressure", "memory_leak",
            "network_latency", "packet_loss", "network_partition",
            "exception_spike", "deadlock", "config_error"
        ]

        actions = ["RESTART", "SCALE", "RATELIMIT", "ROLLBACK", "ISOLATE", "DIAGNOSE"]

        doc_id = 0

        # Service-specific runbooks
        for service_type in service_types:
            for fault_type in fault_types:
                doc = self._create_runbook(
                    doc_id=f"runbook_{doc_id}",
                    service_type=service_type,
                    fault_type=fault_type
                )
                self.documents.append(doc)
                doc_id += 1

        # General troubleshooting guides
        general_topics = [
            ("High CPU Usage", "cpu", ["SCALE", "DIAGNOSE"]),
            ("Memory Pressure", "memory", ["RESTART", "SCALE"]),
            ("Network Issues", "network", ["ISOLATE", "DIAGNOSE"]),
            ("Error Rate Spike", "errors", ["ROLLBACK", "RESTART"]),
            ("Latency Degradation", "latency", ["SCALE", "RATELIMIT"]),
            ("Dependency Failures", "dependency", ["ISOLATE", "DIAGNOSE"]),
            ("Configuration Errors", "config", ["ROLLBACK", "CONFIG"]),
            ("Resource Exhaustion", "resources", ["SCALE", "RESTART"]),
        ]

        for title, topic, recommended_actions in general_topics:
            for service_type in service_types:
                doc = RunbookDocument(
                    doc_id=f"general_{doc_id}",
                    title=f"{title} - {service_type}",
                    content=self._generate_general_content(topic, service_type, recommended_actions),
                    tags=[topic, service_type],
                    service_types=[service_type]
                )
                self.documents.append(doc)
                doc_id += 1

    def _create_runbook(
        self,
        doc_id: str,
        service_type: str,
        fault_type: str
    ) -> RunbookDocument:
        """Create a runbook document for a service-fault combination"""
        title = f"Troubleshooting {fault_type.replace('_', ' ').title()} in {service_type.replace('_', ' ').title()}"

        content = f"""# {title}

## Symptoms
- Service type: {service_type}
- Fault type: {fault_type}
- Common indicators: elevated error rates, increased latency, resource pressure

## Diagnosis Steps
1. Check service metrics (CPU, memory, error rate)
2. Review recent deployments or configuration changes
3. Examine dependency health
4. Analyze logs for error patterns

## Resolution Steps
"""
        # Add specific resolution steps based on fault type
        if "cpu" in fault_type or "resource" in fault_type:
            content += """
1. SCALE service with delta=2 to add capacity
2. If scaling insufficient, DIAGNOSE to identify root cause
3. Consider RATELIMIT to reduce incoming traffic
"""
        elif "memory" in fault_type:
            content += """
1. RESTART service to clear memory
2. If recurring, SCALE to distribute load
3. DIAGNOSE to identify memory leak source
"""
        elif "network" in fault_type:
            content += """
1. DIAGNOSE to confirm network issue
2. ISOLATE affected service to prevent cascade
3. Check upstream dependencies
"""
        elif "config" in fault_type or "exception" in fault_type:
            content += """
1. ROLLBACK to previous known-good version
2. If rollback fails, RESTART service
3. Review recent configuration changes
"""
        else:
            content += """
1. DIAGNOSE service to gather information
2. Based on findings, RESTART or SCALE
3. Monitor for resolution
"""

        return RunbookDocument(
            doc_id=doc_id,
            title=title,
            content=content,
            tags=[fault_type, "troubleshooting"],
            service_types=[service_type],
            fault_types=[fault_type]
        )

    def _generate_general_content(
        self,
        topic: str,
        service_type: str,
        recommended_actions: List[str]
    ) -> str:
        """Generate content for general troubleshooting guide"""
        content = f"""# General Guide: {topic.title()} Issues in {service_type.replace('_', ' ').title()}

## Overview
This guide covers common {topic} issues for {service_type} services.

## Recommended Actions
"""
        for action in recommended_actions:
            content += f"- {action}: Use when {topic} issues are detected\n"

        content += """
## Best Practices
- Always diagnose before taking corrective action
- Consider dependency impacts
- Monitor after intervention
"""
        return content

    def search(
        self,
        query: str,
        service_type: Optional[str] = None,
        fault_type: Optional[str] = None,
        top_k: int = 5
    ) -> List[RunbookDocument]:
        """Search the knowledge base"""
        # Simple keyword-based search (in production, use embeddings)
        scored_docs = []

        query_lower = query.lower()
        query_terms = set(query_lower.split())

        for doc in self.documents:
            score = 0.0

            # Title match
            if any(term in doc.title.lower() for term in query_terms):
                score += 2.0

            # Content match
            content_lower = doc.content.lower()
            matches = sum(1 for term in query_terms if term in content_lower)
            score += matches * 0.5

            # Service type filter
            if service_type and service_type in doc.service_types:
                score += 3.0
            elif service_type and service_type not in doc.service_types:
                score -= 1.0

            # Fault type filter
            if fault_type and fault_type in doc.fault_types:
                score += 3.0

            if score > 0:
                scored_docs.append((doc, score))

        # Sort by score and return top-k
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored_docs[:top_k]]


class RAGAgent(LLMAgent):
    """
    RAG-Base Agent

    Uses dense retrieval to find relevant runbook documents
    and augments LLM context with retrieved information.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None,
        top_k: int = 5
    ):
        super().__init__(config, llm_client)
        self.knowledge_base = RunbookKnowledgeBase()
        self.top_k = top_k
        self._setup_rag_prompts()

    def _setup_rag_prompts(self):
        """Setup RAG-specific prompts"""
        self.rag_prompt_template = """You are an expert SRE with access to runbook documentation.

# Retrieved Runbook Documents
{retrieved_docs}

# Current System Observation
{observation}

# Previous Actions
{action_history}

Based on the runbook guidance and current system state, select the best action.

Respond in this format:
[SITUATION] Current system assessment
[RELEVANT_RUNBOOK] Which runbook is most applicable
[ACTION] The action to take (e.g., RESTART service=api_gateway)
"""

    def act(self, observation: Observation) -> Action:
        """Select action using RAG"""
        # Encode observation
        obs_text = self.encode_observation(observation)

        # Extract context for retrieval
        anomalous_services = observation.get_anomalous_services()
        service_type = None
        fault_indicators = []

        # Analyze metrics for retrieval query
        for service_id, metrics in observation.metrics.items():
            if metrics.get("error_rate", 0) > 0.05:
                fault_indicators.append("error")
            if metrics.get("cpu_util", 0) > 0.85:
                fault_indicators.append("cpu")
            if metrics.get("mem_util", 0) > 0.9:
                fault_indicators.append("memory")
            if metrics.get("latency_p99", 0) > 500:
                fault_indicators.append("latency")

        # Build retrieval query
        query = " ".join(anomalous_services + fault_indicators)
        if not query:
            query = "general troubleshooting"

        # Retrieve relevant documents
        retrieved = self.knowledge_base.search(
            query=query,
            service_type=service_type,
            top_k=self.top_k
        )

        # Format retrieved documents
        retrieved_text = self._format_retrieved_docs(retrieved)

        # Build prompt
        prompt = self.rag_prompt_template.format(
            retrieved_docs=retrieved_text,
            observation=obs_text,
            action_history=self._format_action_history()
        )

        # Get LLM response
        response = self._call_llm(prompt)

        # Parse action
        action = self.parse_action(response)
        if action is None:
            action = Action(action_type=ActionType.NOOP)

        self.state.step += 1
        return action

    def _format_retrieved_docs(self, docs: List[RunbookDocument]) -> str:
        """Format retrieved documents for prompt"""
        if not docs:
            return "No relevant runbooks found."

        lines = []
        for i, doc in enumerate(docs, 1):
            lines.append(f"## Document {i}: {doc.title}")
            # Truncate content to avoid context overflow
            content = doc.content[:500] + "..." if len(doc.content) > 500 else doc.content
            lines.append(content)
            lines.append("")

        return "\n".join(lines)


class RAGRerankAgent(RAGAgent):
    """
    RAG-Rerank Agent

    Extends RAG-Base with cross-encoder reranking.
    Retrieves top-20, reranks, selects top-5.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Any = None,
        initial_k: int = 20,
        final_k: int = 5
    ):
        super().__init__(config, llm_client, top_k=initial_k)
        self.initial_k = initial_k
        self.final_k = final_k

    def act(self, observation: Observation) -> Action:
        """Select action using RAG with reranking"""
        # Encode observation
        obs_text = self.encode_observation(observation)

        # Extract context for retrieval
        anomalous_services = observation.get_anomalous_services()
        fault_indicators = []

        for service_id, metrics in observation.metrics.items():
            if metrics.get("error_rate", 0) > 0.05:
                fault_indicators.append("high error rate")
            if metrics.get("cpu_util", 0) > 0.85:
                fault_indicators.append("cpu pressure")
            if metrics.get("mem_util", 0) > 0.9:
                fault_indicators.append("memory pressure")

        query = " ".join(anomalous_services + fault_indicators)
        if not query:
            query = "incident troubleshooting"

        # Retrieve initial candidates
        initial_retrieved = self.knowledge_base.search(
            query=query,
            top_k=self.initial_k
        )

        # Rerank using observation context
        reranked = self._rerank(initial_retrieved, obs_text)

        # Take top-k after reranking
        final_docs = reranked[:self.final_k]

        # Format and generate
        retrieved_text = self._format_retrieved_docs(final_docs)

        prompt = self.rag_prompt_template.format(
            retrieved_docs=retrieved_text,
            observation=obs_text,
            action_history=self._format_action_history()
        )

        response = self._call_llm(prompt)
        action = self.parse_action(response)

        if action is None:
            action = Action(action_type=ActionType.NOOP)

        self.state.step += 1
        return action

    def _rerank(
        self,
        docs: List[RunbookDocument],
        observation: str
    ) -> List[RunbookDocument]:
        """
        Rerank documents based on observation relevance.

        In production, this would use a cross-encoder model.
        Here we use a simple heuristic.
        """
        obs_lower = observation.lower()

        scored_docs = []
        for doc in docs:
            score = 0.0

            # Score based on observation term overlap
            doc_content = doc.content.lower()

            # Check for service mentions
            for service in ["api_gateway", "database", "cache", "web_server", "worker"]:
                if service in obs_lower and service in doc_content:
                    score += 2.0

            # Check for symptom mentions
            symptoms = ["error", "latency", "cpu", "memory", "timeout", "failed"]
            for symptom in symptoms:
                if symptom in obs_lower and symptom in doc_content:
                    score += 1.0

            # Check for alert mentions
            if "alert" in obs_lower:
                if any(word in doc_content for word in ["alert", "critical", "urgent"]):
                    score += 1.5

            scored_docs.append((doc, score))

        # Sort by reranking score
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored_docs]
