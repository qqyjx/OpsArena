"""
Baseline Implementations for SandboxEvol Comparison

Implements 7 baseline methods from the experiment plan:
1. RAG-Base: Dense retrieval with knowledge base
2. RAG-Rerank: RAG with cross-encoder reranking
3. SFT-Incidents: Fine-tuned on historical incidents
4. SFT-Synthetic: Fine-tuned on simulator data
5. ReAct: Zero-shot prompting with reasoning
6. Reflexion: ReAct with episodic memory
7. RLHF-Human: Human preference DPO training
"""

from .rag import RAGAgent, RAGRerankAgent
from .sft import SFTIncidentsAgent, SFTSyntheticAgent
from .react import ReActAgent
from .reflexion import ReflexionAgent
from .rlhf import RLHFHumanAgent

__all__ = [
    "RAGAgent", "RAGRerankAgent",
    "SFTIncidentsAgent", "SFTSyntheticAgent",
    "ReActAgent", "ReflexionAgent",
    "RLHFHumanAgent"
]
