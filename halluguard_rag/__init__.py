"""
HalluGuard-RAG: A Hybrid Retrieval-Augmented Generation Framework with
Claim-Level Entailment Verification for Mitigating Hallucinations in Large Language Models

Authors:
  - Adya (USN: [USN omitted], Dept. of CSE, Dayananda Sagar University)
  - Kapika Achumi (USN: [USN omitted], Dept. of CSE, Dayananda Sagar University)
  - Kaushik Chatterjee (USN: [USN omitted], Dept. of CSE, Dayananda Sagar University)
  - Kanika Payal (USN: [USN omitted], Dept. of CSE, Dayananda Sagar University)
  - Faculty Guide: Prof. Akmal Ahmad (Dept. of CSE, Dayananda Sagar University)
"""

__version__ = "2.0.0-advanced"

from .data.corpus import KNOWLEDGE_BASE, DocumentChunk
from .core.retriever import AdaptiveHybridRetriever, OkapiBM25Retriever, DenseSemanticRetriever
from .core.decomposition import AtomicClaimDecomposer
from .core.verifier import TriFactorClaimVerifier
from .core.synthesizer import SelfCorrectingSynthesizer
from .benchmarks.evaluator import BenchmarkSuite

class HalluGuardRAGPipeline:
    """
    End-to-end 4-stage pipeline:
      Stage 1: Hybrid Lexical-Semantic Retrieval
      Stage 2: Candidate Generation & Atomic Decomposition
      Stage 3: Tri-Factor Claim-Level Entailment Verification
      Stage 4: Self-Correcting Pruning & Cited Synthesis
    """

    def __init__(self, corpus=None, alpha: float = 0.60, tau: float = 0.65):
        self.corpus = corpus or KNOWLEDGE_BASE
        self.alpha = alpha
        self.tau = tau
        self.retriever = AdaptiveHybridRetriever(self.corpus, default_alpha=self.alpha)
        self.decomposer = AtomicClaimDecomposer()
        self.verifier = TriFactorClaimVerifier(tau=self.tau)
        self.synthesizer = SelfCorrectingSynthesizer()

    def run(self, query: str, candidate_text_or_claims, custom_alpha: float = None, custom_tau: float = None):
        alpha = custom_alpha if custom_alpha is not None else self.alpha
        tau = custom_tau if custom_tau is not None else self.tau

        # Stage 1: Retrieval
        retrieved_docs = self.retriever.retrieve(query, top_k=2, alpha=alpha)

        # Stage 2: Decomposition (if string provided, decompose; if list, use directly)
        if isinstance(candidate_text_or_claims, str):
            atomic_claims = self.decomposer.decompose(candidate_text_or_claims)
        else:
            atomic_claims = list(candidate_text_or_claims)

        # Stage 3: Tri-Factor Verification
        evaluations = [self.verifier.evaluate_claim(c, retrieved_docs, custom_tau=tau) for c in atomic_claims]

        # Stage 4: Synthesize
        synth_result = self.synthesizer.synthesize(evaluations, retrieved_docs)

        return {
            "query": query,
            "retrieved_passages": retrieved_docs,
            "claim_evaluations": evaluations,
            "final_verified_response": synth_result["final_verified_response"],
            "pre_filter_faithfulness": synth_result["pre_filter_faithfulness"],
            "post_filter_faithfulness": synth_result["post_filter_faithfulness"],
            "supported_count": synth_result["supported_claims_count"],
            "pruned_count": synth_result["pruned_claims_count"],
            "fallback_triggered": synth_result["fallback_triggered"]
        }

