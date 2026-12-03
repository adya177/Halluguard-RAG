"""
Unit Tests for HalluGuard-RAG Core Equations (1) to (7)
Verifies exact compliance with the IEEE Conference Paper specifications.
"""

import unittest
import sys
import os

# Ensure package root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from halluguard_rag.data.corpus import KNOWLEDGE_BASE
from halluguard_rag.core.retriever import OkapiBM25Retriever, DenseSemanticRetriever, AdaptiveHybridRetriever
from halluguard_rag.core.decomposition import AtomicClaimDecomposer
from halluguard_rag.core.verifier import TriFactorClaimVerifier
from halluguard_rag.core.synthesizer import SelfCorrectingSynthesizer
from halluguard_rag import HalluGuardRAGPipeline


class TestHalluGuardRAG(unittest.TestCase):

    def setUp(self):
        self.corpus = KNOWLEDGE_BASE
        self.pipeline = HalluGuardRAGPipeline(self.corpus, alpha=0.60, tau=0.65)

    def test_equation_1_bm25_retrieval(self):
        """Test Eq. (1): Okapi BM25 scores are normalized in [0, 1]."""
        retriever = OkapiBM25Retriever(self.corpus)
        scores = retriever.score_all("minimum attendance required for SEE")
        self.assertEqual(len(scores), len(self.corpus))
        self.assertAlmostEqual(max(scores), 1.0, places=4)
        self.assertGreaterEqual(min(scores), 0.0)

    def test_equation_2_dense_scoring(self):
        """Test Eq. (2): Dense Semantic Cosine scores are normalized in [0, 1]."""
        dense = DenseSemanticRetriever(self.corpus)
        scores = dense.score_all("quadratic memory bottleneck in transformer attention")
        self.assertEqual(len(scores), len(self.corpus))
        self.assertAlmostEqual(max(scores), 1.0, places=4)

    def test_equation_3_convex_hybrid_fusion(self):
        """Test Eq. (3): Convex combination S_hyb = alpha * S_dense + (1 - alpha) * S_BM25 at alpha = 0.60."""
        hybrid = AdaptiveHybridRetriever(self.corpus, default_alpha=0.60)
        results = hybrid.retrieve("B.Tech CAT-3 conference paper evaluation rubric", top_k=2)
        self.assertEqual(len(results), 2)
        top_doc = results[0]
        # DOC-UNIV-02 should be ranked top
        self.assertEqual(top_doc["doc_id"], "DOC-UNIV-02")
        expected_hyb = 0.60 * top_doc["dense_score"] + 0.40 * top_doc["bm25_score"]
        self.assertAlmostEqual(top_doc["hybrid_score"], expected_hyb, places=2)

    def test_stage_2_atomic_claim_decomposition(self):
        """Test Stage 2: Splitting complex sentences into atomic propositions."""
        text = "Under the B.Tech regulations, students must maintain 75% attendance; furthermore, condonation requires approval."
        claims = AtomicClaimDecomposer.decompose(text)
        self.assertGreaterEqual(len(claims), 2)
        for c in claims:
            self.assertTrue(c.endswith("."))

    def test_equation_4_entity_numerical_precision(self):
        """Test Eq. (4): Entity and Numerical Precision score S_entity."""
        claim_true = "Students must maintain a minimum attendance of 75% in each registered course."
        claim_false = "Students must maintain a minimum attendance of 50% in each registered course."
        evidence = self.corpus[0].text  # Has 75%, 65%, 10%

        entities_true = TriFactorClaimVerifier.extract_entities_and_numbers(claim_true)
        entities_false = TriFactorClaimVerifier.extract_entities_and_numbers(claim_false)
        ev_entities = set(TriFactorClaimVerifier.extract_entities_and_numbers(evidence))

        self.assertIn("75%", entities_true)
        self.assertIn("75%", ev_entities)
        self.assertIn("50%", entities_false)
        self.assertNotIn("50%", ev_entities)

    def test_equation_5_tri_factor_verification_functional(self):
        """Test Eq. (5): V(c_j, C_q) weights beta_1=0.45, beta_2=0.30, beta_3=0.25."""
        verifier = TriFactorClaimVerifier(beta_1=0.45, beta_2=0.30, beta_3=0.25, tau=0.65)
        top_docs = [
            {"doc_id": "DOC-UNIV-01", "title": self.corpus[0].title, "text": self.corpus[0].text, "atomic_facts": self.corpus[0].atomic_facts}
        ]

        # Valid Claim
        res_valid = verifier.evaluate_claim("Students must maintain a minimum attendance of 75% in each course.", top_docs)
        self.assertEqual(res_valid["status"], "SUPPORTED")
        self.assertGreaterEqual(res_valid["verification_score"], 0.65)
        self.assertEqual(res_valid["cited_doc"], "DOC-UNIV-01")

        # Contradicted Numerical Claim
        res_invalid = verifier.evaluate_claim("The Head of Department can waive attendance down to 50% without medical records.", top_docs)
        self.assertEqual(res_invalid["status"], "CONTRADICTED")
        self.assertLess(res_invalid["verification_score"], 0.40)
        self.assertIsNone(res_invalid["cited_doc"])

    def test_equation_6_pruning_and_provenance_synthesis(self):
        """Test Eq. (6): Pruning unverified claims and attaching [DOC-ID] citations."""
        query = "What is the minimum attendance required for SEE?"
        candidate_claims = [
            "Students must maintain a minimum attendance of 75% in each registered course to be eligible for SEE.",
            "The Head of Department alone can waive attendance down to 50% without medical certificates."
        ]
        out = self.pipeline.run(query, candidate_claims)

        # 1 valid, 1 hallucinated
        self.assertEqual(out["supported_count"], 1)
        self.assertEqual(out["pruned_count"], 1)
        self.assertEqual(out["post_filter_faithfulness"], 1.0)
        self.assertIn("[DOC-UNIV-01]", out["final_verified_response"])
        self.assertNotIn("50%", out["final_verified_response"])

    def test_extractive_fallback_on_total_pruning(self):
        """Test Extractive Fallback: Triggers when all candidate claims are contradicted."""
        query = "What is the minimum attendance required for SEE?"
        all_hallucinations = [
            "Attendance is completely optional for all students.",
            "Deans can waive attendance down to 10% on verbal request."
        ]
        out = self.pipeline.run(query, all_hallucinations)
        self.assertTrue(out["fallback_triggered"])
        self.assertEqual(out["post_filter_faithfulness"], 1.0)
        # Should contain ground-truth facts from DOC-UNIV-01
        self.assertIn("DOC-UNIV-01", out["final_verified_response"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

