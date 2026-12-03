"""
Stage 1: Adaptive Lexical-Semantic Hybrid Retriever (Okapi BM25 + Dense Latent SVD)
Implements Equations (1), (2), and (3) from the IEEE paper:
  - Eq. (1): Okapi BM25 with Robertson-Zaragoza parameterization (k1 = 1.5, b = 0.75)
  - Eq. (2): Dense Semantic Representation via SVD / Latent Semantic Subspace
  - Eq. (3): Adaptive Convex Fusion S_hyb = alpha * S_dense + (1 - alpha) * S_BM25
"""

import math
import re
from typing import List, Dict, Any, Tuple, Optional

# Optional NumPy integration with graceful pure-Python fallback
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

class TextTokenizer:
    """Tokenization and n-gram extraction for domain terminology and alphanumeric codes."""
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "for", "and", "or",
        "by", "on", "with", "as", "at", "from", "that", "be", "this", "it", "an", "its", "can"
    }

    @staticmethod
    def tokenize(text: str) -> List[str]:
        # Keep alphanumeric, percentage, +, -, periods inside numbers
        return re.findall(r"[a-z0-9\+\-\.%]+", text.lower())

    @staticmethod
    def extract_ngrams(tokens: List[str]) -> List[str]:
        unigrams = list(tokens)
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        return unigrams + bigrams


class OkapiBM25Retriever:
    """
    Implements Equation (1): Probabilistic Lexical Retrieval (Okapi BM25).
      k1 = 1.5 (term frequency saturation)
      b  = 0.75 (document length normalization)
    """
    def __init__(self, corpus: List[Any], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.N = len(corpus)
        self.doc_tokens = [TextTokenizer.tokenize(d.title + " " + d.text) for d in corpus]
        self.doc_lengths = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lengths) / max(1, self.N)

        # Document frequency mapping
        self.df: Dict[str, int] = {}
        for toks in self.doc_tokens:
            for term in set(toks):
                self.df[term] = self.df.get(term, 0) + 1

    def compute_idf(self, term: str) -> float:
        n_t = self.df.get(term, 0)
        return math.log(1.0 + (self.N - n_t + 0.5) / (n_t + 0.5))

    def score_all(self, query: str) -> List[float]:
        q_tokens = TextTokenizer.tokenize(query)
        scores = []
        for i, doc_toks in enumerate(self.doc_tokens):
            dl = self.doc_lengths[i]
            tf_map: Dict[str, int] = {}
            for t in doc_toks:
                tf_map[t] = tf_map.get(t, 0) + 1

            doc_score = 0.0
            for qt in q_tokens:
                if qt in tf_map:
                    idf = self.compute_idf(qt)
                    tf = tf_map[qt]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                    doc_score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append(doc_score)

        # Max-normalize to [0, 1]
        max_s = max(scores) if scores and max(scores) > 0 else 1.0
        return [s / max_s for s in scores]


class DenseSemanticRetriever:
    """
    Implements Equation (2): Dense Latent Semantic Scoring via SVD / Cosine Subspace.
    Maps unigram-bigram representations into a low-rank latent semantic space.
    """
    def __init__(self, corpus: List[Any], latent_dim: int = 8):
        self.corpus = corpus
        self.N = len(corpus)
        self.latent_dim = min(latent_dim, self.N)

        raw_texts = [f"{d.domain} {d.title} {d.text} {' '.join(d.atomic_facts)}" for d in corpus]
        self.doc_ngrams = [TextTokenizer.extract_ngrams(TextTokenizer.tokenize(t)) for t in raw_texts]

        # Vocabulary indexing
        vocab_set = sorted({ng for ngs in self.doc_ngrams for ng in ngs})
        self.vocab = {term: idx for idx, term in enumerate(vocab_set)}
        self.V = len(self.vocab)

        # Document frequency and IDF vector
        self.df = [0] * self.V
        for ngs in self.doc_ngrams:
            for term in set(ngs):
                self.df[self.vocab[term]] += 1
        self.idf = [math.log((self.N + 1.0) / (self.df[i] + 1.0)) + 1.0 for i in range(self.V)]

        # Precompute document vectors
        if HAS_NUMPY:
            self._init_numpy_svd()
        else:
            self._init_fallback_vectors()

    def _init_numpy_svd(self):
        tfidf_mat = np.zeros((self.N, self.V), dtype=float)
        for i, ngs in enumerate(self.doc_ngrams):
            tf_counts = {}
            for ng in ngs:
                tf_counts[ng] = tf_counts.get(ng, 0) + 1
            for ng, cnt in tf_counts.items():
                col = self.vocab[ng]
                sublinear_tf = 1.0 + np.log(cnt)
                tfidf_mat[i, col] = sublinear_tf * self.idf[col]

        norms = np.linalg.norm(tfidf_mat, axis=1, keepdims=True) + 1e-9
        self.tfidf_matrix = tfidf_mat / norms

        # SVD projection
        u, s, vt = np.linalg.svd(self.tfidf_matrix, full_matrices=False)
        k = min(self.latent_dim, len(s))
        self.svd_basis = vt[:k, :]
        projected = np.dot(self.tfidf_matrix, self.svd_basis.T)
        p_norms = np.linalg.norm(projected, axis=1, keepdims=True) + 1e-9
        self.dense_matrix = projected / p_norms

    def _init_fallback_vectors(self):
        self.doc_sparse = []
        for ngs in self.doc_ngrams:
            counts = {}
            for ng in ngs:
                counts[ng] = counts.get(ng, 0) + 1
            vec = {self.vocab[ng]: (1.0 + math.log(cnt)) * self.idf[self.vocab[ng]] for ng, cnt in counts.items()}
            norm = math.sqrt(sum(v*v for v in vec.values())) + 1e-9
            self.doc_sparse.append({k: v / norm for k, v in vec.items()})

    def score_all(self, query: str) -> List[float]:
        q_ngrams = TextTokenizer.extract_ngrams(TextTokenizer.tokenize(query))
        q_counts = {}
        for ng in q_ngrams:
            if ng in self.vocab:
                q_counts[ng] = q_counts.get(ng, 0) + 1

        if not q_counts:
            return [0.0] * self.N

        if HAS_NUMPY:
            q_vec = np.zeros(self.V, dtype=float)
            for ng, cnt in q_counts.items():
                col = self.vocab[ng]
                q_vec[col] = (1.0 + np.log(cnt)) * self.idf[col]
            q_norm = np.linalg.norm(q_vec) + 1e-9
            q_tfidf = q_vec / q_norm
            q_proj = np.dot(q_tfidf, self.svd_basis.T)
            q_proj = q_proj / (np.linalg.norm(q_proj) + 1e-9)

            cos_svd = np.dot(self.dense_matrix, q_proj)
            cos_tfidf = np.dot(self.tfidf_matrix, q_tfidf)
            dense_scores = 0.5 * np.clip(cos_svd, 0, 1) + 0.5 * np.clip(cos_tfidf, 0, 1)
            max_s = float(np.max(dense_scores))
            if max_s > 0:
                dense_scores = dense_scores / max_s
            return [round(float(s), 4) for s in dense_scores]
        else:
            q_sparse = {self.vocab[ng]: (1.0 + math.log(cnt)) * self.idf[self.vocab[ng]] for ng, cnt in q_counts.items()}
            norm_q = math.sqrt(sum(v*v for v in q_sparse.values())) + 1e-9
            q_unit = {k: v / norm_q for k, v in q_sparse.items()}

            scores = []
            for d_vec in self.doc_sparse:
                sim = sum(q_unit[k] * d_vec[k] for k in q_unit if k in d_vec)
                scores.append(max(0.0, sim))
            max_s = max(scores) if scores and max(scores) > 0 else 1.0
            return [round(s / max_s, 4) for s in scores]


class AdaptiveHybridRetriever:
    """
    Implements Equation (3):
      S_hyb(q, d_i) = alpha * S_dense(q, d_i) + (1 - alpha) * S_BM25(q, d_i)
    """
    def __init__(self, corpus: List[Any], default_alpha: float = 0.60):
        self.corpus = corpus
        self.default_alpha = default_alpha
        self.bm25_retriever = OkapiBM25Retriever(corpus)
        self.dense_retriever = DenseSemanticRetriever(corpus)

    def retrieve(self, query: str, top_k: int = 2, alpha: Optional[float] = None, mode: str = "hybrid") -> List[Dict[str, Any]]:
        if alpha is None:
            alpha = self.default_alpha

        s_bm25 = self.bm25_retriever.score_all(query)
        s_dense = self.dense_retriever.score_all(query)

        if mode == "bm25":
            s_final = s_bm25
        elif mode == "dense":
            s_final = s_dense
        else:
            s_final = [alpha * sd + (1.0 - alpha) * sb for sd, sb in zip(s_dense, s_bm25)]

        indexed_scores = list(enumerate(s_final))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        top_indices = indexed_scores[:top_k]

        results = []
        for idx, score in top_indices:
            doc = self.corpus[idx]
            results.append({
                "doc_id": doc.doc_id,
                "domain": doc.domain,
                "title": doc.title,
                "text": doc.text,
                "bm25_score": round(float(s_bm25[idx]), 4),
                "dense_score": round(float(s_dense[idx]), 4),
                "hybrid_score": round(float(score), 4),
                "key_entities": doc.key_entities,
                "atomic_facts": doc.atomic_facts
            })
        return results

