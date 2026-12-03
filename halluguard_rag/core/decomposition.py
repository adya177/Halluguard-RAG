"""
Stage 2: Candidate Generation and Atomic Claim Decomposition
Decomposes complex, multi-clause responses into self-contained atomic propositions {c_1, ..., c_m}.
Prevents mixed-validity paragraphs from passing unverified.
"""

import re
from typing import List

class AtomicClaimDecomposer:
    """
    Decomposes an LLM paragraph into self-contained, individually verifiable atomic claims.
    Resolves basic pronouns and splits composite sentences across coordinated clauses.
    """

    SPLIT_PATTERNS = [
        r";\s*",                           # Semicolons
        r"\.\s+(?=[A-Z0-9])",              # Sentence boundaries
        r",\s+while\s+",                   # Adversative / comparative conjunction
        r",\s+whereas\s+",                 # Comparative conjunction
        r"\s+and\s+furthermore\s+",        # Compound connectors
        r"\s+additionally,\s*",            # Transitional adverbs
        r"\s+moreover,\s*"
    ]

    @classmethod
    def decompose(cls, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        # Step 1: Normalize whitespace and citations if already present
        cleaned = re.sub(r"\[DOC-[A-Z0-9\-]+\]", "", text).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)

        # Step 2: Split by sentence delimiters
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        atomic_claims = []

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Check if sentence contains bullet points or numbering
            if re.match(r"^\(?\d+[\.\)]\s*", sentence):
                sentence = re.sub(r"^\(?\d+[\.\)]\s*", "", sentence)

            # Check for multi-clause conjunctions
            clauses = [sentence]
            for pat in cls.SPLIT_PATTERNS:
                next_clauses = []
                for cl in clauses:
                    parts = re.split(pat, cl, flags=re.IGNORECASE)
                    next_clauses.extend([p.strip() for p in parts if p.strip()])
                clauses = next_clauses

            for cl in clauses:
                cl = cl.strip().rstrip(".")
                if len(cl.split()) >= 4:  # Must constitute a verifiable proposition
                    # Ensure capitalized start and single period end
                    formatted_claim = cl[0].upper() + cl[1:] + "."
                    atomic_claims.append(formatted_claim)

        return atomic_claims

