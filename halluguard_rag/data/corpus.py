"""
HalluGuard-RAG Knowledge Base & Benchmark Corpus
Domain-verified reference documents across University Policies, Computer Science,
Clinical Guidelines, and Financial Compliance.
"""

from dataclasses import dataclass
from typing import List

@dataclass
class DocumentChunk:
    doc_id: str
    domain: str
    title: str
    text: str
    key_entities: List[str]
    atomic_facts: List[str]

KNOWLEDGE_BASE: List[DocumentChunk] = [
    # Domain 1: University Academic Policies
    DocumentChunk(
        doc_id="DOC-UNIV-01",
        domain="University Policies",
        title="B.Tech Attendance & Examination Eligibility Regulations",
        text=(
            "Under the B.Tech Academic Regulations, every undergraduate student must maintain a minimum "
            "attendance of 75% in each registered theory and laboratory course to be eligible for the "
            "Semester End Examination (SEE). A condonation of up to 10% (allowing attendance between 65% and 74.9%) "
            "may be granted solely by the Vice-Chancellor on verified medical grounds supported by hospital records. "
            "Continuous Assessment Tests (CAT-1, CAT-2, and CAT-3) account for 50% Continuous Internal Evaluation (CIE) weightage, "
            "while the Semester End Examination accounts for the remaining 50% weightage."
        ),
        key_entities=["75%", "65%", "10%", "Vice-Chancellor", "CAT-1", "CAT-2", "CAT-3", "50%", "SEE", "CIE"],
        atomic_facts=[
            "Students must maintain a minimum attendance of 75% in each course for SEE eligibility.",
            "Medical condonation up to 10% (down to 65% attendance) requires approval from the Vice-Chancellor.",
            "Continuous Internal Evaluation (CAT-1, CAT-2, CAT-3) carries 50% weightage and SEE carries 50% weightage."
        ]
    ),
    DocumentChunk(
        doc_id="DOC-UNIV-02",
        domain="University Policies",
        title="CAT-3 Conference Paper & Mini Project Evaluation Rubric",
        text=(
            "For the CAT-3 Assignment in final and pre-final year B.Tech Computer Science courses, students must "
            "author a strictly 6-page IEEE double-column conference paper based on their Mini Project and deliver a "
            "technical presentation accompanied by a working demonstration model. The rubric allocates 40% to technical "
            "novelty and algorithmic formulation, 30% to experimental benchmarking and model execution, 20% to IEEE "
            "manuscript formatting compliance, and 10% to oral defense."
        ),
        key_entities=["CAT-3", "6-page", "IEEE", "40%", "30%", "20%", "10%", "Mini Project"],
        atomic_facts=[
            "The CAT-3 assignment requires a strictly 6-page IEEE double-column conference paper and working model demo.",
            "The evaluation rubric assigns 40% to novelty, 30% to implementation/benchmarking, 20% to IEEE formatting, and 10% to presentation."
        ]
    ),
    DocumentChunk(
        doc_id="DOC-UNIV-03",
        domain="University Policies",
        title="Credit Registration, Grading Scale, and CGPA Computation",
        text=(
            "The university follows a 10-point absolute and relative Choice Based Credit System (CBCS). "
            "An Outstanding (O) grade corresponds to 10 grade points (score >= 90), A+ corresponds to 9 grade points (80-89), "
            "A corresponds to 8 grade points (70-79), and B+ corresponds to 7 grade points (60-69). "
            "To qualify for the Bachelor of Technology degree with First Class with Distinction, a student must achieve "
            "a Cumulative Grade Point Average (CGPA) of at least 7.75 with zero history of backlogs."
        ),
        key_entities=["10-point", "CBCS", "10 grade points", "9 grade points", "7.75", "CGPA"],
        atomic_facts=[
            "An O grade yields 10 grade points, A+ yields 9 grade points, A yields 8 grade points, and B+ yields 7 grade points.",
            "First Class with Distinction requires a minimum CGPA of 7.75 with no backlog history."
        ]
    ),

    # Domain 2: Computer Science & Systems Engineering
    DocumentChunk(
        doc_id="DOC-CS-01",
        domain="Computer Science",
        title="Transformer Self-Attention Complexity and Scaling Laws",
        text=(
            "The standard Transformer architecture introduced by Vaswani et al. computes scaled dot-product attention "
            "as Attention(Q, K, V) = softmax((QK^T) / sqrt(d_k))V, where d_k is the key dimension. "
            "For an input sequence of length n and hidden dimension d, standard self-attention exhibits O(n^2 * d) "
            "time complexity and O(n^2) memory complexity due to the pairwise token attention matrix. "
            "Scaling temperature by sqrt(d_k) prevents dot products from growing large in magnitude and pushing softmax into regions with vanishingly small gradients."
        ),
        key_entities=["Vaswani", "sqrt(d_k)", "O(n^2 * d)", "O(n^2)", "softmax", "self-attention"],
        atomic_facts=[
            "Scaled dot-product attention divides QK^T by sqrt(d_k) before applying softmax.",
            "Standard Transformer self-attention has O(n^2 * d) time complexity and O(n^2) memory complexity for sequence length n.",
            "Scaling by sqrt(d_k) prevents large dot products from saturating softmax into vanishing gradient regions."
        ]
    ),
    DocumentChunk(
        doc_id="DOC-CS-02",
        domain="Computer Science",
        title="Retrieval-Augmented Generation (RAG) & Hybrid Search Formulation",
        text=(
            "Retrieval-Augmented Generation (RAG), formulated by Lewis et al., combines a parametric sequence-to-sequence "
            "generator with a non-parametric dense vector index accessed via Maximum Inner Product Search (MIPS). "
            "While Dense Passage Retrieval (DPR) using Siamese bi-encoders excels at semantic synonym matching, "
            "it often underperforms sparse BM25 lexical retrieval on exact alphanumeric codes, course IDs, and rare proper nouns. "
            "Hybrid RAG fuses normalized BM25 and dense cosine similarity scores via convex combination S_hyb = alpha * S_dense + (1 - alpha) * S_bm25."
        ),
        key_entities=["Lewis", "MIPS", "DPR", "BM25", "Siamese", "alpha", "S_hyb"],
        atomic_facts=[
            "RAG combines parametric generator memory with non-parametric passage retrieval via MIPS.",
            "Dense bi-encoders capture semantic similarity whereas sparse BM25 excels on exact lexical and alphanumeric tokens.",
            "Hybrid RAG combines dense and BM25 scores using a convex weight alpha."
        ]
    ),
    DocumentChunk(
        doc_id="DOC-CS-03",
        domain="Computer Science",
        title="Database Indexing: B+ Trees vs. LSM Trees in Storage Engines",
        text=(
            "Relational database management systems such as PostgreSQL and MySQL InnoDB use B+ Tree indexes, "
            "which store all record payloads or pointers in sorted leaf nodes linked sequentially for O(log_B N + K) range scans. "
            "Write-intensive NoSQL stores such as Apache Cassandra and RocksDB use Log-Structured Merge (LSM) trees, "
            "which buffer writes sequentially in an in-memory MemTable and flush immutable Sorted String Tables (SSTables) to disk, "
            "optimizing write throughput at the cost of background compaction overhead and read amplification."
        ),
        key_entities=["PostgreSQL", "InnoDB", "B+ Tree", "O(log_B N + K)", "LSM", "MemTable", "SSTables", "RocksDB"],
        atomic_facts=[
            "B+ Trees store data pointers in linked leaf nodes enabling O(log_B N + K) range queries.",
            "LSM trees buffer writes in an in-memory MemTable and flush immutable SSTables to disk for high write throughput."
        ]
    ),

    # Domain 3: Healthcare & Clinical Guidelines
    DocumentChunk(
        doc_id="DOC-MED-01",
        domain="Clinical Guidelines",
        title="Type 2 Diabetes Mellitus Diagnostic Thresholds (ADA Standards)",
        text=(
            "According to clinical diagnostic standards, Type 2 Diabetes Mellitus is diagnosed when a patient exhibits "
            "a glycated hemoglobin (HbA1c) level of >= 6.5%, a fasting plasma glucose (FPG) level of >= 126 mg/dL (7.0 mmol/L) "
            "after at least 8 hours of caloric fasting, or a 2-hour plasma glucose level of >= 200 mg/dL (11.1 mmol/L) "
            "during a 75-gram oral glucose tolerance test (OGTT). Prediabetes is defined by an HbA1c range of 5.7% to 6.4% "
            "or fasting plasma glucose between 100 mg/dL and 125 mg/dL."
        ),
        key_entities=["6.5%", "126 mg/dL", "200 mg/dL", "75-gram", "5.7%", "6.4%", "100 mg/dL", "125 mg/dL", "HbA1c"],
        atomic_facts=[
            "Diabetes diagnosis requires HbA1c >= 6.5%, fasting plasma glucose >= 126 mg/dL, or 2-hour OGTT >= 200 mg/dL.",
            "Prediabetes is classified by HbA1c between 5.7% and 6.4% or fasting glucose of 100 to 125 mg/dL."
        ]
    ),
    DocumentChunk(
        doc_id="DOC-MED-02",
        domain="Clinical Guidelines",
        title="Hypertension Staging and First-Line Antihypertensive Protocol",
        text=(
            "Clinical blood pressure guidelines classify Normal blood pressure as systolic < 120 mmHg and diastolic < 80 mmHg. "
            "Elevated blood pressure is defined as systolic 120-129 mmHg and diastolic < 80 mmHg. "
            "Stage 1 Hypertension spans systolic 130-139 mmHg or diastolic 80-89 mmHg, while Stage 2 Hypertension is defined "
            "as systolic >= 140 mmHg or diastolic >= 90 mmHg. First-line pharmacotherapy includes thiazide diuretics, "
            "calcium channel blockers (CCBs), ACE inhibitors, or angiotensin receptor blockers (ARBs)."
        ),
        key_entities=["120 mmHg", "80 mmHg", "130-139 mmHg", "80-89 mmHg", "140 mmHg", "90 mmHg", "Stage 1", "Stage 2"],
        atomic_facts=[
            "Normal blood pressure is < 120/80 mmHg; Stage 1 hypertension is 130-139/80-89 mmHg; Stage 2 is >= 140/90 mmHg.",
            "First-line therapy comprises thiazide diuretics, CCBs, ACE inhibitors, or ARBs."
        ]
    ),

    # Domain 4: Financial & Regulatory Compliance
    DocumentChunk(
        doc_id="DOC-FIN-01",
        domain="Financial Compliance",
        title="RBI Digital Payment Security & Two-Factor Authentication Mandate",
        text=(
            "Reserve Bank of India (RBI) digital payment security guidelines mandate Additional Factor of Authentication (AFA) "
            "for all domestic card-not-present and Unified Payments Interface (UPI) transactions. "
            "For recurring e-mandates and contactless card transactions, auto-debit execution without manual OTP intervention "
            "is permitted up to INR 15,000 per transaction (and up to INR 1,00,000 for mutual fund subscriptions, insurance premiums, "
            "and credit card bill repayments), provided pre-debit notification is sent at least 24 hours prior to debit."
        ),
        key_entities=["RBI", "AFA", "UPI", "INR 15,000", "INR 1,00,000", "24 hours", "OTP"],
        atomic_facts=[
            "RBI mandates Additional Factor of Authentication (AFA) for domestic digital and UPI payments.",
            "Recurring e-mandates up to INR 15,000 (INR 1,00,000 for mutual funds/insurance) can execute without OTP if a 24-hour pre-debit notice is sent."
        ]
    ),
    DocumentChunk(
        doc_id="DOC-FIN-02",
        domain="Financial Compliance",
        title="Basel III Capital Adequacy and Liquidity Coverage Ratio Standards",
        text=(
            "Under the Basel III international banking regulatory framework implemented in India, scheduled commercial banks "
            "must maintain a minimum Common Equity Tier 1 (CET1) ratio of 5.5% of Risk-Weighted Assets (RWA), a minimum Tier 1 "
            "capital ratio of 7.0%, and a minimum Total Capital Adequacy Ratio (CRAR) of 9.0%, plus a Capital Conservation Buffer (CCB) "
            "of 2.5%, bringing the effective total capital requirement to 11.5%. Banks must also maintain a Liquidity Coverage Ratio (LCR) >= 100%."
        ),
        key_entities=["Basel III", "5.5%", "7.0%", "9.0%", "2.5%", "11.5%", "100%", "CET1", "CRAR", "LCR"],
        atomic_facts=[
            "Basel III in India mandates 5.5% CET1, 7.0% Tier 1, and 9.0% Total CRAR plus a 2.5% Capital Conservation Buffer (11.5% total).",
            "Scheduled commercial banks must maintain a Liquidity Coverage Ratio (LCR) of at least 100%."
        ]
    )
]

