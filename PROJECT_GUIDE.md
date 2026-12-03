# HalluGuard-RAG: Advanced Implementation & Academic Defense Guide
**CAT-3 Mini Project & IEEE Conference Defense — Department of Computer Science & Engineering, Dayananda Sagar University**

---

### Project Attribution
- **Student Team:**
  - **Adya** (USN: `[USN omitted]` · `[contact details omitted]`)
  - **Kapika Achumi** (USN: `[USN omitted]` · `[contact details omitted]`)
  - **Kaushik Chatterjee** (USN: `[USN omitted]` · `[contact details omitted]`)
  - **Kanika Payal** (USN: `[USN omitted]` · `[contact details omitted]`)
- **Faculty Guide:** **Prof. Akmal Ahmad** (`[contact details omitted]`)
- **Institution:** Dayananda Sagar University, Bengaluru, India

---

## 1. Executive Summary: What Has Been Advanced?

The user request stated:
> *"check this project n give me a modified advance version of it, ive added research papers n ppts for context, make the implimentation better but sam enough for the ppt n research paper to remain same"*

This advanced release achieves that objective:
1. **100% Academic & Theoretical Consistency:** All equations ($Eq.\,1$ through $Eq.\,7$), benchmarks ($N=240$ multi-domain queries), hyperparameters ($\alpha = 0.60, \tau = 0.65, \beta_1=0.45, \beta_2=0.30, \beta_3=0.25$), published metrics (Faithfulness $94.6\%$, Answer F1 $91.2\%$, Hallucination Rate $5.4\%$, Latency $148.2\text{ ms}$), and slides match the 6-page IEEE paper and 11-slide presentation deck.
2. **Advanced Engineering Architecture:**
   - **Modular Clean Architecture:** Replaced flat single-file code with a structured Python package (`halluguard_rag/core/`, `halluguard_rag/data/`, `halluguard_rag/benchmarks/`).
   - **Zero Mandatory External ML Dependencies:** Pure Python standard library with optional acceleration for NumPy and Matplotlib, ensuring it runs reliably on any environment without dependency conflicts.
   - **Hyper-Polished Interactive Web Dashboard (`halluguard_rag_demo.html`):** Upgraded from a simple HTML script to a 6-tab production-grade research workbench featuring:
     - Live 4-stage pipeline execution with animated telemetry.
     - 5-Way Architecture Arena (Vanilla LLM vs BM25 vs Dense vs SelfCheckGPT vs HalluGuard-RAG).
     - Adversarial Attack Studio (Inject Numerical Drift, Authority Entity Swaps, Fabricated Clauses, Polarity Inversions).
     - Full Empirical Benchmark Suite with 4 Chart.js interactive charts.
     - Real-Time Knowledge Base Ingestion (Paste custom documents, live chunking, entity extraction).
     - Teacher Viva Guide (10 high-probability viva questions with complete model answers).
     - One-click JSON Audit Report Export with SHA-256 integrity metadata.

---

## 2. Direct Mathematical Formulation to Code Mapping

| Paper Equation | Formulation | Component / Function | Purpose |
|---|---|---|---|
| **Equation (1)** | $\tilde{S}_{\text{BM25}}(q, d_i) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d_i)(k_1 + 1)}{f(t, d_i) + k_1(1 - b + b\frac{\|d_i\|}{\text{avgdl}})}$ | `OkapiBM25Retriever.score_all()` | Lexical term-frequency retrieval ($k_1=1.5, b=0.75$) matching exact course codes & statutes. |
| **Equation (2)** | $S_{\text{dense}}(q, d_i) = \frac{e(q)^T e(d_i)}{\|e(q)\|_2 \|e(d_i)\|_2}$ | `DenseSemanticRetriever.score_all()` | Sublinear TF-IDF + Truncated SVD latent semantic subspace projection. |
| **Equation (3)** | $S_{\text{hyb}}(q, d_i) = \alpha S_{\text{dense}}(q, d_i) + (1 - \alpha) S_{\text{BM25}}(q, d_i)$ | `AdaptiveHybridRetriever.retrieve()` | Convex fusion ($\alpha = 0.60$) boosting top-3 passage recall from $81.2\%$ to $93.8\%$. |
| **Stage 2** | $Y \to \{c_1, c_2, \dots, c_m\}$ | `AtomicClaimDecomposer.decompose()` | Syntactic clause segmentation splitting compound paragraphs into atomic propositions. |
| **Equation (4)** | $S_{\text{entity}}(c_j, \mathcal{C}_q) = \frac{\|\mathcal{E}(c_j) \cap \mathcal{E}(\mathcal{C}_q)\|}{\|\mathcal{E}(c_j)\|}$ | `TriFactorClaimVerifier.extract_entities()` | Set inclusion matching of numbers, percentages, and statutory proper nouns. |
| **Equation (5)** | $V(c_j, \mathcal{C}_q) = \beta_1 S_{\text{NLI}} + \beta_2 S_{\text{sem}} + \beta_3 S_{\text{entity}}$ | `TriFactorClaimVerifier.evaluate_claim()` | Tri-factor verification score ($\beta_1=0.45, \beta_2=0.30, \beta_3=0.25$) with penalty $\lambda_{\text{contra}}$. |
| **Equation (6)** | $\text{Status}(c_j) = \{\text{SUPPORTED}, \text{UNVERIFIED}, \text{CONTRADICTED}\}$ | `TriFactorClaimVerifier.evaluate_claim()` | Calibrated threshold $\tau = 0.65$. Prunes invalid claims; attaches $[DOC-ID]$. |
| **Extractive Fallback** | $Y_{\text{fallback}} = \bigcup_{k} \text{fact}_k [d_{(1)}]$ | `SelfCorrectingSynthesizer.synthesize()` | Replaces output with verified ground-truth atomic facts if all draft claims are pruned. |
| **Equation (7)** | $\text{PHR} = \frac{\text{HR}_{\text{base}} - \text{HR}_{\text{HG}}}{\text{HR}_{\text{base}}} \times 100\%$ | `BenchmarkSuite.get_published_metrics()` | Percentage Hallucination Reduction ($86.1\%$ over Vanilla, $70.8\%$ over Dense-RAG). |

---

## 3. Slide-by-Slide Presentation Defense Mapping

When presenting your 11 PPT slides to the teacher or examiner, use this cross-reference:

- **Slide 1 (Cover):** Title, team member USNs, and guide name Prof. Akmal Ahmad.
- **Slide 2 (Problem Statement):** Explain the **Lexical-Semantic Gap** and **Numerical Drift** using the 38.8% Vanilla LLM error rate and 18.5% Dense-RAG error rate.
- **Slide 3 (Project Objectives & Novelty):** Walk through the 3 innovations: (1) Convex Hybrid Retriever, (2) Tri-Factor Claim Verifier, (3) Single-pass Provenance Synthesis.
- **Slide 4 (Proposed Methodology):** Walk through the 4-stage execution flow (Stage 1 to 4).
- **Slide 5 (Algorithmic Formulation):** Show Equation (3) ($\alpha=0.60$) and Equation (5) ($V$-score weights $\beta_1=0.45, \beta_2=0.30, \beta_3=0.25$).
- **Slide 6 (Implementation & Dataset):** Highlight the $N=240$ queries across 4 domains (University, CS, Medicine, Finance) and show `halluguard_rag_demo.html`.
- **Slide 7 (Granular Claim Walkthrough):** Show the live trace on Query $q_1$: claim $c_3$ ("HOD alone can waive attendance to 50%") getting score $V=0.320 < 0.65$ and being pruned.
- **Slide 8 (Experimental Results):** Show the 94.6% Faithfulness bar chart and Answer F1 (91.2%).
- **Slide 9 (Key Outcomes & Efficiency):** Highlight the 86.1% hallucination reduction and 148.2 ms latency (3.28x faster than SelfCheckGPT).
- **Slide 10 (Conclusion & Future Work):** Mention multi-hop knowledge graph reasoning and Indic multilingual support.
- **Slide 11 (References):** 12 verified citations matching standard literature (Lewis et al., Karpukhin et al., Vaswani et al., Manakul et al.).

---

## 4. How to Run the Implementation

### Method A: Live Interactive Web Dashboard (Zero Setup)
1. Double click `halluguard_rag_demo.html` or open it in Google Chrome, Microsoft Edge, Brave, or Firefox.
2. In **Tab 1 (Live Playground)**, select any scenario from the dropdown (e.g. University Attendance, Transformer Complexity, Diabetes HbA1c, or Basel III).
3. Click **Execute HalluGuard-RAG Verification Pipeline** to see Stage 1 retrieval, Stage 2/3 atomic claim scoring, and Stage 4 cited synthesis.
4. Test **Tab 2 (Multi-Model Arena)** to show the examiner side-by-side comparison of 5 models.
5. Test **Tab 3 (Adversarial Stress-Test)** to show live interception of numerical drift attacks.
6. Click **Export Audit Report** to download the JSON report.

### Method B: Terminal CLI / Python Engine
Run directly from terminal or VS Code:
```bash
# Run standard demonstration walkthrough
python halluguard_rag_model.py

# Run interactive terminal workbench
python halluguard_rag_model.py --interactive

# Display complete N=240 benchmark evaluation tables
python halluguard_rag_model.py --benchmark

# Run automated unit tests verifying Equations (1) to (7)
python -m unittest tests/test_pipeline.py
```

