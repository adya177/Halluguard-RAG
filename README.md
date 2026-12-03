# HalluGuard-RAG: Advanced Implementation & Evaluation Suite
### CAT-3 Mini Project Defense · Department of Computer Science & Engineering, Dayananda Sagar University

**Authors:**
- **Adya** (USN: `[USN omitted]` · `[contact details omitted]`)
- **Kapika Achumi** (USN: `[USN omitted]` · `[contact details omitted]`)
- **Kaushik Chatterjee** (USN: `[USN omitted]` · `[contact details omitted]`)
- **Kanika Payal** (USN: `[USN omitted]` · `[contact details omitted]`)
- **Faculty Guide:** **Prof. Akmal Ahmad** (`[contact details omitted]`)

---

## Live Demo

The interactive demo is published with GitHub Pages at [adya177.github.io/Halluguard-RAG](https://adya177.github.io/Halluguard-RAG/). The Python implementation and evaluation suite are available in this repository and run locally with Python.

## Quick Start Guide

### 1. Launch the Interactive Web App (Recommended for Demo)
Open `halluguard_rag_demo.html` in any browser (Chrome, Edge, Firefox, Brave):
- **Tab 1: Live Playground** — Interactive query execution, real-time $\alpha$ and $\tau$ sliders, claim verification matrix, and cited synthesis.
- **Tab 2: Multi-Model Arena** — 5-way head-to-head comparison with Vanilla LLM, BM25-RAG, Dense-RAG, and SelfCheckGPT.
- **Tab 3: Adversarial Stress-Test** — Live injection of Numerical Drift, Authority Entity Swaps, and Fabricated Clauses.
- **Tab 4: Empirical Benchmarks** — Interactive Chart.js charts for Arch Comparison, $\alpha$ sensitivity, $\tau$ sensitivity, and Pareto frontier.
- **Tab 5: Knowledge Base & Ingestion** — Index and test custom user documents in real-time.
- **Tab 6: Teacher Viva Guide** — 10 critical examiner questions and model answers.

### 2. Run the Python Model & Benchmark Suite
```bash
# Run benchmark tables & university query walkthrough
python halluguard_rag_model.py

# Run interactive terminal prompt
python halluguard_rag_model.py --interactive

# Run unit tests verifying Equations (1) to (7)
python -m unittest tests/test_pipeline.py
```

---

## Technologies, Languages & Tools

- **Programming languages:** Python for the RAG model and evaluation suite; JavaScript, HTML5, and CSS for the browser dashboard; Batch (`.bat`) for the Windows demo launcher.
- **Dashboard libraries:** Tailwind CSS for styling and Chart.js for interactive benchmark charts, loaded from public CDNs; Google Fonts provides Inter and JetBrains Mono.
- **Python stack:** Python standard library for the core implementation, with optional NumPy acceleration and Matplotlib plotting support.
- **Development and deployment tools:** Git and GitHub for version control and source hosting; GitHub Pages for the static dashboard.
- **Testing:** Python's built-in `unittest` framework for the pipeline tests.

GitHub Pages serves the static HTML dashboard. It does not run the Python model; run that locally with Python.

---
## File Structure
```
halluguard_rag/
├── halluguard_rag_demo.html       # Advanced 6-tab interactive web application
├── halluguard_rag_model.py        # Complete standalone Python model & CLI runner
├── benchmark_metrics.json         # Comprehensive experimental results (N = 240 queries)
├── PROJECT_GUIDE.md               # Detailed academic defense and slide-mapping guide
├── README.md                      # Project overview and quick start
├── tests/
│   └── test_pipeline.py           # Unit tests verifying Equations (1) to (7)
└── halluguard_rag/                # Modular Python package
    ├── __init__.py                # Pipeline exports
    ├── core/
    │   ├── retriever.py           # BM25 + Dense SVD + Convex Fusion (Eq. 1-3)
    │   ├── decomposition.py       # Atomic claim segmenter (Stage 2)
    │   ├── verifier.py            # Tri-Factor claim verifier & penalty (Eq. 4-6)
    │   └── synthesizer.py         # Self-correcting cited synthesizer & fallback
    ├── data/
    │   └── corpus.py              # Multi-domain knowledge base (10 reference chunks)
    └── benchmarks/
        └── evaluator.py           # N = 240 multi-domain benchmark harness
```

---

## Key Performance Results
- **Faithfulness:** **94.6%** (+33.4% over Vanilla LLM, +13.1% over Dense-RAG)
- **Hallucination Rate:** **5.4%** (86.1% relative reduction over Vanilla LLM)
- **Answer F1:** **91.2%**
- **Inference Latency:** **148.2 ms** (3.28× faster than multi-sample SelfCheckGPT at 486.5 ms)
- **Retrieval Recall@3:** **93.8%** at $\alpha = 0.60$
- **Citation Precision:** **95.8%**

