# ⚖️ Moroccan Legal Assistant

A production-grade **multilingual RAG system** for Moroccan legal question answering, 
grounded in official Arabic legal texts with traceable citations and a systematic 
evaluation framework.

> Built to answer legal questions in Arabic, French, and English — citing the exact 
> article from Moroccan law that supports each answer.


https://github.com/user-attachments/assets/35d60d72-3965-4941-82fa-e990a45fdb7b


---

## Architecture

```
User Query (AR / FR / EN)
        │
        ▼
┌─────────────────────┐
│   Query Expansion   │  Arabic legal vocabulary expansion
│   + Code Detection  │  Auto-routes to relevant legal code
└────────┬────────────┘
         │
    ┌────┴────┐
    ▼         ▼
 Dense      Sparse
 Search     Search
 (e5-large) (BM25)
    │         │
    └────┬────┘
         ▼
┌─────────────────────┐
│   RRF Fusion        │  Reciprocal Rank Fusion
│   Top-15 → Top-3    │  Passthrough reranker
└────────┬────────────┘
         ▼
┌─────────────────────┐
│   Grounded          │  Llama 3.3 70B via Groq
│   Generation        │  Arabic prompt with citation enforcement
└────────┬────────────┘
         ▼
  Answer + Citations
```

---

## Tech Stack

| Component | Technology | Rationale |
|---|---|---|
| Embeddings | `intfloat/multilingual-e5-large` (1024-dim) | Best Arabic retrieval quality among open multilingual models |
| Vector store | Qdrant | Production-grade, hybrid search support, free cloud tier |
| Sparse retrieval | BM25 (rank-bm25) | Exact legal term matching complements dense search |
| Fusion | Reciprocal Rank Fusion | Scale-invariant merge of dense + sparse scores |
| LLM | Llama 3.3 70B via Groq | Strong Arabic, fast inference, generous free tier |
| Orchestration | Custom Python pipeline | Full control over Arabic-specific retrieval logic |
| UI | Streamlit | Fast iteration, RTL Arabic support |
| Evaluation | Custom RAGAs-inspired framework | Recall@k, citation accuracy, answer faithfulness |

---

## Knowledge Base

| Legal Code | Arabic Name | Articles Indexed |
|---|---|---|
| Constitution 2011 | الدستور | 181 |
| Family Code | مدونة الأسرة | 396 |
| Labor Code | مدونة الشغل | 540 |
| Penal Code | القانون الجنائي | 667 |
| Commercial Code | القانون التجاري | 789 |
| **Total** | | **2,573** |

---

## Evaluation Results

Evaluated on a hand-curated dataset of 50 questions across 5 legal codes 
in Arabic (70%), English (20%), and French (10%).

### Overall

| Metric | Score |
|---|---|
| Recall@3 | 42% |
| Recall@10 | 64% |
| Citation Accuracy | 42% |
| Answer Rate | 90% |
| Avg. Latency | 4.7s |

### By Legal Code

| Code | Recall@3 | Citation Accuracy | Answer Rate |
|---|---|---|---|
| Constitution | **100%** | **100%** | **100%** |
| Family Code | 47% | 47% | 93% |
| Commercial Code | 40% | 40% | 100% |
| Penal Code | 33% | 33% | 73% |
| Labor Code | 20% | 20% | 100% |

### Analysis

**Citation accuracy mirrors Recall@3 exactly** — confirming the generation 
layer is fully faithful. When the correct article is retrieved, it is always 
correctly cited. The problem is purely retrieval ranking.

**Root causes of low scores:**

- **Labor code (20%):** PDF extraction artifacts reduced coverage to 540 of 
  589 articles. The definite article was split from the keyword (`ال مادة` 
  instead of `المادة`) causing the chunker to miss articles silently.

- **Penal code (33%):** Dual keyword structure (`الفصل` for criminal 
  provisions, `المادة` for procedural ones) creates inconsistent article 
  boundaries across the same document.

- **Recall@3 vs Recall@10 gap (42% → 64%):** The correct article is often 
  retrieved but ranked outside the top 3. A cross-encoder reranker would 
  close this gap — the highest-leverage production improvement.

---

## Known Limitations

- **Terminology mismatch:** Natural language questions use informal legal 
  terms ("السرقة البسيطة") while Moroccan law uses formal terminology 
  ("من اختلس عمداً مالاً مملوكاً للغير"). Query expansion partially 
  mitigates this.
- **Missing articles:** ~10% of labor code and ~12% of penal code articles 
  were not extractable due to PDF encoding issues.
- **No legal interpretation:** The system retrieves and cites verbatim legal 
  text. It does not provide legal advice or interpretive analysis.
- **Disclaimer:** For research and educational purposes only.

---

## Production Improvement Path

In order of expected impact:

1. **Cross-encoder reranker** — replace passthrough reranker with 
   `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Expected to close the 
   Recall@3 vs Recall@10 gap from 22pp to ~5pp.
2. **OCR pipeline** — add `pytesseract` with Arabic language pack for 
   scanned pages. Would recover ~100 missing articles.
3. **Query understanding** — fine-tune a small classifier to detect legal 
   domain and question type before retrieval.
4. **Larger embedding model** — `multilingual-e5-large` already used; 
   experiment with Arabic-specific models (CAMeL-BERT) for legal domain.

---

## Project Structure

```
moroccan-legal-assistant/
├── app/                  # Streamlit UI
├── data/
│   ├── raw/              # Original PDFs (not tracked in git)
│   ├── processed/        # Article JSONL files (not tracked)
│   ├── metadata/         # Embeddings + BM25 index (not tracked)
│   └── eval/             # Ground truth QA dataset 
├── src/
│   ├── ingestion/        # PDF parsing, Arabic cleaning, article chunking
│   ├── embeddings/       # Embedder, Qdrant vector store, BM25
│   ├── retrieval/        # Hybrid retriever, RRF fusion, reranker
│   └── generation/       # LLM clients (Gemini, Groq), prompt templates
├── evaluation/
│   ├── ragas_eval.py     # Evaluation runner
│   └── results/          # Eval output + metrics summary
│
├── config.py             # Configuration for RAG pipeline           
├── .env.example           
├── requirements.txt
└── README.md
```

---

## Reproducing the Project

### Prerequisites

- Python 3.11+
- Docker (for Qdrant)
- Groq API key (free at groq.com)

### Setup

```bash
git clone https://github.com/itsmar1/Moroccan-Legal-Assistant-RAG.git
cd Moroccan-Legal-Assistant-RAG
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY to .env
```

### Data

The processed articles and embeddings are not tracked in git due to size 
and licensing. To reproduce:

1. Download legal PDFs from `adala.justice.gov.ma` and `sgg.gov.ma`
2. Run ingestion: `python -m src.ingestion.ingest_pipeline`
3. Generate embeddings: `python -m src.embeddings.index_pipeline`

### Run

```bash
# Start Qdrant
docker run -d -p 6333:6333 qdrant/qdrant

# Launch UI
streamlit run app/main.py
```

### Evaluate

```bash
python -m evaluation.ragas_eval
```

---

## Contributing

Contributions are welcome! Feel free to:

*   Open issues for bugs or suggestions
*   Submit pull requests with improvements

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.