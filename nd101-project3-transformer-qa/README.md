# Build a Transformer-Based Q&A System (Udacity Deep Learning — `nd101` Project 3)

End-to-end semantic retrieval and Retrieval-Augmented Generation (RAG) system comparing three generations of information retrieval — **BM25 (lexical)**, **Word2Vec (static dense embeddings with grid-search hyperparameter optimization)**, and **Sentence-Transformer models (contextual dense embeddings)** — evaluated on the **BEIR Natural Questions (`BeIR/nq`)** benchmark and demonstrated in an interactive **Streamlit RAG Q&A app**.

## Live Benchmark Results (BEIR Natural Questions, 2,000 Queries / 2,440 Documents)

| Retriever | Recall@1 | Recall@5 | Recall@10 | Precision@5 | MRR |
|---|---:|---:|---:|---:|---:|
| **BM25** (Keywords, `k1=1.2, b=0.75`) | 0.5328 | 0.7266 | 0.7740 | 0.1751 | 0.6738 |
| **Word2Vec** (Initial CBOW, `dim=200, win=10, ep=10`) | 0.0084 | 0.0282 | 0.0455 | 0.0065 | 0.0224 |
| **Word2Vec** (Optimized Skip-gram, `dim=100, win=20, min_count=2, sg=1, ep=100`) | 0.5523 | 0.7682 | 0.8116 | 0.1882 | 0.6988 |
| **Transformer — `all-MiniLM-L6-v2`** (~23M, 384-D) | 0.7760 | 0.9298 | 0.9497 | 0.2263 | 0.9044 |
| **Transformer — `BAAI/bge-small-en-v1.5`** (~33M, 384-D) | 0.7739 | 0.9320 | 0.9501 | 0.2264 | 0.8996 |
| **Transformer — `all-mpnet-base-v2`** (~109M, 768-D, Best) | **0.8039** | **0.9587** | **0.9705** | **0.2333** | **0.9297** |

- **`all-mpnet-base-v2`** achieves **+38.0% MRR** over BM25 (`0.9297` vs `0.6738`) and **95.9% Recall@5**.
- **`all-MiniLM-L6-v2`** delivers **+34.2% MRR** over BM25 at ~4.7× smaller parameter count, making it ideal for low-latency CPU deployments.
- **Word2Vec hyperparameter optimization** (switching to Skip-gram `sg=1`, `window=20`, `epochs=100`) improved MRR from `0.0224` to `0.6988` (+3026%), surpassing BM25 on this sampled corpus while still trailing contextual transformers by >20 MRR points.

## System-Level Role of the Retriever in RAG

In a **Retrieval-Augmented Generation (RAG)** employee Q&A assistant:
1. **Retriever → Generator Pipeline:** Internal documents are encoded offline into dense embeddings; at query time, the semantic retriever encodes the user's question and fetches the top-*k* passages via cosine similarity. Those passages are injected into the LLM prompt so the generator produces a grounded, cited answer without retraining.
2. **Real-World Production Systems:** Used by **ChatGPT (Search & File Q&A)**, **Microsoft 365 Copilot** (SharePoint/Teams/Outlook semantic grounding), and **Perplexity AI** (live web retrieval + re-ranking + cited synthesis).
3. **Evolution (BM25 → Word2Vec → Transformers):** BM25 excels at exact identifiers/acronyms but fails on paraphrases; Word2Vec captures coarse co-occurrence but averages context-free vectors and breaks on polysemy; pretrained sentence-transformers encode full sentence intent, syntax, and question–answer semantics. In production, combining dense transformer retrieval with BM25 (hybrid search) yields the highest reliability.

## Project Structure

```
.
├── README.md
├── requirements.txt
├── report.html                                # HTML export of executed comparison notebook
├── src/
│   ├── bm25_retriever.py                      # Lexical BM25Okapi retriever
│   ├── word2vec_retriever.py                  # Static Word2Vec retriever + grid-search optimizer
│   ├── transformer_retriever.py               # Hugging Face sentence-transformers semantic retriever
│   ├── evaluator.py                           # IRMetrics: Recall@k, Precision@k, MRR
│   ├── data_loader.py                         # BEIR Natural Questions loader & smart sampler
│   └── utils.py                               # Comparison tables, charts, example analysis
├── notebooks/
│   └── unified_retrieval_comparison.ipynb     # Full executed analysis (28 cells, 0 errors, PCA/t-SNE + RAG analysis)
├── tests/
│   ├── test_bm25_retriever.py
│   ├── test_word2vec_retriever.py
│   ├── test_transformer_retriever.py
│   ├── test_evaluator.py
│   └── test_results/                          # Fresh pytest JSON logs
└── streamlit/
    ├── app.py                                 # Interactive TechFlow AI RAG comparison demo
    ├── rag_system.py                          # OpenAI RAG generator with graceful offline extractive fallback
    ├── demo_data.py                           # TechFlow AI demo corpus & queries
    └── .env.example                           # Environment variable template (never commit .env)
```

## Running Tests & Demo

```bash
# Install dependencies
pip install -r requirements.txt

# Run all 4 unit-test suites (20/20 passing)
pytest -v tests/

# Launch interactive Streamlit RAG comparison demo
# (Works out-of-the-box with offline extractive fallback; set OPENAI_API_KEY in .env for OpenAI generation)
streamlit run streamlit/app.py
```
