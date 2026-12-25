# Customer Support Ticket Triage & RAG Assistant

An end-to-end AI support triage system that classifies incoming customer tickets, retrieves relevant SOP guidelines using dense vector search (FAISS), enforces a confidence-based escalation gate to prevent hallucinations, and logs metrics to SQLite.

## Features
- **Ticket Classification & Priority Scoring:** TF-IDF (`ngram_range=(1,2)`) + Logistic Regression model (`Billing`, `Refund`, `Account`, `Technical`) combined with keyword-based priority routing (`HIGH` / `MEDIUM` / `LOW`).
- **RAG Retrieval Engine:** Local `all-MiniLM-L6-v2` embeddings indexed with FAISS (`IndexFlatIP` cosine similarity).
- **Escalation Gate (Guardrail):** Tickets below a similarity threshold (`0.45`) are automatically flagged as `NEEDS_HUMAN_REVIEW` instead of generating an unsupported reply.
- **Analytics Dashboard:** Streamlit UI with SQLite persistence (`data/tickets.db`) tracking ticket volume by category and status.

## Tech Stack
- **Language:** Python
- **ML & NLP:** Scikit-learn, Sentence-Transformers, FAISS
- **Storage & UI:** SQLite, Pandas, Streamlit

## How to Run
```bash
pip install -r requirements.txt
python src/ingest_sops.py
streamlit run app.py