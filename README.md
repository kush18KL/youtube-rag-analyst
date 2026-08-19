# YouTube Video Transcriber & Analyst

A RAG (Retrieval-Augmented Generation) application that lets you chat with any YouTube video's content or get a structured summary — no watching required.

Paste a URL → the app fetches the transcript, chunks and embeds it into a vector store, and lets you ask natural-language questions answered strictly from the video, with timestamp citations. A separate summary mode produces key points and chapter breakdowns.

## Why RAG (not just "paste transcript into a prompt")

Long videos (1hr+) produce transcripts that don't fit in an LLM's context window, and even when they do, stuffing the whole transcript into every prompt is slow and expensive. This app instead:

1. Splits the transcript into overlapping, timestamped chunks
2. Embeds each chunk locally (`sentence-transformers/all-MiniLM-L6-v2` — free, no API cost)
3. Indexes them in a FAISS vector store
4. On each question, retrieves only the top-k most relevant chunks and grounds the LLM's answer in them

This is the same retrieval pattern used in production RAG systems — it scales to long content and keeps answers grounded in the source rather than the model's memory.

## Architecture

```
YouTube URL
    │
    ▼
transcript_fetcher.py   → youtube-transcript-api, timestamped segments
    │
    ▼
chunking.py             → merges segments into ~900-char overlapping chunks
    │
    ▼
vector_store.py         → HuggingFace embeddings + FAISS index
    │
    ▼
rag_chain.py            → LangChain retrieval chain + Groq (LLaMA 3.3 70B)
    │
    ▼
app.py                  → Streamlit UI (chat + summary + raw transcript tabs)
```

## Setup

```bash
git clone <your-repo-url>
cd youtube-rag-analyst
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and add your free Groq API key from https://console.groq.com

streamlit run app.py
```

## Usage

1. Paste a YouTube URL (or bare video ID) into the sidebar and click **Process video**
2. **Ask Questions** tab — chat with the video; answers cite `[MM:SS]` timestamps from the transcript
3. **Summary** tab — generate a structured overview, key points, and chapter breakdown
4. **Raw Transcript** tab — browse the full timestamped transcript

## Tech Stack

- **LangChain** — orchestrates the retrieval + generation pipeline
- **Groq (LLaMA 3.3 70B)** — fast, free-tier LLM inference for answers and summaries
- **FAISS** — in-memory vector similarity search
- **sentence-transformers** — local embeddings (no API cost, no rate limits)
- **youtube-transcript-api** — transcript extraction, including auto-generated captions
- **Streamlit** — UI

## Design notes / trade-offs

- Embeddings run locally rather than via an API — this keeps the app free to run and avoids embedding-API rate limits, at the cost of a one-time model download (~90MB) on first run.
- The summary chain currently truncates very long transcripts to a safe context budget rather than map-reducing over chunks. For videos over ~2 hours, a map-reduce summarizer (summarize each chunk, then summarize the summaries) would be the next improvement.
- FAISS index is in-memory and rebuilt per video/session. For a multi-user deployment, indexes would need to be cached and keyed by video ID to avoid re-embedding the same video repeatedly.
- Retrieval uses plain top-k similarity search; a production version could add re-ranking or hybrid (keyword + semantic) search for better precision on very long or noisy transcripts.

## Possible extensions

- Support multi-video sessions ("compare what these 3 videos say about X")
- Swap in Azure OpenAI or OpenAI as an alternate LLM/embedding provider behind a config flag
- Persist FAISS indexes to disk keyed by video ID, so re-visiting a video skips re-embedding
- Add a map-reduce summarizer for very long transcripts
