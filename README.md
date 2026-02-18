# 🧠 RAG Production App

A production-grade **Retrieval-Augmented Generation** system that lets you upload documents (PDF, TXT, DOCX), index them into a vector database, and ask natural-language questions — with answers grounded in your own data.

Built with **FastAPI**, **Inngest**, **Qdrant**, and **Streamlit**.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📤 **Multi-format upload** | Ingest PDF, TXT, and DOCX files |
| 🔍 **Semantic search** | Qdrant vector similarity with score filtering |
| 🤖 **LLM answers** | GPT-4o-mini via OpenRouter, configurable model |
| 💬 **Chat interface** | Conversational Q&A with full history |
| 🌗 **Dark / Light theme** | Toggle between elegant dark and light modes |
| 📁 **Document manager** | View, list, and delete ingested documents |
| 📥 **Export chat** | Download your conversation as a text file |
| ❤️ **Health monitoring** | Real-time API + Qdrant status in the sidebar |
| ⚡ **Batch processing** | Embeddings and upserts are batched for efficiency |
| 🔄 **Retry logic** | Exponential backoff on embedding API calls |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Frontend
        A[Streamlit App]
    end

    subgraph Backend
        B[FastAPI Server]
        C[Inngest Orchestrator]
    end

    subgraph Processing
        D[Data Loader<br/>PDF / TXT / DOCX]
        E[OpenRouter API<br/>Embeddings + LLM]
    end

    subgraph Storage
        F[(Qdrant<br/>Vector DB)]
    end

    A -- upload / query --> B
    B -- trigger events --> C
    C -- load & chunk --> D
    C -- embed / infer --> E
    C -- upsert / search --> F
    F -- contexts --> C
    C -- answer --> B
    B -- response --> A
```

---

## 📂 Project Structure

```
RAG-Production-App/
├── main.py              # FastAPI app + Inngest functions + REST endpoints
├── streamlit_app.py     # Streamlit UI (upload, chat, doc manager)
├── data_loader.py       # Document loading, chunking & embedding
├── vector_db.py         # Qdrant wrapper (singleton, batch, CRUD)
├── custom_types.py      # Pydantic models for the pipeline
├── requirements.txt     # Python dependencies
├── pyproject.toml       # Project metadata (uv/pip)
├── .env                 # API keys (not committed)
├── uploads/             # Uploaded documents (not committed)
└── qdrant_storage/      # Qdrant local data (not committed)
```

---

## 🔄 Workflow

### 1. Document Ingestion

```
Upload file → Save to /uploads → Trigger Inngest event
    → Load & chunk (SentenceSplitter, 1000 tokens, 200 overlap)
    → Batch embed (text-embedding-3-large, batches of 100)
    → Upsert into Qdrant (cosine similarity, batches of 100)
```

### 2. Question Answering

```
User types question → Trigger Inngest event
    → Embed question → Similarity search in Qdrant (top-k, score ≥ 0.3)
    → Build context prompt → LLM generates answer (GPT-4o-mini)
    → Return answer + sources to UI
```

### 3. Document Management

```
/stats endpoint → List all sources, vector count, dimensions
/delete_source  → Remove all vectors for a specific document
/health         → Check API + Qdrant connectivity
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.12+**
- **Docker** (for Qdrant) or a remote Qdrant instance
- **Node.js** (for Inngest Dev Server)
- An **OpenRouter** API key

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd RAG-Production-App

# Using pip
pip install -r requirements.txt

# Or using uv
uv sync
```

### 2. Configure Environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-or-v1-your-openrouter-api-key

# Optional overrides
LLM_MODEL=openai/gpt-4o-mini
LLM_MAX_TOKENS=800
LLM_TEMPERATURE=0.2
INNGEST_API_BASE=http://127.0.0.1:8288/v1
FASTAPI_BASE=http://127.0.0.1:8000
```

### 3. Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 4. Start Inngest Dev Server

```bash
npx inngest-cli@latest dev
```

### 5. Start FastAPI Backend

```bash
uvicorn main:app --reload
```

### 6. Start Streamlit Frontend

```bash
streamlit run streamlit_app.py
```

Open **http://localhost:8501** and start uploading documents!

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Backend API | FastAPI |
| Workflow orchestration | Inngest |
| Vector database | Qdrant |
| Frontend | Streamlit |
| LLM provider | OpenRouter (GPT-4o-mini) |
| Embeddings | text-embedding-3-large (3072 dim) |
| Document parsing | LlamaIndex, python-docx |
| Retry / resilience | Tenacity |

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | API + Qdrant connectivity check |
| `GET` | `/stats` | Collection metadata (vectors, sources, dimensions) |
| `POST` | `/delete_source?source_id=...` | Delete all vectors for a document |
| `POST` | `/api/inngest` | Inngest webhook (managed by Inngest SDK) |

---

## 📜 License

MIT

