# RAG Chatbot 🤖

A context-aware chatbot built with **Retrieval-Augmented Generation (RAG)**
using LangChain, OpenAI, and Pinecone.  It answers questions grounded strictly
in your private documents (PDFs / TXT files) — no hallucinated facts.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────┐
│                  LangChain RetrievalQA           │
│                                                  │
│  Query ──► OpenAI Embeddings (text-embedding-   │
│             3-small, 1536 dims)                  │
│                  │                               │
│                  ▼                               │
│         Pinecone Vector DB                       │
│         (cosine similarity, top-4 chunks)        │
│                  │                               │
│                  ▼                               │
│         Context (retrieved chunks)               │
│                  │                               │
│                  ▼                               │
│         OpenAI GPT-3.5-Turbo                     │
│         (temperature=0, custom prompt)           │
│                  │                               │
│                  ▼                               │
│              Final Answer                        │
└─────────────────────────────────────────────────┘
```

### Embedding Model
**`text-embedding-3-small`** (OpenAI) — 1 536-dimension vectors, chosen for
its high accuracy / cost balance. Documents are chunked at 500 tokens with
50-token overlap before embedding.

### Vector Database
**Pinecone** (serverless, AWS us-east-1) — cosine similarity metric.
Each chunk is stored with its source metadata for citation.

---

## Installation

### Prerequisites
- Python 3.9+
- OpenAI account with API key
- Pinecone account with API key

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/rag-chatbot.git
cd rag-chatbot

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Open .env and fill in your API keys
```

---

## Usage

### Step 1 — Add your documents
Place PDF or TXT files inside the `data/` folder:
```
data/
├── hr_policy.pdf
├── research_paper.pdf
└── handbook.txt
```

### Step 2 — Ingest documents into Pinecone
```bash
python main.py --ingest
```
This loads, chunks, embeds, and upserts all documents.

### Step 3 — Start the chatbot
```bash
python main.py
```

### Example session
```
You: What is the leave policy for new employees?
Bot: According to the HR policy document, new employees are entitled to ...
[Sources: data/hr_policy.pdf]
```

---

## Project Structure

```
rag-chatbot/
├── main.py            # Core RAG pipeline + chat loop
├── requirements.txt   # Python dependencies
├── .env.example       # Environment variable template
├── .gitignore         # Excludes .env and data/ from git
├── data/              # Your private documents (git-ignored)
└── README.md
```

---

## Security

- All API keys are stored in `.env` and **never** committed to version control.
- `.gitignore` explicitly excludes `.env` and the `data/` folder.

---

## Suggested Datasets

| Domain | Example Source |
|---|---|
| Medical research | PubMed open-access papers |
| HR policies | Company policy PDFs |
| Textbooks | Chapter PDFs from open textbooks |

---

## Dependencies

| Package | Purpose |
|---|---|
| `langchain` | RAG orchestration |
| `langchain-openai` | OpenAI LLM + Embeddings |
| `langchain-pinecone` | Pinecone vector store integration |
| `pinecone-client` | Pinecone SDK |
| `pypdf` | PDF loading |
| `python-dotenv` | `.env` file management |
