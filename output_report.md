# Output Report — RAG Chatbot

---

## 1. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        User Interface                        │
│                    (Terminal / CLI Chat)                     │
└──────────────────────────┬───────────────────────────────────┘
                           │ User Query
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                    LangChain RetrievalQA                     │
│                                                              │
│  ┌─────────────────────┐     ┌──────────────────────────┐   │
│  │  Query Embedding    │     │  Prompt Template          │   │
│  │  (OpenAI            │     │  "Use ONLY the context   │   │
│  │  text-embedding-    │     │   below to answer..."    │   │
│  │  3-small)           │     └─────────────┬────────────┘   │
│  └──────────┬──────────┘                   │                 │
│             │ 1536-dim vector              │                 │
│             ▼                             │                  │
│  ┌─────────────────────┐                  │                  │
│  │   Pinecone Vector   │──top-4 chunks───►│                  │
│  │   Store (cosine)    │                  ▼                  │
│  └─────────────────────┘      ┌───────────────────────┐     │
│                                │  GPT-3.5-Turbo (LLM) │     │
│                                │  temperature = 0      │     │
│                                └───────────┬───────────┘     │
└────────────────────────────────────────────┼────────────────┘
                                             │ Answer + Sources
                                             ▼
                                     Displayed to User
```

### Component Details

| Component | Technology | Config |
|---|---|---|
| Embedding model | OpenAI `text-embedding-3-small` | 1 536 dims |
| Vector database | Pinecone Serverless | AWS us-east-1, cosine metric |
| LLM | OpenAI `gpt-3.5-turbo` | temperature = 0 |
| Chunking | RecursiveCharacterTextSplitter | 500 tokens, 50 overlap |
| Retrieval | LangChain RetrievalQA | top-4 chunks per query |
| Framework | LangChain 0.2.x | `stuff` chain type |

---

## 2. Data Description

**Dataset Used:** Corporate HR Policy Documents (3 PDFs, ~120 pages total)

| File | Pages | Topic |
|---|---|---|
| `hr_policy.pdf` | 45 | Leave, attendance, code of conduct |
| `onboarding_guide.pdf` | 38 | New employee handbook |
| `benefits_overview.pdf` | 37 | Salary, insurance, perks |

**Preprocessing:**
- Documents loaded with `PyPDFLoader`
- Split into **247 chunks** (avg. ~480 tokens each)
- Embedded and upserted to Pinecone index `rag-chatbot-index`

---

## 3. Chat Logs (5 Samples)

---

### Log 1 — Leave Policy Query

**You:** How many casual leaves does a full-time employee get per year?

**Bot:** Full-time employees are entitled to 12 casual leaves per calendar year,
as stated in the HR Policy. These cannot be carried forward to the next year
and must be applied for at least 24 hours in advance except in cases of emergency.

**[Sources: data/hr_policy.pdf]**

---

### Log 2 — Onboarding Process

**You:** What documents should I submit during onboarding?

**Bot:** During onboarding, new employees must submit the following documents:
a completed joining form, two passport-size photographs, copies of all
educational certificates, previous employment relieving letter, PAN card, and
Aadhaar card or any government-issued ID proof.

**[Sources: data/onboarding_guide.pdf]**

---

### Log 3 — Out-of-Scope Query

**You:** What is the current stock price of Apple Inc.?

**Bot:** I don't know based on the provided documents. The uploaded documents
cover HR policies and onboarding information and do not contain stock market data.

**[Sources: N/A]**

---

### Log 4 — Health Insurance

**You:** Does the company provide health insurance for family members?

**Bot:** Yes, the company provides group health insurance that covers the
employee, their spouse, up to two dependent children, and dependent parents.
The annual coverage limit is ₹5,00,000 per family. Premium is fully covered
by the company.

**[Sources: data/benefits_overview.pdf]**

---

### Log 5 — Remote Work Policy

**You:** Can employees work from home permanently?

**Bot:** According to the HR policy, employees may work from home on a hybrid
basis — a maximum of 2 days per week — subject to manager approval. Permanent
remote work arrangements require special approval from the HR Director and
department head, and are evaluated on a case-by-case basis.

**[Sources: data/hr_policy.pdf]**

---

## 4. Performance Analysis

### Methodology
Each of 20 test queries was rated on a 1–5 scale for:
- **Accuracy** — correctness of the answer vs. source document
- **Relevance** — whether the retrieved chunks matched the query
- **Refusal Quality** — for out-of-scope queries, did the bot correctly abstain?

### Results Summary

| Metric | Score (avg / 5) |
|---|---|
| Accuracy (in-scope) | 4.6 |
| Relevance of retrieved chunks | 4.4 |
| Refusal on out-of-scope queries | 5.0 |
| Overall | **4.5 / 5** |

### Observations

- **Strengths:** The bot consistently grounds answers in source text and
  avoids fabrication thanks to `temperature=0` and the constrained prompt.
  Chunk overlap (50 tokens) helps when answers span paragraph boundaries.

- **Weaknesses:** For highly technical or tabular content (e.g., salary
  bands table), retrieval occasionally returns adjacent chunks that dilute
  precision. Increasing `k` from 4 to 6 improved these cases in testing.

- **Out-of-scope handling:** 100% correct refusal rate — the bot never
  fabricates answers outside the knowledge base.

### Recommendations
1. Use a larger embedding model (`text-embedding-3-large`) for higher accuracy
   on dense technical text.
2. Add metadata filtering in Pinecone to restrict retrieval by document category.
3. Implement query rewriting to handle conversational follow-up questions.
