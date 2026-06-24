"""
RAG Chatbot - Main Application
Uses LangChain + OpenAI + Pinecone for document-based Q&A
"""

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────────
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV     = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
INDEX_NAME       = os.getenv("PINECONE_INDEX_NAME", "rag-chatbot-index")
DOCS_DIR         = os.getenv("DOCS_DIR", "data/")

EMBEDDING_MODEL  = "text-embedding-3-small"   # 1536 dims
LLM_MODEL        = "gpt-3.5-turbo"
CHUNK_SIZE       = 500
CHUNK_OVERLAP    = 50


# ── 1. Load Documents ──────────────────────────────────────────────────────────
def load_documents(directory: str):
    """Load PDF and TXT files from the given directory."""
    loaders = [
        DirectoryLoader(directory, glob="**/*.pdf", loader_cls=PyPDFLoader),
        DirectoryLoader(directory, glob="**/*.txt", loader_cls=TextLoader),
    ]
    docs = []
    for loader in loaders:
        try:
            docs.extend(loader.load())
        except Exception as e:
            print(f"[WARN] Loader error: {e}")
    print(f"[INFO] Loaded {len(docs)} document(s).")
    return docs


# ── 2. Chunk Documents ─────────────────────────────────────────────────────────
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] Split into {len(chunks)} chunk(s).")
    return chunks


# ── 3. Build / Connect Vector Store ───────────────────────────────────────────
def get_vector_store(chunks=None):
    """
    Create the Pinecone index (if needed) and upsert embeddings.
    If chunks is None, connect to an existing index.
    """
    pc = Pinecone(api_key=PINECONE_API_KEY)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)

    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if INDEX_NAME not in existing_indexes:
        print(f"[INFO] Creating Pinecone index '{INDEX_NAME}' ...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=PINECONE_ENV),
        )

    if chunks:
        print("[INFO] Upserting embeddings to Pinecone ...")
        vector_store = PineconeVectorStore.from_documents(
            chunks, embeddings, index_name=INDEX_NAME
        )
    else:
        vector_store = PineconeVectorStore.from_existing_index(
            INDEX_NAME, embeddings
        )

    return vector_store


# ── 4. Build QA Chain ─────────────────────────────────────────────────────────
def build_qa_chain(vector_store):
    llm = ChatOpenAI(
        model_name=LLM_MODEL,
        temperature=0,
        openai_api_key=OPENAI_API_KEY,
    )

    prompt_template = """
You are a helpful assistant. Use ONLY the context provided below to answer
the question. If the answer is not in the context, say "I don't know based
on the provided documents."

Context:
{context}

Question: {question}

Answer:"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True,
    )
    return qa_chain


# ── 5. Interactive Chat Loop ───────────────────────────────────────────────────
def chat(qa_chain):
    print("\n========================================")
    print("  RAG Chatbot  |  type 'exit' to quit  ")
    print("========================================\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        if not query:
            continue
        result = qa_chain.invoke({"query": query})
        print(f"\nBot: {result['result']}")
        sources = {doc.metadata.get("source", "unknown") for doc in result["source_documents"]}
        print(f"[Sources: {', '.join(sources)}]\n")


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Chatbot")
    parser.add_argument(
        "--ingest", action="store_true",
        help="Load documents from DOCS_DIR and upsert to Pinecone"
    )
    args = parser.parse_args()

    if args.ingest:
        docs   = load_documents(DOCS_DIR)
        chunks = split_documents(docs)
        vs     = get_vector_store(chunks)
    else:
        vs = get_vector_store()

    qa = build_qa_chain(vs)
    chat(qa)
