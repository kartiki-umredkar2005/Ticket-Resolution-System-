import os
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from sheets_logger import SheetsLogger

DOCS_PATH     = Path("./my_docs")
INDEX_PATH    = Path("./faiss_index")
REBUILD_INDEX = True

EMBED_MODEL   = "models/gemini-embedding-001"
CHAT_MODEL    = "gemini-1.5-pro"
TOP_K         = 4
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 120

CATEGORIES = {
    "login":      ["login", "sign in", "password reset", "account locked"],
    "billing":    ["payment", "refund", "invoice", "subscription"],
    "technical":  ["error", "bug", "crash", "slow performance"],
    "network":    ["connection", "vpn", "dns", "proxy"],
    "account":    ["profile", "deactivate", "delete account"],
    "feature":    ["feature request", "enhancement"],
    "privacy":    ["privacy", "gdpr", "delete data"],
    "general":    ["help", "how to", "question"],
}

# === Utilities ===
def ensure_keys():
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("Missing GOOGLE_API_KEY in .env")
    if not os.getenv("GOOGLE_SHEETS_SPREADSHEET_ID"):
        raise SystemExit("Missing GOOGLE_SHEETS_SPREADSHEET_ID in .env")
    if not os.getenv("GCP_SERVICE_ACCOUNT_JSON"):
        raise SystemExit("Missing GCP_SERVICE_ACCOUNT_JSON in .env")

def find_files(path: Path):
    if path.is_file():
        return [path]
    return [p for p in path.rglob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"}]

def load_documents(paths):
    docs = []
    for p in paths:
        try:
            if p.suffix.lower() in [".txt", ".md"]:
                docs.extend(TextLoader(str(p), encoding="utf-8").load())
            elif p.suffix.lower() == ".pdf":
                docs.extend(PyPDFLoader(str(p)).load())
        except Exception as e:
            print(f"[WARN] Could not load {p}: {e}")
    return docs

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(docs)

def build_or_load_faiss(chunks, rebuild=True):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    if rebuild:
        vs = FAISS.from_documents(chunks, embeddings)
        INDEX_PATH.mkdir(parents=True, exist_ok=True)
        vs.save_local(str(INDEX_PATH))
        print("✅ Rebuilt FAISS index")
        return vs
    return FAISS.load_local(str(INDEX_PATH), embeddings, allow_dangerous_deserialization=True)

def make_rag_chain(vs):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer ONLY from the context below. If not found, say 'I don't know'.\n\n{context}"),
        ("human", "{input}"),
    ])
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
    doc_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(vs.as_retriever(search_kwargs={"k": TOP_K}), doc_chain)

def classify_issue(user_input: str) -> str:
    text = (user_input or "").lower()
    for category, keywords in CATEGORIES.items():
        for kw in keywords:
            if kw in text:
                return category
    return "general"

def format_sources(ctx_docs):
    items = []
    for d in ctx_docs or []:
        src = d.metadata.get("source") or "unknown"
        page = d.metadata.get("page")
        name = Path(src).name + (f":p{page}" if page else "")
        items.append(name)
    return "; ".join(items)

# === Main Loop ===
def main():
    ensure_keys()

    chunks = []
    if REBUILD_INDEX:
        files = find_files(DOCS_PATH)
        if not files:
            raise SystemExit("No documents found in ./my_docs")
        docs = load_documents(files)
        chunks = split_documents(docs)

    vs = build_or_load_faiss(chunks, rebuild=REBUILD_INDEX)
    rag = make_rag_chain(vs)
    logger = SheetsLogger(
        os.getenv("GOOGLE_SHEETS_SPREADSHEET_ID"),
        os.getenv("GOOGLE_SHEETS_WORKSHEET", "Logs"),
        ["timestamp_utc", "ticket_id", "user_input", "predicted_category", "answer", "sources", "top_k"]
    )

    print("\n=== Smart Support RAG (type 'q' to quit) ===")
    while True:
        ticket_id = input("\nTicket ID (or Enter to skip, 'q' to quit): ").strip()
        if ticket_id.lower() == "q":
            break
        user_input = input("Describe the issue: ").strip()
        if user_input.lower() == "q":
            break

        predicted_category = classify_issue(user_input)
        result = rag.invoke({"input": user_input})
        answer = (result.get("answer") or "").strip()
        sources_str = format_sources(result.get("context", []))

        print("\n--- Answer ---")
        print(answer if answer else "(no answer)")
        print("\n--- Sources ---")
        print(sources_str if sources_str else "(none)")

        logger.append([
            datetime.now(timezone.utc).isoformat(),
            ticket_id,
            user_input,
            predicted_category,
            answer,
            sources_str,
            TOP_K,
        ])
        print("📝 Logged to Google Sheets.")

if __name__ == "__main__":
    main()
