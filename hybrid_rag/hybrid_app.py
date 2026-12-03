import logging
import os
import threading
from itertools import zip_longest
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from groq import Groq
from langchain_community.document_loaders import Docx2txtLoader, TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

load_dotenv()
# LITE=1 -> ONNX engine for small hosts (Render free tier). Default: full torch engine.
LITE = os.getenv("LITE", "0") == "1"
if LITE:
    from rag_lite import LitePDFRAG as Engine  # noqa: E402
    from app2 import format_docs_with_citations  # noqa: E402
else:
    from app2 import HybridPDFRAG as Engine, format_docs_with_citations  # noqa: E402

load_dotenv()
logger = logging.getLogger("uvicorn.error")

BASE_DIR = Path(__file__).resolve().parent
# On Render set DATA_DIR=/var/data (persistent disk). Locally it defaults to this folder.
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR)))
PERSIST_DIR = str(DATA_DIR / "Chroma_db")
UPLOAD_DIR = DATA_DIR / "uploads"
MAX_UPLOAD_MB = 25
LOADERS = {
    ".docx": lambda p: Docx2txtLoader(p),
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
}
SUPPORTED = {".pdf", *LOADERS}

# ---------- Hybrid RAG engine (BM25 + dense + RRF + cross-encoder rerank) ----------
rag = Engine(persist_dir=PERSIST_DIR)
lock = threading.RLock()  # guards index mutation + retrieval
groq_client = Groq()

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
if not rag.all_chunks and any(UPLOAD_DIR.glob("*.pdf")):
    logger.info("Indexing PDFs found in %s ...", UPLOAD_DIR)
    rag.ingest_pdf_folder(UPLOAD_DIR)


def list_documents() -> list[str]:
    return sorted({d.metadata["source"] for d in rag.all_chunks if d.metadata.get("source")})


def purge(name: str) -> int:
    got = rag.vectorstore.get(where={"source": name})
    ids = got.get("ids") or []
    if ids:
        rag.vectorstore.delete(ids=ids)
        rag._sync_bm25()
    return len(ids)


RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer strictly using the provided context. Cite sources inline like [1], [2]. "
               "If the answer is not in the context, say clearly that you don't know."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def ask_balanced(question, source, top_n, candidate_k, use_reranker):
    """Hybrid search inside EACH document, then rerank together, so one big PDF
    cannot crowd out the others. The best chunk of every document is kept."""
    sources = [source] if source else list_documents()
    per_doc = max(5, candidate_k // max(len(sources), 1))
    by_src = {}
    for s in sources:
        retriever = rag.build_retriever(
            candidate_k=per_doc, use_reranker=False, search_kwargs={"filter": {"source": s}}
        )
        by_src[s] = retriever.invoke(question)

    if use_reranker:
        pool = [d for docs in by_src.values() for d in docs]
        if not pool:
            raise ValueError("No matching passages found.")
        scores = rag.compressor.model.score([(question, d.page_content) for d in pool])
        ranked = [d for _, d in sorted(zip(scores, pool), key=lambda x: x[0], reverse=True)]
    else:  # no reranker: take turns between documents
        ranked = [d for group in zip_longest(*by_src.values()) for d in group if d is not None]
        if not ranked:
            raise ValueError("No matching passages found.")

    order = {id(d): i for i, d in enumerate(ranked)}
    chosen = []
    if len(sources) > 1:  # guarantee the best chunk from every document
        bests = [next((d for d in ranked if d.metadata.get("source") == s), None) for s in sources]
        chosen = sorted((d for d in bests if d is not None), key=lambda d: order[id(d)])[:top_n]
    taken = {id(d) for d in chosen}
    for d in ranked:
        if len(chosen) >= top_n:
            break
        if id(d) not in taken:
            chosen.append(d)
            taken.add(id(d))
    chosen.sort(key=lambda d: order[id(d)])

    answer = (RAG_PROMPT | rag.llm | StrOutputParser()).invoke(
        {"context": format_docs_with_citations(chosen), "question": question}
    )
    return {
        "answer": answer,
        "sources": [
            {"chunk_id": d.metadata.get("chunk_id"), "source": d.metadata.get("source"),
             "page": d.metadata.get("page"), "content": d.page_content}
            for d in chosen
        ],
    }


app = FastAPI(title="Marginalia | Hybrid PDF RAG")

# Optional password: set APP_PASSWORD in the environment to protect the whole app
# (browser shows a login box; username can be anything).
APP_PASSWORD = os.getenv("APP_PASSWORD")
if APP_PASSWORD:
    import base64
    import secrets

    from fastapi import Request
    from fastapi.responses import Response

    @app.middleware("http")
    async def basic_auth(request: Request, call_next):
        if request.url.path == "/api/health":  # Render health check
            return await call_next(request)
        ok = False
        header = request.headers.get("authorization", "")
        if header.lower().startswith("basic "):
            try:
                _, _, pwd = base64.b64decode(header[6:]).decode().partition(":")
                ok = secrets.compare_digest(pwd, APP_PASSWORD)
            except Exception:
                ok = False
        if not ok:
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Marginalia"'})
        return await call_next(request)


class QueryRequest(BaseModel):
    query: str
    source: str | None = None
    use_reranker: bool = True
    top_n: int = Field(6, ge=1, le=10)
    candidate_k: int = Field(20, ge=4, le=50)


@app.post("/api/query")
def process_query(payload: QueryRequest):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")

    start = time.time()
    try:
        with lock:
            if not rag.all_chunks:
                return {"found": False, "answer": "No documents are indexed yet.",
                        "sources": [], "latency": 0.0, "tokens": None}
            result = ask_balanced(
                query, payload.source, payload.top_n, payload.candidate_k, payload.use_reranker
            )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {str(e)[:300]}")

    sources = [
        {
            "content": s["content"],
            "metadata": {"source": s["source"] or "Document", "page": s["page"], "chunk_id": s["chunk_id"]},
        }
        for s in result["sources"]
    ]
    return {
        "found": bool(sources),
        "answer": result["answer"],
        "sources": sources,
        "latency": round(time.time() - start, 2),
        "tokens": None,
    }


# ---------- Document management ----------
@app.get("/api/documents")
def get_documents():
    return {"documents": list_documents()}


@app.get("/api/config")
def config():
    # In lite mode the reranker is loaded on demand (uses extra RAM), so it starts unticked.
    return {"lite": LITE, "rerank_default": not LITE}


@app.get("/api/health")
def health():
    return {"status": "ok", "documents": len(list_documents()), "chunks": len(rag.all_chunks)}


@app.post("/api/upload")
def upload_document(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "")
    ext = os.path.splitext(name)[1].lower()
    if ext not in SUPPORTED:
        raise HTTPException(status_code=400, detail="Only PDF, DOCX and TXT files are supported.")
    if name in list_documents():
        raise HTTPException(status_code=409, detail=f"'{name}' is already indexed. Remove it first to upload a new version.")

    t0 = time.time()
    path = UPLOAD_DIR / name
    limit = MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    try:
        with open(path, "wb") as out:
            while block := file.file.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")
                out.write(block)
        if size == 0:
            raise HTTPException(status_code=400, detail="The file is empty.")

        with lock:
            if ext == ".pdf":
                n = rag.ingest_pdf(path)
            else:
                pages = LOADERS[ext](str(path)).load()
                text = "\n\n".join(p.page_content for p in pages).strip()
                n = rag.ingest_texts(
                    [{"id": path.stem, "text": text, "metadata": {"source": name}}]
                ) if text else 0
        if n == 0:
            raise ValueError("no readable text found (scanned or image-only files need OCR first)")
    except HTTPException:
        path.unlink(missing_ok=True)
        raise
    except Exception as e:
        logger.exception("Upload failed")
        path.unlink(missing_ok=True)
        try:
            with lock:
                purge(name)
        except Exception:
            pass
        raise HTTPException(status_code=422, detail=f"Could not process '{name}': {str(e)[:300]}")

    return {"name": name, "chunks": n, "status": "ready", "seconds": round(time.time() - t0, 1)}


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    with lock:
        removed = purge(name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"'{name}' is not indexed.")
    (UPLOAD_DIR / name).unlink(missing_ok=True)
    return {"name": name, "removed_chunks": removed}


# ---------- Voice input (Groq Whisper) ----------
@app.post("/api/transcribe")
def transcribe(file: UploadFile = File(...)):
    audio = file.file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    try:
        r = groq_client.audio.transcriptions.create(
            file=(file.filename or "audio.webm", audio),
            model="whisper-large-v3-turbo",
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Transcription failed: {e}")
    return {"text": r.text}


# ---------- Web UI ----------
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    index = BASE_DIR / "static" / "index.html"
    if not index.exists():
        return HTMLResponse("static/index.html is missing next to hybrid_app.py", status_code=500)
    return index.read_text(encoding="utf-8")