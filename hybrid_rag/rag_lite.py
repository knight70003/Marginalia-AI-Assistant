"""Memory-light engine for small hosts (Render free tier, 512 MB RAM).

Same retrieval logic as HybridPDFRAG (BM25 + dense, RRF, optional cross-encoder rerank),
but embeddings and the reranker run on ONNX (fastembed) instead of torch, and the
reranker is only loaded the first time it is actually used.
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

# app2.py imports langchain_huggingface at module level. It is not installed in lite mode
# (it would pull in torch), and lite mode never uses it, so give app2 an empty stand-in.
if importlib.util.find_spec("langchain_huggingface") is None:
    _stub = types.ModuleType("langchain_huggingface")
    _stub.HuggingFaceEmbeddings = object
    sys.modules["langchain_huggingface"] = _stub

from app2 import HybridPDFRAG  # noqa: E402  (class HybridPDFRAG lives in app2.py)
from langchain_chroma import Chroma  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

DEFAULT_CACHE = str(Path(__file__).resolve().parent / "models")


def make_embeddings(model_name: str, cache_dir: str):
    from langchain_community.embeddings import FastEmbedEmbeddings

    return FastEmbedEmbeddings(model_name=model_name, cache_dir=cache_dir, threads=1, batch_size=32)


class LazyReranker:
    """Looks like `HuggingFaceCrossEncoder` to the rest of the code (`.model.score(pairs)`),
    but loads the ONNX cross-encoder only on first use."""

    top_n = 4

    def __init__(self, model_name: str, cache_dir: str):
        self.model_name, self.cache_dir, self._m = model_name, cache_dir, None

    @property
    def model(self):
        return self

    def score(self, pairs):
        if self._m is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._m = TextCrossEncoder(model_name=self.model_name, cache_dir=self.cache_dir, threads=1)
        by_query: dict[str, list] = {}
        for i, (q, d) in enumerate(pairs):
            by_query.setdefault(q, []).append((i, d))
        scores = [0.0] * len(pairs)
        for q, items in by_query.items():
            for (i, _), s in zip(items, self._m.rerank(q, [d for _, d in items], batch_size=16)):
                scores[i] = float(s)
        return scores


class LitePDFRAG(HybridPDFRAG):
    def __init__(
        self,
        persist_dir: str = "./Chroma_db",
        collection_name: str = "hybrid_pdf_kb",
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        rerank_model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        llm_model_name: str = "openai/gpt-oss-120b",
        groq_api_key: str | None = None,
    ):
        from langchain_groq import ChatGroq

        cache_dir = os.getenv("FASTEMBED_CACHE", DEFAULT_CACHE)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=600, chunk_overlap=90, separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.embeddings = make_embeddings(embed_model_name, cache_dir)
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.compressor = LazyReranker(rerank_model_name, cache_dir)

        api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing. Set it in the environment.")
        self.llm = ChatGroq(model=llm_model_name, temperature=0.0, api_key=api_key)

        self.all_chunks = []
        self.bm25_retriever = None
        self._sync_bm25()