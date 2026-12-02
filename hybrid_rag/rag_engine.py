import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def code_aware_tokenize(text: str) -> list[str]:
    """Preserves codes/identifiers like 'ERR-9042' while lowercasing."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def format_docs_with_citations(docs: list[Document]) -> str:
    """Formats retrieved chunks with source filename and 1-indexed page number."""
    formatted: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", doc.metadata.get("parent_id", "unknown"))
        page = doc.metadata.get("page")
        location = f"{source}, p. {page}" if page is not None else str(source)
        formatted.append(f"[{idx}] ({location})\n{doc.page_content}")
    return "\n\n".join(formatted)


def _extract_source_filter(search_kwargs: dict[str, Any] | None) -> str | None:
    """Extracts a single PDF `source` filter if present in search_kwargs."""
    if not isinstance(search_kwargs, dict):
        return None
    flt = search_kwargs.get("filter")
    if isinstance(flt, dict) and isinstance(flt.get("source"), str):
        return flt["source"]
    return None


class HybridPDFRAG:
    def __init__(
        self,
        persist_dir: str = "./Chroma_db",
        collection_name: str = "hybrid_pdf_kb",
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        llm_model_name: str = "openai/gpt-oss-120b",
        groq_api_key: str | None = None,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=90,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name=embed_model_name,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )

        hf_cross_encoder = HuggingFaceCrossEncoder(model_name=rerank_model_name)
        self.compressor = CrossEncoderReranker(model=hf_cross_encoder, top_n=4)

        api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing. Set it in .env or pass groq_api_key.")
        self.llm = ChatGroq(
            model=llm_model_name,
            temperature=0.0,
            api_key=api_key,
        )

        self.all_chunks: list[Document] = []
        self.bm25_retriever: BM25Retriever | None = None
        self._sync_bm25()

    def _sync_bm25(self, candidate_k: int = 20) -> None:
        """Rebuilds BM25Retriever from all chunks stored in Chroma."""
        stored = self.vectorstore.get(include=["documents", "metadatas"])
        ids = stored.get("ids") or []
        texts = stored.get("documents") or []
        metas = stored.get("metadatas") or []

        docs: list[Document] = []
        for doc_id, text, meta in zip(ids, texts, metas):
            clean_meta = dict(meta or {})
            clean_meta.setdefault("chunk_id", doc_id)
            docs.append(Document(page_content=text, metadata=clean_meta))

        self.all_chunks = docs
        if docs:
            self.bm25_retriever = BM25Retriever.from_documents(
                docs,
                preprocess_func=code_aware_tokenize,
            )
            self.bm25_retriever.k = min(candidate_k, len(docs))
        else:
            self.bm25_retriever = None

    def _upsert_chunks(
        self,
        chunk_docs: list[Document],
        chunk_ids: list[str],
        candidate_k: int = 20,
    ) -> int:
        if not chunk_docs:
            return 0

        try:
            self.vectorstore.delete(ids=chunk_ids)
        except Exception:
            pass

        self.vectorstore.add_documents(documents=chunk_docs, ids=chunk_ids)
        self._sync_bm25(candidate_k=candidate_k)
        return len(chunk_docs)

    def ingest_texts(
        self,
        raw_docs: list[dict[str, Any]],
        candidate_k: int = 20,
    ) -> int:
        """Ingests raw text dicts: [{'id': '...', 'text': '...', 'metadata': {...}}]."""
        chunk_docs: list[Document] = []
        chunk_ids: list[str] = []

        for item in raw_docs:
            parent_id = str(item["id"])
            base_meta = dict(item.get("metadata") or {})
            base_doc = Document(
                page_content=item["text"],
                metadata={**base_meta, "parent_id": parent_id},
            )
            split_docs = self.splitter.split_documents([base_doc])

            for idx, doc in enumerate(split_docs):
                cid = f"{parent_id}__chunk_{idx}"
                doc.metadata["chunk_id"] = cid
                doc.metadata["chunk_index"] = idx
                chunk_docs.append(doc)
                chunk_ids.append(cid)

        return self._upsert_chunks(chunk_docs, chunk_ids, candidate_k=candidate_k)

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        candidate_k: int = 20,
        extra_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Loads a single PDF, chunks non-empty pages with 1-indexed page numbers, and indexes."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        if not path.is_file():
            raise IsADirectoryError(f"Expected a PDF file path, got: {path}")

        pages = PyPDFLoader(str(path)).load()
        chunk_docs: list[Document] = []
        chunk_ids: list[str] = []
        parent_id = path.stem

        for page_doc in pages:
            text = (page_doc.page_content or "").strip()
            if not text:
                continue

            page_num = int(page_doc.metadata.get("page", 0)) + 1
            meta = {
                **(extra_metadata or {}),
                "source": path.name,
                "file_path": str(path.resolve()),
                "page": page_num,
                "parent_id": parent_id,
            }
            split_docs = self.splitter.split_documents(
                [Document(page_content=text, metadata=meta)]
            )

            for idx, doc in enumerate(split_docs):
                cid = f"{parent_id}__p{page_num}__c{idx}"
                doc.metadata["chunk_id"] = cid
                doc.metadata["chunk_index"] = idx
                chunk_docs.append(doc)
                chunk_ids.append(cid)

        return self._upsert_chunks(chunk_docs, chunk_ids, candidate_k=candidate_k)

    def ingest_pdf_folder(
        self,
        folder_path: str | Path,
        recursive: bool = False,
        candidate_k: int = 20,
    ) -> dict[str, int]:
        """Ingests all PDFs in a folder and returns {filename: indexed_chunks}."""
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")
        if not folder.is_dir():
            raise NotADirectoryError(f"Expected a folder path, got: {folder}")

        pattern = "**/*.pdf" if recursive else "*.pdf"
        pdf_files = sorted(p for p in folder.glob(pattern) if p.is_file())
        return {
            pdf_file.name: self.ingest_pdf(pdf_file, candidate_k=candidate_k)
            for pdf_file in pdf_files
        }

    def build_retriever(
        self,
        candidate_k: int = 20,
        top_n: int = 4,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        rrf_k: int = 60,
        use_reranker: bool = True,
        search_kwargs: dict[str, Any] | None = None,
    ):
        """Builds RRF EnsembleRetriever optionally wrapped in a CrossEncoderReranker."""
        if not self.all_chunks:
            self._sync_bm25(candidate_k=candidate_k)
        if not self.all_chunks:
            raise ValueError("No documents indexed yet. Call ingest_pdf() or ingest_pdf_folder() first.")

        source_filter = _extract_source_filter(search_kwargs)
        if source_filter:
            target_chunks = [
                doc for doc in self.all_chunks if doc.metadata.get("source") == source_filter
            ]
            if not target_chunks:
                raise ValueError(f"No chunks found for source '{source_filter}'.")
            bm25_retriever = BM25Retriever.from_documents(
                target_chunks,
                preprocess_func=code_aware_tokenize,
            )
            k = min(candidate_k, len(target_chunks))
        else:
            if not self.bm25_retriever:
                self._sync_bm25(candidate_k=candidate_k)
            bm25_retriever = self.bm25_retriever
            k = min(candidate_k, len(self.all_chunks))

        bm25_retriever.k = k

        extra_kwargs = dict(search_kwargs or {})
        extra_kwargs.pop("k", None)
        dense_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k, **extra_kwargs},
        )

        hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, dense_retriever],
            weights=[bm25_weight, dense_weight],
            c=rrf_k,
        )

        if not use_reranker:
            return hybrid_retriever

        self.compressor.top_n = top_n
        return ContextualCompressionRetriever(
            base_compressor=self.compressor,
            base_retriever=hybrid_retriever,
        )

    def build_rag_chain(
        self,
        candidate_k: int = 20,
        top_n: int = 4,
        use_reranker: bool = True,
        search_kwargs: dict[str, Any] | None = None,
    ):
        """Creates an LCEL chain returning {'question', 'context', 'answer'}."""
        retriever = self.build_retriever(
            candidate_k=candidate_k,
            top_n=top_n,
            use_reranker=use_reranker,
            search_kwargs=search_kwargs,
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Answer strictly using the provided context. "
                    "Cite sources inline like [1], [2]. If the answer is not in the context, "
                    "say clearly that you don't know.",
                ),
                (
                    "human",
                    "Context:\n{context}\n\nQuestion: {question}",
                ),
            ]
        )

        answer_chain = (
            {
                "context": lambda x: format_docs_with_citations(x["context"]),
                "question": lambda x: x["question"],
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

        return RunnableParallel(
            question=RunnablePassthrough(),
            context=retriever,
        ).assign(answer=answer_chain)

    def ask(
        self,
        question: str,
        candidate_k: int = 20,
        top_n: int = 4,
        use_reranker: bool = True,
        search_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        chain = self.build_rag_chain(
            candidate_k=candidate_k,
            top_n=top_n,
            use_reranker=use_reranker,
            search_kwargs=search_kwargs,
        )
        result = chain.invoke(question)
        return {
            "question": question,
            "answer": result["answer"],
            "sources": [
                {
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "source": doc.metadata.get("source"),
                    "page": doc.metadata.get("page"),
                    "content": doc.page_content,
                }
                for doc in result["context"]
            ],
        }
