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


def _select_pdf_filter(
    rag: HybridPDFRAG,
    preferred_source: str | None = None,
) -> dict[str, Any] | None:
    """Optionally restricts search to a single indexed PDF filename."""
    sources = sorted(
        {
            doc.metadata.get("source")
            for doc in rag.all_chunks
            if doc.metadata.get("source")
        }
    )
    if len(sources) <= 1:
        return None

    print("\nIndexed PDFs:")
    print("  0. All PDFs")
    for idx, name in enumerate(sources, start=1):
        marker = " (newly added)" if preferred_source and name == preferred_source else ""
        print(f"  {idx}. {name}{marker}")

    prompt_text = (
        f"Filter by PDF number (Enter for {preferred_source}, or 0 for all): "
        if preferred_source and preferred_source in sources
        else "Filter by PDF number (or Enter for all PDFs): "
    )
    choice = input(prompt_text).strip()

    if choice == "" and preferred_source and preferred_source in sources:
        return {"filter": {"source": preferred_source}}

    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(sources):
            return {"filter": {"source": sources[idx - 1]}}
    return None


def run_interactive_pdf_rag(
    persist_dir: str = "./Chroma_db",
    pdf_folder: str = "./uploads",
    recursive: bool = False,
) -> None:
    rag = HybridPDFRAG(persist_dir=persist_dir)
    folder_path = Path(pdf_folder)
    last_added_source: str | None = None

    if not rag.all_chunks:
        pdf_glob = "**/*.pdf" if recursive else "*.pdf"
        if folder_path.exists() and any(p.is_file() for p in folder_path.glob(pdf_glob)):
            print(f"Indexing PDFs from '{folder_path}'...")
            stats = rag.ingest_pdf_folder(folder_path, recursive=recursive)
            print("Indexed chunks per PDF:", stats)
        else:
            print(
                f"No chunks found in '{persist_dir}' and no PDFs found in '{folder_path}'. "
                "Add PDFs to the folder or run '/pdf <path>' after starting."
            )

    print("\nReady! Ask questions about your PDFs.")
    print("Commands: '/reindex' to re-scan folder, '/pdf <file_path>' to index one PDF, 'exit' to quit.\n")

    while True:
        try:
            question = input("Ask a question about your PDF: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue

        cmd = question.lower()
        if cmd in {"exit", "quit", "q"}:
            print("Exiting.")
            break

        if cmd == "/reindex":
            stats = rag.ingest_pdf_folder(folder_path, recursive=recursive)
            print("Re-indexed:", stats, "\n")
            continue

        if question.startswith("/pdf "):
            raw_path = question[5:].strip().strip('"').strip("'")
            try:
                added = rag.ingest_pdf(raw_path)
                last_added_source = Path(raw_path).name
                if added == 0:
                    print(
                        f"'{raw_path}' had 0 extractable text chunks. "
                        "If it is a scanned/image PDF, extract or OCR text first.\n"
                    )
                else:
                    print(f"Indexed {added} chunks from '{last_added_source}'.\n")
            except Exception as exc:
                print(f"Error indexing PDF: {exc}\n")
            continue

        if not rag.all_chunks:
            print("No PDFs indexed yet. Put PDFs in './uploads' or use '/pdf <path>'.\n")
            continue

        search_kwargs = _select_pdf_filter(rag, preferred_source=last_added_source)

        result = rag.ask(
            question=question,
            candidate_k=20,
            top_n=4,
            use_reranker=True,
            search_kwargs=search_kwargs,
        )

        print("\n=== Best Answer ===")
        print(result["answer"])

        print("\n=== Supporting Sources ===")
        for i, src in enumerate(result["sources"], start=1):
            page_info = f"p. {src['page']}" if src.get("page") is not None else "n/a"
            snippet = " ".join((src.get("content") or "").split())
            print(f"[{i}] {src.get('source')} ({page_info}) — {snippet[:220]}...")
        print()


if __name__ == "__main__":
    run_interactive_pdf_rag(
        persist_dir="./Chroma_db",
        pdf_folder="./uploads",
        recursive=False,
    )