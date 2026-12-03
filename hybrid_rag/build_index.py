"""Build-time script (runs during the Render build): indexes every PDF in ./seed_docs
into ./Chroma_db, so the deployed app starts with your documents already searchable.
Free-tier disks are wiped on restart, but whatever the build produced comes back."""
import os
import sys
from pathlib import Path

os.environ.setdefault("LITE", "1")
from rag_lite import LitePDFRAG  # noqa: E402

BASE = Path(__file__).resolve().parent
pdfs = sorted((BASE / "seed_docs").glob("*.pdf"))
if not pdfs:
    print("No PDFs in seed_docs/, skipping index build.")
    sys.exit(0)

persist = str(Path(os.getenv("DATA_DIR", str(BASE))) / "Chroma_db")
rag = LitePDFRAG(persist_dir=persist, groq_api_key=os.getenv("GROQ_API_KEY") or "unused-at-build")
done = {d.metadata.get("source") for d in rag.all_chunks}
for p in pdfs:
    if p.name in done:
        print("already indexed:", p.name)
        continue
    print("indexing", p.name, "...", flush=True)
    print("  chunks:", rag.ingest_pdf(p), flush=True)
print("Index ready:", sorted({d.metadata.get("source") for d in rag.all_chunks}))