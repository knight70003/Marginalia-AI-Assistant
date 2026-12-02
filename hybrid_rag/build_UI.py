"""One-time script: pulls the Marginalia UI out of your old FastAPI file (the one with
INDEX_HTML) and patches it for the hybrid RAG backend.

Usage:  python build_ui.py app.py        # path to the OLD file, default: app.py
Output: static/index.html
"""
import re
import sys
from pathlib import Path

old = Path(sys.argv[1] if len(sys.argv) > 1 else "app2.py").read_text(encoding="utf-8")
m = re.search(r"INDEX_HTML = r'''(.*?)'''\s*@app\.get", old, re.S)
if not m:
    sys.exit("Could not find INDEX_HTML in the given file.")
html = m.group(1)

CSS = (
    "#flt{max-width:210px;border:1px solid var(--line);background:var(--glass2);color:var(--ink);"
    "border-radius:10px;padding:6px 10px;font:inherit;font-size:13px}"
    "#flt option{background:var(--bg);color:var(--ink)}"
    ".rr{display:flex;gap:6px;align-items:center;font-size:12.5px;color:var(--mute);white-space:nowrap;cursor:pointer}"
    ".rr input{accent-color:var(--a1)}"
    "@media(max-width:900px){#flt{max-width:36vw}.rr span{display:none}}\n</style>"
)

SYNC = (
    "let fltKey='';function syncFilter(){const names=docs.filter(d=>d.status==='ready').map(d=>d.name),k=names.join('|');"
    "if(k===fltKey)return;fltKey=k;const s=$('#flt'),v=s.value;s.innerHTML='<option value=\"\">All documents</option>';"
    "names.forEach(n=>{const o=document.createElement('option');o.value=n;o.textContent=n;s.appendChild(o)});"
    "s.value=names.includes(v)?v:''}\nfunction renderDocs(){syncFilter();"
)

PATCHES = [
    ("<title>Marginalia | ML Knowledge Assistant</title>", "<title>Marginalia | Hybrid PDF RAG</title>"),
    ("</style>", CSS),
    (
        '<h2 id="title">New conversation</h2>',
        '<h2 id="title">New conversation</h2>'
        '<label class="rr" title="Cross-encoder reranking"><input type="checkbox" id="rr" checked><span>Rerank</span></label>'
        '<select id="flt" aria-label="Filter by document"><option value="">All documents</option></select>',
    ),
    ("Answers come only from your documents.", "Hybrid BM25 + vector search, reranked, with cited sources."),
    ("pg=md.page!==undefined?'p.'+(md.page+1):''", "pg=md.page!=null?'p.'+md.page:''"),
    (
        "const STEPS=['Searching your documents','Reading the best passages','Writing the answer'];",
        "const STEPS=['Running BM25 + vector search','Reranking passages','Writing the answer'];",
    ),
    (
        "body:JSON.stringify({query})",
        "body:JSON.stringify({query,source:$('#flt').value||null,use_reranker:$('#rr').checked})",
    ),
    ("function renderDocs(){", SYNC),
]

for old_s, new_s in PATCHES:
    if html.count(old_s) != 1:
        sys.exit(f"Patch target not found exactly once: {old_s[:60]!r}")
    html = html.replace(old_s, new_s)

out = Path("static")
out.mkdir(exist_ok=True)
(out / "index.html").write_text(html, encoding="utf-8")
print("Wrote static/index.html")