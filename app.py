
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
import time

load_dotenv()

# --------------------------------------------------
# 1. Load PDF
# --------------------------------------------------

loader = PyPDFLoader("ML(doc).pdf")
docs = loader.load()

# --------------------------------------------------
# 2. Split Documents into Chunks
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(docs)

print(f"Total document chunks: {len(chunks)}")

# --------------------------------------------------
# 3. Load Embedding Model
# --------------------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------------------------
# 4. Store Documents in ChromaDB
# --------------------------------------------------

vectorstores = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="Chroma_db_reranking",
    collection_name="rag_reranking"
)

print("Documents successfully stored in ChromaDB.")

# --------------------------------------------------
# 5. Load User Query
# --------------------------------------------------

query = input("\nAsk Query: ")

# --------------------------------------------------
# 6. Load Cross-Encoder Reranker
# --------------------------------------------------

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# --------------------------------------------------
# 7. Retrieve Top 20 Documents
# --------------------------------------------------

retriever = vectorstores.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 20}
)

retrieval_start = time.time()

retrieved_docs = retriever.invoke(query)

retrieval_end = time.time()

if not retrieved_docs:
    print("No relevant context found.")
    raise SystemExit

print(f"\nRetrieved documents: {len(retrieved_docs)}")

# --------------------------------------------------
# 8. Rerank Retrieved Documents
# --------------------------------------------------

rerank_start = time.time()

pairs = [
    (query, doc.page_content)
    for doc in retrieved_docs
]

scores = reranker.predict(pairs)

ranked_results = sorted(
    zip(retrieved_docs, scores),
    key=lambda x: x[1],
    reverse=True
)

# Select Top 5 Documents
result = [
    doc for doc, score in ranked_results[:5]
]

rerank_end = time.time()

# --------------------------------------------------
# 9. Display Reranking Results
# --------------------------------------------------

print("\n========== RERANKING RESULTS ==========")

for rank, (doc, score) in enumerate(
    ranked_results[:5], 1
):
    print(f"\nRank: {rank}")
    print(f"Relevance Score: {score:.4f}")
    print(f"Source: {doc.metadata}")

# --------------------------------------------------
# 10. Prepare Context
# --------------------------------------------------

context = "\n\n".join(
    [doc.page_content for doc in result]
)

prompt = f"""
You are an AI assistant.

Answer the question only using the context below.

If the answer is not available in the context,
clearly say that you do not have enough information.

Context:
{context}

Question:
{query}

Answer:
"""

# --------------------------------------------------
# 11. Generate Answer Using Groq
# --------------------------------------------------

model = ChatGroq(
    model="openai/gpt-oss-120b"
)

llm_start = time.time()

response = model.invoke(
    [HumanMessage(content=prompt)]
)

llm_end = time.time()

# --------------------------------------------------
# 12. Display Final Answer
# --------------------------------------------------

print("\n========== FINAL ANSWER ==========")
print(response.content)

# --------------------------------------------------
# 13. Display Sources
# --------------------------------------------------

print("\n========== SOURCES ==========")

for doc in result:
    print(doc.metadata)

# --------------------------------------------------
# 14. Latency Measurement
# --------------------------------------------------

retrieval_latency = retrieval_end - retrieval_start
reranking_latency = rerank_end - rerank_start
llm_latency = llm_end - llm_start

total_latency = (
    retrieval_latency
    + reranking_latency
    + llm_latency
)

print("\n========== LATENCY REPORT ==========")

print(f"Retrieval Latency : {retrieval_latency:.3f} seconds")
print(f"Reranking Latency : {reranking_latency:.3f} seconds")
print(f"LLM Latency       : {llm_latency:.3f} seconds")
print(f"Total Latency     : {total_latency:.3f} seconds")

# --------------------------------------------------
# 15. Token Usage
# --------------------------------------------------

print("\n========== TOKEN USAGE ==========")

try:
    print(response.usage_metadata)
except Exception:
    print("Token usage not available.")
