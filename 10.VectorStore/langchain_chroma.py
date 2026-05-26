# -*- coding: utf-8 -*-

# ============================================================
# INSTALL REQUIRED PACKAGES
# ============================================================

# Run this in terminal (NOT inside .py file)
# pip install langchain langchain-community langchain-huggingface chromadb sentence-transformers

# ============================================================
# IMPORTS
# ============================================================

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# ============================================================
# CREATE DOCUMENTS
# ============================================================

doc1 = Document(
    page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
    metadata={"team": "Royal Challengers Bangalore"}
)

doc2 = Document(
    page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
    metadata={"team": "Mumbai Indians"}
)

doc3 = Document(
    page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
    metadata={"team": "Chennai Super Kings"}
)

doc4 = Document(
    page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
    metadata={"team": "Mumbai Indians"}
)

doc5 = Document(
    page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
    metadata={"team": "Chennai Super Kings"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

# ============================================================
# HUGGING FACE EMBEDDINGS
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ============================================================
# CREATE CHROMA VECTOR STORE
# ============================================================

vector_store = Chroma(
    embedding_function=embedding_model,
    persist_directory="my_chroma_db",
    collection_name="sample"
)

# ============================================================
# ADD DOCUMENTS
# ============================================================

vector_store.add_documents(docs)

# ============================================================
# VIEW DOCUMENTS
# ============================================================

data = vector_store.get(
    include=["documents", "metadatas"]
)

print("\n========== STORED DOCUMENTS ==========")
print(data)

# ============================================================
# SIMILARITY SEARCH
# ============================================================

results = vector_store.similarity_search(
    query="Who among these are a bowler?",
    k=2
)

print("\n========== SIMILARITY SEARCH ==========")

for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)

# ============================================================
# SEARCH WITH SCORE
# ============================================================

results_with_score = vector_store.similarity_search_with_score(
    query="Who among these are a bowler?",
    k=2
)

print("\n========== SEARCH WITH SCORE ==========")

for i, (doc, score) in enumerate(results_with_score):
    print(f"\n--- Result {i+1} ---")
    print("Score:", score)
    print(doc.page_content)

# ============================================================
# METADATA FILTERING
# ============================================================

filtered_results = vector_store.similarity_search_with_score(
    query="IPL players",
    filter={"team": "Chennai Super Kings"}
)

print("\n========== FILTERED RESULTS ==========")

for i, (doc, score) in enumerate(filtered_results):
    print(f"\n--- Result {i+1} ---")
    print("Score:", score)
    print(doc.page_content)

# ============================================================
# GET DOCUMENT IDS
# ============================================================

all_data = vector_store.get()

print("\n========== DOCUMENT IDS ==========")
print(all_data["ids"])

# ============================================================
# UPDATE DOCUMENT
# ============================================================

updated_doc1 = Document(
    page_content="""
    Virat Kohli, the former captain of Royal Challengers Bangalore (RCB),
    is renowned for his aggressive leadership and consistent batting performances.
    He holds the record for the most runs in IPL history.
    """,
    metadata={"team": "Royal Challengers Bangalore"}
)

# Replace this ID with your actual printed ID
document_id = all_data["ids"][0]

vector_store.update_document(
    document_id=document_id,
    document=updated_doc1
)

print("\n========== AFTER UPDATE ==========")

print(vector_store.get(include=["documents"]))

# ============================================================
# DELETE DOCUMENT
# ============================================================

vector_store.delete(ids=[document_id])

print("\n========== AFTER DELETE ==========")

print(vector_store.get(include=["documents"]))