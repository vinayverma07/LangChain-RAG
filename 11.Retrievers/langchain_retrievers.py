# -*- coding: utf-8 -*-

# Install required packages
# !pip install -q langchain langchain-community langchain-huggingface \
# faiss-cpu chromadb transformers sentence-transformers wikipedia

# ============================================================
# USING HUGGING FACE MODELS INSTEAD OF OPENAI
# ============================================================

from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import pipeline
from langchain_core.documents import Document

# ============================================================
# 1. WIKIPEDIA RETRIEVER
# ============================================================

from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(
    top_k_results=2,
    lang="en"
)

query = "the geopolitical history of india and pakistan from the perspective of a chinese"

docs = retriever.invoke(query)

for i, doc in enumerate(docs):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content[:1000])


# ============================================================
# 2. VECTOR STORE RETRIEVER (CHROMA)
# ============================================================

from langchain_community.vectorstores import Chroma

# Documents
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]

# HuggingFace Embedding Model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create Chroma vector store
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="my_collection"
)

# Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

query = "What is Chroma used for?"

results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)

# Similarity Search
results = vectorstore.similarity_search(query, k=2)

for i, doc in enumerate(results):
    print(f"\n--- Similarity Result {i+1} ---")
    print(doc.page_content)


# ============================================================
# 3. MMR RETRIEVER
# ============================================================

from langchain_community.vectorstores import FAISS

docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]

# FAISS vector store
vectorstore = FAISS.from_documents(
    documents=docs,
    embedding=embedding_model
)

# MMR Retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "lambda_mult": 0.5
    }
)

query = "What is LangChain?"

results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)


# ============================================================
# 4. MULTIQUERY RETRIEVER
# ============================================================

from langchain_classic.retrievers.multi_query import MultiQueryRetriever

# Sample docs
all_docs = [
    Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression."),
    Document(page_content="Consuming leafy greens and fruits helps detox the body and improve longevity."),
    Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation."),
    Document(page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity."),
    Document(page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy."),
    Document(page_content="The solar energy system in modern homes helps balance electricity demand."),
    Document(page_content="Python balances readability with power."),
]

# FAISS store
vectorstore = FAISS.from_documents(
    documents=all_docs,
    embedding=embedding_model
)

# HuggingFace Text Generation Pipeline
pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=100
)

llm = HuggingFacePipeline(pipeline=pipe)

# Similarity Retriever
similarity_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# MultiQuery Retriever
multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    llm=llm
)

query = "How to improve energy levels and maintain balance?"

print("\n========== Similarity Retriever ==========")

similarity_results = similarity_retriever.invoke(query)

for i, doc in enumerate(similarity_results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)

print("\n========== MultiQuery Retriever ==========")

multiquery_results = multiquery_retriever.invoke(query)

for i, doc in enumerate(multiquery_results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)


# ============================================================
# 5. CONTEXTUAL COMPRESSION RETRIEVER
# ============================================================

from langchain_classic.retrievers.contextual_compression import (
    ContextualCompressionRetriever
)

from langchain_classic.retrievers.document_compressors import (
    LLMChainExtractor
)

docs = [
    Document(page_content="""
        The Grand Canyon is one of the most visited natural wonders.
        Photosynthesis is the process by which green plants convert sunlight into energy.
        Millions of tourists travel to see it every year.
    """),

    Document(page_content="""
        In medieval Europe, castles were built primarily for defense.
        The chlorophyll in plant cells captures sunlight during photosynthesis.
        Knights wore armor made of metal.
    """),

    Document(page_content="""
        Basketball was invented by Dr. James Naismith.
        NBA is now a global league.
    """),

    Document(page_content="""
        The history of cinema began in the late 1800s.
        Photosynthesis does not occur in animal cells.
        Modern filmmaking involves CGI.
    """)
]

# Vector store
vectorstore = FAISS.from_documents(
    docs,
    embedding_model
)

base_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# HuggingFace LLM Compressor
compressor = LLMChainExtractor.from_llm(llm)

# Compression Retriever
compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)

query = "What is photosynthesis?"

compressed_results = compression_retriever.invoke(query)

for i, doc in enumerate(compressed_results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)