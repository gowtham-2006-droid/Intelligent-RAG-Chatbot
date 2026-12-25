
import os
import uuid
import streamlit as st
from langsmith import traceable

os.environ["LANGSMITH_TRACING"] = st.secrets["LANGSMITH_TRACING"]
os.environ["LANGSMITH_API_KEY"] = st.secrets["LANGSMITH_API_KEY"]
os.environ["LANGSMITH_PROJECT"] = st.secrets["LANGSMITH_PROJECT"]

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -------------------------------
# API KEY
# -------------------------------

GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

LANGSMITH_ENDPOINT = "https://aws.api.smith.langchain.com"
LANGSMITH_PROJECT = "zyro-dynamics-hr-assistant"

os.environ["LANGSMITH_ENDPOINT"] = LANGSMITH_ENDPOINT
os.environ["LANGSMITH_TRACING"] = "true"
os.environ.setdefault("LANGSMITH_PROJECT", LANGSMITH_PROJECT)

LANGSMITH_API_KEY = st.secrets.get("LANGSMITH_API_KEY")
if LANGSMITH_API_KEY:
    os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY


# -------------------------------
# LOAD HR DOCUMENTS
# -------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "hr_docs")

@st.cache_resource(
    show_spinner="Loading HR documents and building the search index...",
    show_time=True
)   
def load_rag_resources():

    documents = []

    for filename in sorted(os.listdir(PDF_DIR)):

        if filename.lower().endswith(".pdf"):

            file_path = os.path.join(PDF_DIR, filename)

            loader = PyPDFLoader(file_path)
            docs = loader.load()

            documents.extend(docs)

    if not documents:
        raise ValueError("No HR PDF documents found.")

    # -------------------------------
    # TEXT CHUNKING
    # -------------------------------

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    # -------------------------------
    # EMBEDDINGS
    # -------------------------------

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # -------------------------------
    # FAISS VECTOR STORE
    # -------------------------------

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    # -------------------------------
    # GROQ MODEL
    # -------------------------------

    model = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=GROQ_API_KEY,
        temperature=0
    )

    # -------------------------------
    # PROMPT
    # -------------------------------

    prompt = ChatPromptTemplate.from_messages([

        ("system", """
        You are a helpful HR assistant for Zyro Dynamics.

        Instructions:

        1. Answer using only the provided HR document context.
        2. Do not make up information.
        3. If the answer is not available in the context,
           clearly say that you don't know.
        4. Keep answers clear and easy to understand.

        Context:
        {context}
        """),

        ("human", "{question}")

    ])

    answer_chain = prompt | model | StrOutputParser()

    return vector_store, answer_chain


# -------------------------------
# RELEVANCE CHECK
# -------------------------------
@traceable(name="Relevance Checking")
def check_relevance(user_query, vector_store, threshold=0.15):

    results = vector_store.similarity_search_with_relevance_scores(
        user_query,
        k=4
    )

    relevant_docs = []

    for doc, score in results:

        if score >= threshold:
            relevant_docs.append(doc)

    return relevant_docs


# -------------------------------
# GREETING HANDLER
# -------------------------------

def is_greeting(query):

    greetings = [
        "hello",
        "hi",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    ]

    return query.lower().strip() in greetings


# -------------------------------
# DOCUMENT FORMATTING
# -------------------------------

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# -------------------------------
# MAIN CHAT FUNCTION
# -------------------------------

@traceable(name="HR RAG Chatbot")
def docu_chat(user_query, thread_id=None):

    if thread_id is None:
        thread_id = str(uuid.uuid4())

    trace_config = {
        "metadata": {
            "thread_id": thread_id,
            "app": "zyro-dynamics-hr-assistant"
        },
        "tags": ["hr-assistant"]
    }

    if is_greeting(user_query):

        return {
            "answer": "Hello! Welcome to the Zyro Dynamics HR Assistant. You can ask me questions about company HR policies.",
            "source_docs": [],
            "context_used": ""
        }

    vector_store, answer_chain = load_rag_resources()

    source_docs = check_relevance(
        user_query,
        vector_store,
        threshold=0.15
    )

    if not source_docs:

        return {
            "answer": "Sorry, I can only answer questions related to the provided HR documents.",
            "source_docs": [],
            "context_used": ""
        }

    context = format_docs(source_docs)

    answer = answer_chain.invoke(
        {
            "context": context,
            "question": user_query
        },
        config=trace_config
    )

    return {
        "answer": answer,
        "source_docs": source_docs,
        "context_used": context
    }
