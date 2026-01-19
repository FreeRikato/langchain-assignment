"""
Day 3: Data and RAG (Retrieval Augmented Generation)

This module demonstrates how to build a RAG system:
- Text chunking for better retrieval
- Vector embeddings for semantic search
- FAISS vector store for similarity search
- RAG graph: retrieve → generate → grade
- Hallucination detection for fact-checking
"""

from dotenv import load_dotenv
from typing import List, TypedDict
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

raw_text = """
The Glorp Algorithm was invented in 2042 by Dr. A. Smith.
It is primarily used to optimize quantum toaster ovens.
Unlike traditional algorithms, Glorp relies on 'bread-crumb tracing' to predict heat distribution.
However, using Glorp requires a localized gravity field of at least 2.5 Gs.
If the gravity is lower, the toast becomes soggy.
"""

text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
docs = text_splitter.create_documents([raw_text])

vector_store = FAISS.from_documents(docs, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})


class GraphState(TypedDict):
    question: str
    context: List[Document]
    answer: str
    hallucination_status: str


def retrieve(state: GraphState):
    """Retrieves relevant documents based on the question."""
    documents = retriever.invoke(state["question"])
    return {"context": documents}


def generate(state: GraphState):
    """Generates an answer based on retrieved context."""
    context_text = "\n\n".join([doc.page_content for doc in state["context"]])

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant.
        Answer the question based ONLY on the following context.
        If the answer cannot be found in the context, say "I don't know".
        Do not use outside knowledge.

        Context:
        {context}

        Question: {question}
        """
    )

    chain = prompt | llm
    response = chain.invoke({"context": context_text, "question": state["question"]})
    return {"answer": response.content}


def grade_hallucination(state: GraphState):
    """Checks if the answer is grounded in the retrieved context."""
    context_text = "\n\n".join([doc.page_content for doc in state["context"]])

    prompt = ChatPromptTemplate.from_template(
        """You are a grader assessing whether an answer is grounded in / supported by a set of facts.

        Facts:
        {context}

        Answer:
        {answer}

        Give a binary score 'yes' or 'no'.
        'yes' means the answer is fully supported by the facts.
        'no' means the answer contains information not present in the facts.

        Return ONLY 'yes' or 'no'.
        """
    )

    chain = prompt | llm
    score = chain.invoke({"context": context_text, "answer": state["answer"]})

    grade = str(score.content).strip().lower()
    return {"hallucination_status": grade}


workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.add_node("grader", grade_hallucination)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "grader")


def check_hallucination(state: GraphState):
    """Determines next step based on hallucination check."""
    if state["hallucination_status"] == "yes":
        return END
    else:
        print(f"!!! HALLUCINATION DETECTED: {state['answer']} !!!")
        return END


workflow.add_conditional_edges("grader", check_hallucination, {END: END})

app = workflow.compile()

result1 = app.invoke({"question": "What is the Glorp algorithm used for?"})  # type: ignore
print("Test 1 - Valid Question (Glorp Algorithm):")
print(f"Answer: {result1['answer']}")
print(f"Hallucination Status: {result1['hallucination_status']}")

result2 = app.invoke({"question": "Who is the president of Mars?"})  # type: ignore
print("\nTest 2 - Out of Context Question (Mars):")
print(f"Answer: {result2['answer']}")
print(f"Hallucination Status: {result2['hallucination_status']}")
