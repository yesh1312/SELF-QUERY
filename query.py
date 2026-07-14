"""
query.py – Builds a conversational RAG chain using the modern LangChain LCEL API.
"""
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from logging_config import setup_logger

logger = setup_logger(__name__)

STORAGE_DIR = "storage"

SYSTEM_PROMPT = (
    "You are a personal assistant with access to the user's private knowledge base. "
    "Answer ONLY using the context provided below. "
    "Always mention the source document name(s) you drew from. "
    "If the answer is not in the context, reply exactly: "
    "'I don't have that information in my knowledge base.'\n\n"
    "Context:\n{context}"
)


class RAGChain:
    """Wraps a retriever + LLM with a sliding-window chat history (k=5)."""

    def __init__(self, retriever, llm, k: int = 5):
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.history: List[BaseMessage] = []

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ])
        self.parser = StrOutputParser()

    def _format_docs(self, docs) -> str:
        if not docs:
            return "No relevant documents found in the knowledge base."
        return "\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
            for d in docs
        )

    def ask(self, question: str) -> Dict[str, Any]:
        try:
            docs = self.retriever.invoke(question)
        except Exception:
            docs = []
        context = self._format_docs(docs)

        chain = self.prompt | self.llm | self.parser
        answer = chain.invoke({
            "context": context,
            "history": self.history[-self.k * 2:],
            "question": question,
        })

        self.history.append(HumanMessage(content=question))
        self.history.append(AIMessage(content=answer))

        sources = list({d.metadata.get("source", "Unknown") for d in docs})
        return {"answer": answer, "sources": sources}

    def clear(self):
        self.history.clear()


def get_qa_chain() -> RAGChain:
    """Load ChromaDB (or create empty store) and return a ready RAGChain."""
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")

    logger.info("Loading HuggingFace embeddings…")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Always create storage dir so Chroma can initialise even when empty
    os.makedirs(STORAGE_DIR, exist_ok=True)

    logger.info("Connecting to ChromaDB…")
    db = Chroma(persist_directory=STORAGE_DIR, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    chain = RAGChain(retriever=retriever, llm=llm, k=5)
    logger.info("RAG chain ready.")
    return chain


def ask(chain: RAGChain, question: str) -> Dict[str, Any]:
    """Convenience wrapper used by the Flask app."""
    return chain.ask(question)


def query_loop() -> None:
    """Interactive CLI loop."""
    logger.info("Initialising query interface…")
    try:
        chain = get_qa_chain()
    except Exception as exc:
        print(f"Error: {exc}")
        return

    print("\n=== SelfQuery — Personal Knowledge Base ===")
    print("Type 'exit' or 'quit' to stop.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        resp = ask(chain, question)
        print(f"\nAssistant: {resp['answer']}")
        if resp["sources"]:
            print(f"Sources   : {', '.join(resp['sources'])}")
        print("-" * 60)


if __name__ == "__main__":
    query_loop()
