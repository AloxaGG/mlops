"""RAG-чат по описаниям объявлений: Haystack + Ollama.

Пайплайн на каждый вопрос:
    вопрос -> OllamaTextEmbedder -> InMemoryEmbeddingRetriever (top-K похожих объявлений)
           -> ChatPromptBuilder (объявления как контекст) -> OllamaChatGenerator -> ответ

Векторную базу заранее строит extract_descriptions.py (features/listings_store.json);
сервис её только читает.
"""
import logging
import os

import dotenv
from haystack import Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore

dotenv.load_dotenv(".env")
dotenv.load_dotenv(".env.example")
logger = logging.getLogger(__name__)

STORE_PATH = os.getenv("RAG_STORE_PATH", "features/listings_store.json")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
TOP_K = int(os.getenv("RAG_TOP_K", "3"))
QUERY_PREFIX = "search_query: "  # пара к префиксу search_document: в extract_descriptions.py

SYSTEM_PROMPT = (
    "Ты помощник по подбору квартир в Москве. Отвечай по-русски, кратко, "
    "только на основе объявлений из контекста. Ссылайся на объявления по номерам, например [1]. "
    "Если подходящих объявлений нет, прямо скажи об этом и ничего не придумывай."
)
USER_TEMPLATE = """Объявления:
{% for doc in documents %}
[{{ loop.index }}] {{ doc.content }}
{% endfor %}
Вопрос: {{ question }}"""


class RagNotReady(RuntimeError):
    """Векторная база ещё не построена."""


def load_store(path: str | None = None) -> InMemoryDocumentStore:
    path = path or STORE_PATH
    if not os.path.exists(path):
        raise RagNotReady(f"Нет векторной базы '{path}'. Запустите: python extract_descriptions.py")
    return InMemoryDocumentStore.load_from_disk(path)


def build_pipeline(store: InMemoryDocumentStore, embedder=None, llm=None, top_k: int = TOP_K) -> Pipeline:
    """Собирает пайплайн; embedder и llm можно подменить (так делают тесты)."""
    if embedder is None:
        from haystack_integrations.components.embedders.ollama import OllamaTextEmbedder
        embedder = OllamaTextEmbedder(model=EMBED_MODEL, url=OLLAMA_URL)
    if llm is None:
        from haystack_integrations.components.generators.ollama import OllamaChatGenerator
        llm = OllamaChatGenerator(model=LLM_MODEL, url=OLLAMA_URL, timeout=180,
                                  generation_kwargs={"temperature": 0.2})

    prompt = ChatPromptBuilder(
        template=[ChatMessage.from_system(SYSTEM_PROMPT), ChatMessage.from_user(USER_TEMPLATE)],
        required_variables=["documents", "question"],
    )
    pipe = Pipeline()
    pipe.add_component("embedder", embedder)
    pipe.add_component("retriever", InMemoryEmbeddingRetriever(document_store=store, top_k=top_k))
    pipe.add_component("prompt", prompt)
    pipe.add_component("llm", llm)
    pipe.connect("embedder.embedding", "retriever.query_embedding")
    pipe.connect("retriever.documents", "prompt.documents")
    pipe.connect("prompt.prompt", "llm.messages")
    return pipe


def ask(pipe: Pipeline, question: str) -> dict:
    """Ответ LLM и объявления, которые попали в контекст."""
    result = pipe.run(
        {"embedder": {"text": QUERY_PREFIX + question}, "prompt": {"question": question}},
        include_outputs_from={"retriever"},
    )
    sources = [
        {
            "n": i,
            "id": doc.id,
            "url": doc.meta.get("url"),
            "rooms": doc.meta.get("rooms"),
            "area": doc.meta.get("area"),
            "price": doc.meta.get("price"),
            "metro": doc.meta.get("metro"),
            "score": round(float(doc.score), 3) if doc.score is not None else None,
        }
        for i, doc in enumerate(result["retriever"]["documents"], start=1)
    ]
    return {"answer": result["llm"]["replies"][0].text, "sources": sources}
