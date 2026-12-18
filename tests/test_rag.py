"""Тесты RAG-чата (семинар 5). Ollama не нужна: эмбеддер и LLM подменены заглушками."""
import dataclasses
import os
import sys

import pytest
from haystack import Document, component
from haystack.dataclasses import ChatMessage

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "service"))

import app as flask_app
import extract_descriptions
import rag_chat

TOKEN = "test-ci-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
KEYWORDS = ("метро", "студия", "ремонт", "парк")


def fake_vector(text: str) -> list[float]:
    """Детерминированный «эмбеддинг»: какие ключевые слова есть в тексте."""
    text = text.lower()
    return [1.0 if word in text else 0.0 for word in KEYWORDS] + [0.1]


@component
class FakeTextEmbedder:
    @component.output_types(embedding=list[float])
    def run(self, text: str):
        return {"embedding": fake_vector(text)}


@component
class FakeDocumentEmbedder:
    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]):
        return {"documents": [dataclasses.replace(d, embedding=fake_vector(d.content)) for d in documents]}


@component
class FakeLLM:
    def __init__(self):
        self.messages = None

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages: list[ChatMessage]):
        self.messages = messages
        return {"replies": [ChatMessage.from_assistant("Подходит объявление [1]")]}


ITEMS = [
    {"id": "1", "rooms": 0, "area": 25.0, "floor": 3, "total_floors": 9, "price": 9_000_000,
     "metro": "Сокол", "address": "Москва, улица А, 1", "description": "Уютная студия, свежий ремонт"},
    {"id": "2", "rooms": 2, "area": 55.0, "floor": 5, "total_floors": 12, "price": 18_000_000,
     "metro": "", "address": "Москва, улица Б, 2", "description": "Двушка с видом на парк, тихий двор"},
    {"id": "3", "rooms": 3, "area": 80.0, "floor": 1, "total_floors": 5, "price": 30_000_000,
     "metro": "Арбатская", "address": "Москва, улица В, 3", "description": "Трёшка в центре, требует вложений"},
]


@pytest.fixture()
def store():
    docs = [extract_descriptions.to_document({**item, "url": f"https://domclick.ru/card/sale__flat__{item['id']}"})
            for item in ITEMS]
    return extract_descriptions.build_store(docs, FakeDocumentEmbedder())


# ----------------------------- extract_descriptions.py -----------------------------
def test_parse_listing_extracts_description_and_metro():
    row = [
        "Москва, Мясницкая улица, 24", "Сретенский бульвар", "~5 мин.", "69 900 000 ₽",
        "https://domclick.ru/card/sale__flat__2075885830", "3-комн. квартира", "83,3 м²", "6/6 эт.",
        "Квартира в мансарде с панорамными окнами и террасой с видом на зелёный двор. От метро 3 минуты.",
    ]
    item = extract_descriptions.parse_listing(row)
    assert item["id"] == "2075885830"
    assert item["rooms"] == 3 and item["area"] == 83.3 and item["price"] == 69_900_000
    assert item["metro"] == "Сретенский бульвар"
    assert item["address"].startswith("Москва,")
    assert item["description"].startswith("Квартира в мансарде")


def test_parse_listing_skips_rows_without_description():
    row = ["https://domclick.ru/card/sale__flat__1", "1-комн. квартира", "30 м²", "2/5 эт.", "Коротко"]
    assert extract_descriptions.parse_listing(row) is None


def test_document_carries_header_and_meta():
    doc = extract_descriptions.to_document({**ITEMS[0], "url": "u"})
    assert doc.id == "1"
    assert doc.content.startswith("студия, 25 м², этаж 3/9, 9 000 000 ₽, метро Сокол")
    assert doc.meta["price"] == 9_000_000 and doc.meta["url"] == "u"


def test_store_roundtrip(store, tmp_path):
    path = str(tmp_path / "store.json")
    store.save_to_disk(path)
    loaded = rag_chat.load_store(path)
    assert loaded.count_documents() == 3


def test_load_store_missing_raises(tmp_path):
    with pytest.raises(rag_chat.RagNotReady):
        rag_chat.load_store(str(tmp_path / "nope.json"))


# ----------------------------- RAG-пайплайн -----------------------------
def test_ask_retrieves_relevant_listing_and_builds_prompt(store):
    llm = FakeLLM()
    pipe = rag_chat.build_pipeline(store, embedder=FakeTextEmbedder(), llm=llm, top_k=2)
    result = rag_chat.ask(pipe, "Ищу студию с ремонтом")

    assert result["answer"] == "Подходит объявление [1]"
    assert len(result["sources"]) == 2
    assert result["sources"][0]["id"] == "1"          # самая похожая — студия с ремонтом
    assert result["sources"][0]["url"].endswith("__1")

    system, user = llm.messages
    assert "только на основе объявлений" in system.text
    assert "Ищу студию с ремонтом" in user.text
    assert "[1] студия, 25 м²" in user.text            # контекст попал в промпт


# ----------------------------- /api/chat -----------------------------
@pytest.fixture()
def client(tmp_path, monkeypatch, store):
    monkeypatch.setattr(flask_app, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(flask_app, "TRAIN_FEATURES_PATH", str(tmp_path / "missing.csv"))
    monkeypatch.setitem(flask_app.tokens, TOKEN, "ci_user")
    flask_app.init_db()
    flask_app.app.config.update(
        TESTING=True,
        rag=rag_chat.build_pipeline(store, embedder=FakeTextEmbedder(), llm=FakeLLM(), top_k=2),
    )
    with flask_app.app.test_client() as test_client:
        yield test_client
    flask_app.app.config["rag"] = None


def test_chat_requires_token(client):
    assert client.post("/api/chat", json={"question": "студия"}).status_code == 401


def test_chat_rejects_empty_question(client):
    assert client.post("/api/chat", json={"question": "  "}, headers=AUTH).status_code == 400


def test_chat_answers_and_logs(client):
    resp = client.post("/api/chat", json={"question": "студия у метро"}, headers=AUTH)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert body["data"]["answer"] == "Подходит объявление [1]"
    assert body["data"]["sources"][0]["id"] == "1"

    records, stats = flask_app.get_chat_data()
    assert stats["total"] == 1 and stats["ok_count"] == 1
    assert records[0]["question"] == "студия у метро"
    assert records[0]["latency_ms"] is not None

    dash = client.get("/dashboard").get_data(as_text=True)
    assert "студия у метро" in dash


def test_chat_without_store_returns_503(client, monkeypatch, tmp_path):
    flask_app.app.config["rag"] = None
    monkeypatch.setattr(rag_chat, "STORE_PATH", str(tmp_path / "nope.json"))
    resp = client.post("/api/chat", json={"question": "студия"}, headers=AUTH)
    assert resp.status_code == 503
    assert "extract_descriptions.py" in resp.get_json()["data"]
    _, stats = flask_app.get_chat_data()
    assert stats["error_rate"] == 1.0
