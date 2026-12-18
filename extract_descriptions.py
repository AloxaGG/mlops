"""
extract_descriptions.py — векторная база описаний объявлений для RAG-чата.

data/*.xlsx -> документы Haystack (описание + параметры квартиры)
            -> эмбеддинги Ollama (nomic-embed-text)
            -> InMemoryDocumentStore, сохранённый на диск: features/listings_store.json

Сервис (service/rag_chat.py) загружает эту базу и ищет в ней top-K похожих объявлений.

Запуск:
    python extract_descriptions.py
    python extract_descriptions.py --limit 50     # быстрый прогон на части объявлений
"""

import argparse
import glob
import os
import re

import dotenv
import pandas as pd
from haystack import Document
from haystack.document_stores.in_memory import InMemoryDocumentStore

import preprocess

dotenv.load_dotenv(".env")
dotenv.load_dotenv(".env.example")

STORE_PATH = os.getenv("RAG_STORE_PATH", "features/listings_store.json")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
# nomic-embed-text обучена с префиксами задач: документы и запросы помечаются по-разному
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

MIN_DESCRIPTION_LEN = 80
MAX_DESCRIPTION_LEN = 2000
ADDRESS_RE = re.compile(r"^Москва,")
WALK_RE = re.compile(r"^~\d+\s*мин")


def clean_text(text: str) -> str:
    text = text.replace("\\n", "\n").replace("\r", "")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_listing(cells) -> dict | None:
    """Разбирает строку выгрузки: числовые поля — как в preprocess.py, плюс описание, адрес, метро."""
    item = preprocess.parse_row(cells)
    if item["id"] is None:
        return None

    texts = [c.strip() for c in cells if isinstance(c, str) and c.strip()]
    item["address"] = next((t for t in texts if ADDRESS_RE.match(t)), "")
    item["metro"] = ""
    for prev, cur in zip(texts, texts[1:], strict=False):
        if WALK_RE.match(cur):
            item["metro"] = prev
            break

    # Описание — самый длинный текст строки, не ссылка
    candidates = [t for t in texts if not t.startswith("http")]
    description = max(candidates, key=len, default="")
    if len(description) < MIN_DESCRIPTION_LEN:
        return None
    item["description"] = clean_text(description)[:MAX_DESCRIPTION_LEN]
    item["url"] = f"https://domclick.ru/card/sale__flat__{item['id']}"
    return item


def listing_header(item: dict) -> str:
    """Короткая строка с параметрами квартиры: попадает и в эмбеддинг, и в контекст LLM."""
    parts = []
    if item.get("rooms") is not None:
        parts.append("студия" if item["rooms"] == 0 else f"{item['rooms']}-комн.")
    if item.get("area"):
        parts.append(f"{item['area']:g} м²")
    if item.get("floor"):
        parts.append(f"этаж {item['floor']}/{item['total_floors']}")
    if item.get("price"):
        parts.append(f"{item['price']:,} ₽".replace(",", " "))
    if item.get("metro"):
        parts.append(f"метро {item['metro']}")
    if item.get("address"):
        parts.append(item["address"])
    return ", ".join(parts)


def to_document(item: dict) -> Document:
    meta = {k: item.get(k) for k in ("rooms", "area", "floor", "total_floors", "price", "metro", "address", "url")}
    return Document(id=item["id"], content=f"{listing_header(item)}\n\n{item['description']}", meta=meta)


def read_listings(folder: str) -> list[dict]:
    """Все объявления с описаниями; дубли по id схлопываются (остаётся самое длинное описание)."""
    unique: dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.xls*"))):
        df = pd.read_excel(path, dtype=str)
        found = 0
        for row in df.itertuples(index=False):
            item = parse_listing(row)
            if item is None:
                continue
            found += 1
            current = unique.get(item["id"])
            if current is None or len(item["description"]) > len(current["description"]):
                unique[item["id"]] = item
        print(f"Обработка: {path} -> {found} описаний")
    return list(unique.values())


def build_store(documents: list[Document], embedder) -> InMemoryDocumentStore:
    store = InMemoryDocumentStore(embedding_similarity_function="cosine")
    embedded = embedder.run(documents=documents)["documents"]
    store.write_documents(embedded)
    return store


def main(folder: str = "data", store_path: str = STORE_PATH, limit: int | None = None):
    listings = read_listings(folder)
    if limit:
        listings = listings[:limit]
    if not listings:
        print(f"В '{folder}' не найдено описаний. Выполните dvc pull.")
        return
    print(f"Уникальных объявлений с описанием: {len(listings)}")

    from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder

    embedder = OllamaDocumentEmbedder(model=EMBED_MODEL, url=OLLAMA_URL, prefix=DOC_PREFIX, batch_size=16)
    print(f"Эмбеддинги: модель '{EMBED_MODEL}', сервер {OLLAMA_URL}")
    try:
        store = build_store([to_document(item) for item in listings], embedder)
    except Exception as exc:
        raise SystemExit(
            f"Не удалось получить эмбеддинги от Ollama ({OLLAMA_URL}): {exc}\n"
            f"Проверьте, что сервер доступен (VPN) и модель скачана: ollama pull {EMBED_MODEL}"
        ) from exc

    os.makedirs(os.path.dirname(store_path) or ".", exist_ok=True)
    store.save_to_disk(store_path)
    print(f"Векторная база: {store.count_documents()} документов -> '{store_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Векторизация описаний объявлений для RAG-чата")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--store", default=STORE_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Взять только первые N объявлений")
    args = parser.parse_args()
    main(args.data_dir, args.store, args.limit)
