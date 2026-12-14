import sqlite3
from pathlib import Path

from langgraph.store.sqlite import SqliteStore


def create_preference_store(path: str | Path) -> SqliteStore:
    path = str(path)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
    store.setup()
    return store
