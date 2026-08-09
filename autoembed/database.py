"""The document database: JSON documents in SQLite, embeddings in-engine.

``SearchDatabase`` stores each collection as a table of JSON documents
(SQLite's JSON1 functions provide the document semantics). The crucial trick
lives in :meth:`SearchDatabase._register_functions`: the embedding model is
registered as a SQLite *function* (``autoembed_pack``), which means the
triggers installed by ``create_search_index`` can call the embedder from
inside the database engine itself.

Application code therefore never embeds anything on the write path:

    movies.insert_one({...})      # trigger embeds the new document
    movies.update_one(id, {...})  # trigger re-embeds if the indexed field changed
    movies.delete_one(id)         # trigger drops the stored vector

That is the whole point of the architecture this project recreates: the
index configuration replaces the external embedding service, the separate
vector store, and the sync layer between them.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional

from autoembed.embedders import get_model
from autoembed.vectors import pack_embedding

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def check_identifier(name: str, kind: str = "identifier") -> str:
    """Validate a name that will be interpolated into SQL DDL."""
    if not _IDENTIFIER_RE.match(name or ""):
        raise ValueError(f"Invalid {kind}: {name!r} (letters, digits, underscore only)")
    return name


def _autoembed_pack(model_name: str, text: Optional[str]) -> bytes:
    """SQL function body: embed ``text`` with ``model_name`` and pack it.

    This is the function that index triggers call. Because it is registered
    on the connection, the embedding computation happens as part of the SQL
    statement that inserted or updated the document -- no pipeline, no queue,
    no drift between documents and vectors.
    """
    model = get_model(model_name)
    return pack_embedding(model.embed(text or ""))


class Collection:
    """A Mongo-flavored handle over one JSON-document table."""

    def __init__(self, db: "SearchDatabase", name: str) -> None:
        self.db = db
        self.name = check_identifier(name, "collection name")

    # -- writes (all of them fire the auto-embedding triggers) --------------

    def insert_one(self, document: Dict[str, Any]) -> int:
        """Insert a document; returns its ``_id``."""
        cursor = self.db.conn.execute(
            f'INSERT INTO "{self.name}" (doc) VALUES (?)',
            (json.dumps(document, ensure_ascii=False),),
        )
        self.db.conn.commit()
        return int(cursor.lastrowid)

    def insert_many(self, documents: Iterable[Dict[str, Any]]) -> List[int]:
        """Insert documents in one transaction; returns their ``_id``s."""
        ids: List[int] = []
        with self.db.conn:
            for document in documents:
                cursor = self.db.conn.execute(
                    f'INSERT INTO "{self.name}" (doc) VALUES (?)',
                    (json.dumps(document, ensure_ascii=False),),
                )
                ids.append(int(cursor.lastrowid))
        return ids

    def update_one(self, doc_id: int, set_fields: Dict[str, Any]) -> None:
        """Merge ``set_fields`` into a document (like ``$set``).

        Runs as a real SQL UPDATE, so the AFTER UPDATE trigger sees old and
        new field values and re-embeds only when the indexed field changed.
        """
        current = self.find_one(doc_id)
        if current is None:
            raise KeyError(f"No document with _id={doc_id} in '{self.name}'")
        current.pop("_id", None)
        current.update(set_fields)
        self.db.conn.execute(
            f'UPDATE "{self.name}" SET doc = ? WHERE id = ?',
            (json.dumps(current, ensure_ascii=False), doc_id),
        )
        self.db.conn.commit()

    def delete_one(self, doc_id: int) -> None:
        """Delete a document (the trigger removes its stored vector)."""
        self.db.conn.execute(f'DELETE FROM "{self.name}" WHERE id = ?', (doc_id,))
        self.db.conn.commit()

    # -- reads --------------------------------------------------------------

    def find_one(self, doc_id: int) -> Optional[Dict[str, Any]]:
        row = self.db.conn.execute(
            f'SELECT id, doc FROM "{self.name}" WHERE id = ?', (doc_id,)
        ).fetchone()
        if row is None:
            return None
        document = json.loads(row["doc"])
        document["_id"] = row["id"]
        return document

    def count(self) -> int:
        row = self.db.conn.execute(f'SELECT COUNT(*) AS n FROM "{self.name}"').fetchone()
        return int(row["n"])

    # -- search -------------------------------------------------------------

    def aggregate(self, pipeline: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run a ``[$vectorSearch, $project]`` pipeline on this collection."""
        from autoembed.search import aggregate as _aggregate

        return _aggregate(self.db, self.name, pipeline)

    def create_search_index(self, name: str, definition: Dict[str, Any], verbose: bool = False):
        """Create an automated-embedding vector search index on this collection."""
        from autoembed.index import create_search_index as _create

        return _create(self.db, name, self.name, definition, verbose=verbose)


class SearchDatabase:
    """SQLite-backed document database with in-engine auto-embedding."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._register_functions()
        self._ensure_catalog()

    # -- plumbing -----------------------------------------------------------

    def _register_functions(self) -> None:
        """Register the embedding model as an in-database SQL function."""
        # deterministic=True lets SQLite use the function inside triggers and
        # (on newer versions) cache repeated calls with identical arguments.
        self.conn.create_function("autoembed_pack", 2, _autoembed_pack, deterministic=True)

    def _ensure_catalog(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS _search_indexes (
                name        TEXT PRIMARY KEY,
                collection  TEXT NOT NULL,
                definition  TEXT NOT NULL,
                model       TEXT NOT NULL,
                path        TEXT NOT NULL,
                dimensions  INTEGER NOT NULL,
                status      TEXT NOT NULL DEFAULT 'PENDING',
                created_at  TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        self.conn.commit()

    # -- collections --------------------------------------------------------

    def collection(self, name: str) -> Collection:
        """Get (and lazily create) a collection."""
        checked = check_identifier(name, "collection name")
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS "{checked}" (
                id  INTEGER PRIMARY KEY AUTOINCREMENT,
                doc TEXT NOT NULL CHECK (json_valid(doc))
            )
            """
        )
        self.conn.commit()
        return Collection(self, checked)

    def create_search_index(self, name: str, collection: str, definition: Dict[str, Any], verbose: bool = False):
        """Database-level helper mirroring ``db.createSearchIndex``-style APIs."""
        from autoembed.index import create_search_index as _create

        return _create(self, name, collection, definition, verbose=verbose)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "SearchDatabase":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
