"""Automated-embedding vector search indexes.

``create_search_index`` accepts the exact index-definition shape used by the
upstream automated-embedding feature:

.. code-block:: json

    {
      "fields": [
        {
          "type": "text",
          "path": "plot",
          "model": "local-hash-256"
        }
      ]
    }

``type: "text"`` (rather than ``type: "vector"``) is the whole feature: you
point the index at a raw text field and name a model, and the database owns
embedding generation from then on. Concretely, creating the index:

1. registers the definition in the ``_search_indexes`` catalog (``PENDING``),
2. creates a vector side table ``_vec_<index-name>``,
3. installs AFTER INSERT / AFTER UPDATE / AFTER DELETE triggers on the
   collection that call the in-database ``autoembed_pack`` SQL function, and
4. backfills embeddings for every existing document in one SQL statement,
   after which the index flips to ``ACTIVE``.

As in the upstream feature, the automated-embedding field is mutually
exclusive with self-managed vector options (``numDimensions``,
``similarity``, ``quantization``) -- those belong to indexes over
pre-computed embeddings, which is exactly the pipeline this feature removes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from autoembed.database import SearchDatabase, check_identifier
from autoembed.embedders import get_model

_FORBIDDEN_WITH_TEXT = ("numDimensions", "similarity", "quantization")


@dataclass(frozen=True)
class IndexInfo:
    """Catalog entry for one automated-embedding index."""

    name: str
    collection: str
    path: str
    model: str
    dimensions: int
    status: str
    definition: Dict[str, Any]

    @property
    def vectors_table(self) -> str:
        return f"_vec_{self.name}"


def _parse_definition(definition: Dict[str, Any]) -> Dict[str, str]:
    """Validate an automated-embedding index definition; return field spec."""
    if not isinstance(definition, dict) or "fields" not in definition:
        raise ValueError('Index definition must be of the form {"fields": [...]}')
    fields = definition["fields"]
    if not isinstance(fields, list) or len(fields) != 1:
        raise ValueError("This recreation supports exactly one indexed field")
    field = fields[0]
    if field.get("type") != "text":
        raise ValueError(
            'Automated embedding requires the field "type" to be "text". '
            'Use "type": "vector" indexes only for pre-computed embeddings '
            "(the pipeline this feature replaces)."
        )
    for banned in _FORBIDDEN_WITH_TEXT:
        if banned in field:
            raise ValueError(
                f'"{banned}" is mutually exclusive with automated embedding '
                '("type": "text") fields'
            )
    path = field.get("path")
    model = field.get("model")
    if not path or not isinstance(path, str):
        raise ValueError('The index definition needs a "path" (text field to index)')
    if not model or not isinstance(model, str):
        raise ValueError('The index definition needs a "model" (embedding model name)')
    check_identifier(path, "field path")
    return {"path": path, "model": model}


def create_search_index(
    db: SearchDatabase,
    name: str,
    collection: str,
    definition: Dict[str, Any],
    verbose: bool = False,
) -> IndexInfo:
    """Create an automated-embedding vector search index and backfill it."""
    index_name = check_identifier(name, "index name")
    collection_name = check_identifier(collection, "collection name")
    spec = _parse_definition(definition)
    model = get_model(spec["model"])
    path = spec["path"]
    vectors_table = f"_vec_{index_name}"

    if get_index(db, index_name) is not None:
        raise ValueError(f"Search index '{index_name}' already exists")

    # 1. Catalog entry: the index exists but is not yet queryable.
    db.conn.execute(
        "INSERT INTO _search_indexes (name, collection, definition, model, path, dimensions, status) "
        "VALUES (?, ?, ?, ?, ?, ?, 'PENDING')",
        (
            index_name,
            collection_name,
            json.dumps(definition),
            model.name,
            path,
            model.dimensions,
        ),
    )

    # 2. Vector side table, owned by the index.
    db.conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS "{vectors_table}" (
            doc_id INTEGER PRIMARY KEY,
            emb    BLOB NOT NULL
        )
        """
    )

    # 3. Triggers: the database maintains the vectors from here on.
    embed_new = (
        f"autoembed_pack('{model.name}', "
        f"COALESCE(json_extract(NEW.doc, '$.{path}'), ''))"
    )
    db.conn.executescript(
        f"""
        CREATE TRIGGER IF NOT EXISTS "_ae_{index_name}_ins"
        AFTER INSERT ON "{collection_name}"
        BEGIN
            INSERT OR REPLACE INTO "{vectors_table}" (doc_id, emb)
            VALUES (NEW.id, {embed_new});
        END;

        CREATE TRIGGER IF NOT EXISTS "_ae_{index_name}_upd"
        AFTER UPDATE ON "{collection_name}"
        WHEN json_extract(NEW.doc, '$.{path}') IS NOT json_extract(OLD.doc, '$.{path}')
        BEGIN
            INSERT OR REPLACE INTO "{vectors_table}" (doc_id, emb)
            VALUES (NEW.id, {embed_new});
        END;

        CREATE TRIGGER IF NOT EXISTS "_ae_{index_name}_del"
        AFTER DELETE ON "{collection_name}"
        BEGIN
            DELETE FROM "{vectors_table}" WHERE doc_id = OLD.id;
        END;
        """
    )
    db.conn.commit()
    if verbose:
        print(f"  [index] {index_name}: definition registered, status PENDING")

    # 4. Backfill existing documents entirely inside the database, then the
    #    index flips to ACTIVE.
    count_row = db.conn.execute(
        f'SELECT COUNT(*) AS n FROM "{collection_name}"'
    ).fetchone()
    if verbose:
        print(
            f"  [index] {index_name}: embedding {count_row['n']} existing "
            f"document(s) in-engine with '{model.name}'..."
        )
    with db.conn:
        db.conn.execute(
            f"""
            INSERT OR REPLACE INTO "{vectors_table}" (doc_id, emb)
            SELECT id,
                   autoembed_pack('{model.name}',
                                  COALESCE(json_extract(doc, '$.{path}'), ''))
            FROM "{collection_name}"
            """
        )
        db.conn.execute(
            "UPDATE _search_indexes SET status = 'ACTIVE' WHERE name = ?",
            (index_name,),
        )
    if verbose:
        print(f"  [index] {index_name}: status ACTIVE")

    info = get_index(db, index_name)
    assert info is not None
    return info


def get_index(db: SearchDatabase, name: str) -> Optional[IndexInfo]:
    """Look up one index by name."""
    row = db.conn.execute(
        "SELECT * FROM _search_indexes WHERE name = ?", (name,)
    ).fetchone()
    if row is None:
        return None
    return IndexInfo(
        name=row["name"],
        collection=row["collection"],
        path=row["path"],
        model=row["model"],
        dimensions=int(row["dimensions"]),
        status=row["status"],
        definition=json.loads(row["definition"]),
    )


def list_indexes(db: SearchDatabase) -> List[IndexInfo]:
    """All indexes in the catalog."""
    rows = db.conn.execute("SELECT name FROM _search_indexes ORDER BY name").fetchall()
    return [info for row in rows if (info := get_index(db, row["name"])) is not None]


def drop_search_index(db: SearchDatabase, name: str) -> None:
    """Drop an index, its vectors, and its triggers."""
    info = get_index(db, name)
    if info is None:
        return
    db.conn.executescript(
        f"""
        DROP TRIGGER IF EXISTS "_ae_{info.name}_ins";
        DROP TRIGGER IF EXISTS "_ae_{info.name}_upd";
        DROP TRIGGER IF EXISTS "_ae_{info.name}_del";
        DROP TABLE IF EXISTS "{info.vectors_table}";
        """
    )
    db.conn.execute("DELETE FROM _search_indexes WHERE name = ?", (name,))
    db.conn.commit()


def stored_embedding(db: SearchDatabase, index_name: str, doc_id: int) -> Optional[bytes]:
    """Raw stored embedding BLOB for one document (for inspection/demos)."""
    info = get_index(db, index_name)
    if info is None:
        return None
    row = db.conn.execute(
        f'SELECT emb FROM "{info.vectors_table}" WHERE doc_id = ?', (doc_id,)
    ).fetchone()
    return None if row is None else bytes(row["emb"])
