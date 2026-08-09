"""The ``$vectorSearch``-style query stage and a minimal aggregation runner.

Because the index owns embedding generation, queries are *plain text*. The
stage spec matches the upstream automated-embedding query syntax:

.. code-block:: python

    {
        "$vectorSearch": {
            "index": "autoembed_index",
            "path": "plot",
            "query": "humans fighting machines for survival",
            "numCandidates": 100,
            "limit": 5,
        }
    }

* ``query`` is embedded at query time with the same model named in the index
  definition (never a raw vector -- supplying embeddings is exactly what the
  automated-embedding feature removes).
* ``numCandidates`` drives an ANN-style first stage: candidates are selected
  by Hamming distance over stored binary sketches, then exactly re-scored
  with cosine similarity. ``"exact": True`` (ENN) scores every document and
  is mutually exclusive with ``numCandidates``.
* Scores follow the ``vectorSearchScore`` convention: ``(1 + cosine) / 2``.

``aggregate`` runs a two-stage pipeline of ``$vectorSearch`` followed by an
optional ``$project`` (supporting field inclusion, ``"_id": 0``, and
``{"$meta": "vectorSearchScore"}``) so demo code reads like the real thing.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, List

from autoembed.database import SearchDatabase
from autoembed.embedders import get_model
from autoembed.index import get_index
from autoembed.vectors import (
    cosine,
    hamming,
    make_sketch,
    score_from_cosine,
    unpack_sketch,
    unpack_vector,
)


def vector_search(
    db: SearchDatabase, collection: str, spec: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Run one ``$vectorSearch`` stage; returns documents with ``score``."""
    # ---- validate the stage spec (mirrors the upstream field rules) -------
    index_name = spec.get("index")
    if not index_name:
        raise ValueError('$vectorSearch needs an "index" name')
    info = get_index(db, index_name)
    if info is None:
        raise ValueError(f"Search index '{index_name}' does not exist")
    if info.collection != collection:
        raise ValueError(
            f"Index '{index_name}' is defined on collection '{info.collection}', "
            f"not '{collection}'"
        )
    if info.status != "ACTIVE":
        raise ValueError(f"Index '{index_name}' is not ACTIVE yet (status: {info.status})")

    path = spec.get("path")
    if path != info.path:
        raise ValueError(
            f'"path" must be the indexed field \'{info.path}\' (got {path!r})'
        )

    query_text = spec.get("query")
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError(
            '"query" must be a natural-language string. Raw query vectors are '
            "not accepted against automated-embedding indexes."
        )

    limit = spec.get("limit")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError('"limit" must be a positive integer')

    exact = bool(spec.get("exact", False))
    num_candidates = spec.get("numCandidates")
    if exact and num_candidates is not None:
        raise ValueError('"exact" and "numCandidates" are mutually exclusive')
    if not exact:
        if num_candidates is None:
            raise ValueError('"numCandidates" is required unless "exact" is true')
        if not isinstance(num_candidates, int) or num_candidates < limit:
            raise ValueError('"numCandidates" must be an integer >= "limit"')

    # ---- embed the query text with the *index's* model --------------------
    model = get_model(info.model)
    query_vector = model.embed(query_text)
    query_sketch = make_sketch(query_vector)
    dim = info.dimensions

    # ---- stage 1: ANN candidate selection on binary sketches --------------
    rows = db.conn.execute(
        f'SELECT doc_id, emb FROM "{info.vectors_table}"'
    ).fetchall()
    if exact:
        candidates = [(row["doc_id"], row["emb"]) for row in rows]
    else:
        candidates = [
            (doc_id, emb)
            for _, doc_id, emb in heapq.nsmallest(
                num_candidates,
                (
                    (hamming(query_sketch, unpack_sketch(row["emb"], dim)), row["doc_id"], row["emb"])
                    for row in rows
                ),
                key=lambda item: (item[0], item[1]),
            )
        ]

    # ---- stage 2: exact cosine re-scoring of the candidates ---------------
    scored = heapq.nlargest(
        limit,
        (
            (score_from_cosine(cosine(query_vector, unpack_vector(emb, dim))), doc_id)
            for doc_id, emb in candidates
        ),
        key=lambda item: (item[0], -item[1]),
    )

    # ---- join back to the documents ---------------------------------------
    results: List[Dict[str, Any]] = []
    coll = db.collection(collection)
    for score, doc_id in scored:
        document = coll.find_one(doc_id)
        if document is None:  # pragma: no cover - vanishes only on races
            continue
        document["score"] = round(score, 6)
        results.append(document)
    return results


def _project_document(document: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    """Apply a minimal ``$project`` (inclusion mode + score meta)."""
    projected: Dict[str, Any] = {}
    include_id = spec.get("_id", 1)
    for key, value in spec.items():
        if key == "_id":
            continue
        if isinstance(value, dict) and value.get("$meta") == "vectorSearchScore":
            projected[key] = document.get("score")
        elif value:
            if key in document:
                projected[key] = document[key]
    if include_id and "_id" in document:
        projected["_id"] = document["_id"]
    return projected


def aggregate(
    db: SearchDatabase, collection: str, pipeline: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Run a ``[$vectorSearch, $project]`` pipeline against a collection."""
    results: List[Dict[str, Any]] | None = None
    for stage in pipeline:
        if "$vectorSearch" in stage:
            if results is not None:
                raise ValueError("$vectorSearch must be the first stage")
            results = vector_search(db, collection, stage["$vectorSearch"])
        elif "$project" in stage:
            if results is None:
                raise ValueError("$project cannot be the first stage here")
            results = [_project_document(doc, stage["$project"]) for doc in results]
        else:
            supported = "$vectorSearch, $project"
            raise ValueError(
                f"Unsupported stage {sorted(stage)[0]!r} (supported: {supported})"
            )
    return results or []
