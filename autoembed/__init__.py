"""autoembed: semantic search inside the database, without an embedding pipeline.

A local, offline recreation of the "automated embedding" pattern popularized by
MongoDB Atlas Vector Search: you declare a vector search index on a raw *text*
field and name an embedding model, and the database itself generates and
maintains the vectors -- at index build time, on every insert, and on every
update of the indexed field. Queries are plain natural-language strings that
are embedded on the fly with the same model.

There is no external embedding service to call from application code, no
separate vector store, and no sync layer to keep the two consistent.

This package implements the same architecture on top of SQLite:

- ``SearchDatabase``     -- a document database (JSON documents in SQLite)
- ``create_search_index``-- registers an Atlas-style automated-embedding index
                            definition and installs triggers that embed inside
                            the database engine
- ``vector_search``      -- a ``$vectorSearch``-style stage that takes a raw
                            text ``query`` (plus ``numCandidates`` / ``limit``)
- ``aggregate``          -- runs a tiny ``[$vectorSearch, $project]`` pipeline
"""

from autoembed.database import SearchDatabase
from autoembed.index import create_search_index, drop_search_index, get_index, list_indexes
from autoembed.search import aggregate, vector_search

__all__ = [
    "SearchDatabase",
    "create_search_index",
    "drop_search_index",
    "get_index",
    "list_indexes",
    "aggregate",
    "vector_search",
]

__version__ = "1.0.0"
