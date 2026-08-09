#!/usr/bin/env python3
"""End-to-end walkthrough: semantic search inside the database.

Recreates the automated-embedding flow locally, start to finish:

1. Load a ``sample_mflix``-style ``movies`` collection into SQLite.
2. Create a vector search index named ``autoembed_index`` from an
   Atlas-style automated-embedding definition -- ``type: "text"``,
   ``path: "plot"``, and a ``model`` name. The database backfills all
   embeddings itself (PENDING -> ACTIVE).
3. Run plain-English ``$vectorSearch`` queries. No query vectors anywhere.
4. Insert and update documents and watch the index re-embed them
   automatically -- the part an external embedding pipeline always gets
   wrong eventually.

Run:  python demo.py
"""

from __future__ import annotations

import hashlib
import os
import textwrap

from autoembed.config import load_settings
from autoembed.database import SearchDatabase
from autoembed.index import stored_embedding
from autoembed.sample_data import SAMPLE_MOVIES

INDEX_NAME = "autoembed_index"

DEMO_QUERIES = [
    "humans fighting machines for survival",
    "astronauts stranded far from home trying to get back",
    "a clever crew pulling off a daring heist",
    "falling in love on a doomed voyage",
]


def hr(char: str = "-", width: int = 74) -> str:
    return char * width


def show_results(results, limit_plot: int = 88) -> None:
    if not results:
        print("   (no results)")
        return
    for rank, doc in enumerate(results, start=1):
        plot = textwrap.shorten(doc.get("plot", ""), width=limit_plot, placeholder="...")
        print(f"   {rank}. [{doc['score']:.4f}] {doc['title']}")
        print(f"      {plot}")


def run_query(collection, query: str, limit: int = 5, num_candidates: int = 100):
    pipeline = [
        {
            "$vectorSearch": {
                "index": INDEX_NAME,
                "path": "plot",
                "query": query,
                "numCandidates": num_candidates,
                "limit": limit,
            }
        },
        {
            "$project": {
                "_id": 0,
                "title": 1,
                "plot": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return collection.aggregate(pipeline)


def main() -> None:
    settings = load_settings()

    print(hr("="))
    print("SEMANTIC SEARCH INSIDE THE DATABASE -- NO EMBEDDING PIPELINE")
    print(hr("="))
    print(
        "No external embedding service, no separate vector store, no sync\n"
        "layer. One index definition; the database does the rest.\n"
    )

    # ------------------------------------------------------------------ 1
    print("STEP 1  Load the sample movie collection")
    if os.path.exists(settings.db_path):
        os.remove(settings.db_path)
    db = SearchDatabase(settings.db_path)
    movies = db.collection("movies")
    movies.insert_many(SAMPLE_MOVIES)
    print(f"   {movies.count()} documents in '{settings.db_path}' -> collection 'movies'\n")

    # ------------------------------------------------------------------ 2
    print("STEP 2  Create the automated-embedding vector search index")
    definition = {
        "fields": [
            {
                "type": "text",          # index a raw TEXT field...
                "path": "plot",          # ...this one...
                "model": settings.model,  # ...with this embedding model.
            }
        ]
    }
    print(f"   definition: {definition}")
    info = movies.create_search_index(INDEX_NAME, definition, verbose=True)
    print(
        f"   -> '{info.name}' on movies.{info.path} | model={info.model} "
        f"({info.dimensions}d) | status={info.status}\n"
    )

    # ------------------------------------------------------------------ 3
    print("STEP 3  Query in plain English ($vectorSearch with a text query)")
    for query in DEMO_QUERIES:
        print(f'\n   query: "{query}"')
        show_results(run_query(movies, query, limit=3))
    print(
        "\n   Note the top hits share few or none of the query's exact words --\n"
        "   that is the index matching meaning, not keywords.\n"
    )

    # ------------------------------------------------------------------ 4
    print("STEP 4  Change the data; the index re-embeds by itself")
    dragon_query = "a dragon guarding stolen treasure"
    print(f'\n   query: "{dragon_query}" (before any change)')
    show_results(run_query(movies, dragon_query, limit=3))

    print("\n   -> insert_one(The Hobbit)  [no embedding code on the write path]")
    hobbit_id = movies.insert_one(
        {
            "title": "The Hobbit: An Unexpected Journey",
            "year": 2012,
            "genres": ["Fantasy", "Adventure"],
            "plot": "A homebody joins a company of dwarves to reclaim their "
                    "mountain kingdom and its gold from the dragon that took it.",
        }
    )
    print(f'\n   query: "{dragon_query}" (after insert)')
    show_results(run_query(movies, dragon_query, limit=3))

    before = stored_embedding(db, INDEX_NAME, hobbit_id)
    print("\n   -> update_one(The Hobbit, new plot)  [trigger re-embeds the doc]")
    movies.update_one(
        hobbit_id,
        {
            "plot": "A reluctant burglar is hired by dwarves to steal back "
                    "their treasure hoard from a fire-breathing dragon under "
                    "the mountain."
        },
    )
    after = stored_embedding(db, INDEX_NAME, hobbit_id)
    fingerprint = lambda blob: hashlib.sha1(blob or b"").hexdigest()[:10]  # noqa: E731
    print(
        f"      stored embedding {fingerprint(before)} -> {fingerprint(after)} "
        f"(changed: {before != after})"
    )
    print(f'\n   query: "{dragon_query}" (after update)')
    show_results(run_query(movies, dragon_query, limit=3))

    # ------------------------------------------------------------------ done
    print()
    print(hr("="))
    print(
        "One index config replaced the embedding service, the vector store,\n"
        "and the sync layer. Try your own queries:\n"
        '    python query.py "a lonely robot finds a friend"'
    )
    print(hr("="))
    db.close()


if __name__ == "__main__":
    main()
