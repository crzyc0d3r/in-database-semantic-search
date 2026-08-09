#!/usr/bin/env python3
"""Ad-hoc semantic queries against the built database.

Usage (after ``python demo.py`` has built ``sample_mflix.db``):

    python query.py "a lonely robot finds a friend"
    python query.py "an underdog gets one shot at the title" --limit 3
    python query.py "who really committed the murder" --exact

Options mirror the ``$vectorSearch`` stage: ``--limit``,
``--num-candidates`` (ANN) or ``--exact`` (ENN), ``--index``, ``--db``.
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap

from autoembed.config import load_settings
from autoembed.database import SearchDatabase
from autoembed.index import get_index
from autoembed.search import aggregate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plain-English vector search.")
    parser.add_argument("query", help="natural-language query text")
    parser.add_argument("--db", default=None, help="database file (default: env/AUTOEMBED_DB_PATH)")
    parser.add_argument("--index", default="autoembed_index", help="search index name")
    parser.add_argument("--limit", type=int, default=5, help="results to return")
    parser.add_argument(
        "--num-candidates", type=int, default=100,
        help="ANN candidates to consider before exact re-scoring",
    )
    parser.add_argument(
        "--exact", action="store_true",
        help="exact nearest-neighbour search (scores every document)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    settings = load_settings()
    db_path = args.db or settings.db_path

    if not os.path.exists(db_path):
        print(f"Database '{db_path}' not found. Run:  python demo.py")
        return 1

    db = SearchDatabase(db_path)
    info = get_index(db, args.index)
    if info is None:
        print(f"Search index '{args.index}' not found in '{db_path}'. Run:  python demo.py")
        return 1

    stage = {
        "index": info.name,
        "path": info.path,
        "query": args.query,
        "limit": args.limit,
    }
    if args.exact:
        stage["exact"] = True
    else:
        stage["numCandidates"] = max(args.num_candidates, args.limit)

    pipeline = [
        {"$vectorSearch": stage},
        {"$project": {"_id": 0, "title": 1, "plot": 1,
                      "score": {"$meta": "vectorSearchScore"}}},
    ]
    results = aggregate(db, info.collection, pipeline)

    print(f'query: "{args.query}"  (index={info.name}, model={info.model})')
    if not results:
        print("  no results")
    for rank, doc in enumerate(results, start=1):
        plot = textwrap.shorten(doc.get("plot", ""), width=94, placeholder="...")
        print(f"  {rank}. [{doc['score']:.4f}] {doc.get('title', '?')}")
        print(f"     {plot}")
    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
