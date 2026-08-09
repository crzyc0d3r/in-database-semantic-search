# in-database-semantic-search

Semantic search **inside your database, without an embedding pipeline** — a fully
local, offline recreation of the *automated embedding* pattern from
[MongoDB Atlas Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/automated-embedding/),
rebuilt on SQLite so you can run the whole idea on your laptop in seconds.

Type a plain-English query against a collection of movie plots and get back
semantically relevant results — without writing a single line of embedding code
on the write path.

```text
query: "humans fighting machines for survival"
   1. [0.6986] The Terminator
   2. [0.6641] Blade Runner
   3. [0.6508] The Matrix
```

## The idea

When you add semantic search to an app, the standard move is to wire up an
external embedding service, sync vectors to a separate store, and write glue
code to keep everything updated as data changes. The real problem shows up
later: your data changes, your pipeline has already run, and search quality
degrades in ways that are hard to pin down because nothing is explicitly
broken.

The automated-embedding approach deletes that whole stack. You point a vector
search index at a raw **text** field and name an embedding model:

```json
{
  "fields": [
    { "type": "text", "path": "plot", "model": "local-hash-256" }
  ]
}
```

From that moment the **database** generates and maintains the vectors:

- creating the index backfills embeddings for every existing document
  (status `PENDING` → `ACTIVE`),
- every insert embeds the new document,
- every update of the indexed field **re-embeds it automatically**, so search
  stays current,
- queries are natural-language strings, embedded at query time with the same
  model — you cannot even pass a raw query vector.

One index config replaces the embedding service, the vector store, and the
sync layer you used to maintain separately.

In MongoDB Atlas this is the [Automated Embedding](https://www.mongodb.com/docs/atlas/atlas-vector-search/automated-embedding/)
index type, with the embedding models provided server-side by
[Voyage AI](https://www.voyageai.com/) (`voyage-3-large`, `voyage-3.5`,
`voyage-3.5-lite`), typically demoed on the
[`sample_mflix.movies`](https://www.mongodb.com/docs/atlas/sample-data/sample-mflix/)
dataset of ~21,000 movie plots. This repository recreates the same
architecture — same index definition shape, same `$vectorSearch` query shape,
same lifecycle — as a standalone offline project:

| Upstream concept                          | This project                                             |
| ----------------------------------------- | -------------------------------------------------------- |
| Atlas cluster                             | A single SQLite file (`sample_mflix.db`)                 |
| Collection of JSON documents              | JSON1 document table (`movies`)                          |
| Automated-embedding index (`type: text`)  | `create_search_index()` + catalog + vector side table    |
| Server-side Voyage AI embedding           | Embedder registered as an **in-database SQL function**, invoked by AFTER INSERT/UPDATE/DELETE **triggers** |
| `$vectorSearch` with a text `query`       | `vector_search()` / `aggregate()` stage, same field names |
| `numCandidates` (ANN) / `exact` (ENN)     | Binary-sketch Hamming prefilter, then exact cosine re-scoring |
| `vectorSearchScore`                       | `(1 + cosine) / 2`, projected via `{"$meta": "vectorSearchScore"}` |
| `sample_mflix.movies` (~21k plots)        | 48 bundled movie documents with the same shape           |

## Quickstart

Python 3.10+ and nothing else — no services, no keys, no third-party packages.

```bash
git clone <this-repo> && cd in-database-semantic-search
python demo.py                                   # ingest -> index -> query -> live updates
python query.py "a lonely robot finds a friend"  # your own queries
python query.py "who really committed the murder" --limit 3 --exact
```

`demo.py` builds `sample_mflix.db`, creates the `autoembed_index`, runs
several plain-English queries, then inserts and edits a document to show the
triggers re-embedding it with **zero** application-side embedding calls.

If the repo lives on a network/synced drive where SQLite cannot take file
locks (`sqlite3.OperationalError: disk I/O error`), point the database at a
local path: `AUTOEMBED_DB_PATH=/tmp/sample_mflix.db python demo.py`.

## Architecture

```mermaid
flowchart TD
    subgraph APP["Application code"]
        W["insert_one / update_one / delete_one"]
        Q["aggregate([$vectorSearch, $project])<br/>query = plain English"]
    end

    subgraph DB["SQLite database (one file)"]
        M["movies<br/>JSON documents"]
        T["AFTER INSERT / UPDATE / DELETE<br/>triggers"]
        F["autoembed_pack()<br/>embedding model registered<br/>as an in-database SQL function"]
        V["_vec_autoembed_index<br/>float32 vectors + binary sketches"]
        C["_search_indexes catalog<br/>definition - model - status"]
    end

    W --> M
    M -- "row changed" --> T
    T -- "embed indexed field" --> F
    F -- "packed vector" --> V
    C -. "declares path + model" .-> T

    Q --> S1["stage 1: ANN candidates<br/>Hamming over sketches (numCandidates)"]
    S1 --> S2["stage 2: exact cosine re-scoring (limit)"]
    V --> S1
    F -- "embed query text" --> S1
    S2 --> R["ranked documents + vectorSearchScore"]
```

The write path never leaves the database: the triggers call the embedding
model *as a SQL function*, so documents and vectors cannot drift apart. The
read path embeds the query string with the same model the index declared.

## Code map

| File                        | Responsibility                                                                 |
| --------------------------- | ------------------------------------------------------------------------------ |
| `demo.py`                   | Main entry point: ingest → create index → query → live insert/update demo      |
| `query.py`                  | CLI for ad-hoc plain-English queries against the built database                |
| `autoembed/__init__.py`     | Package exports (`SearchDatabase`, `create_search_index`, `aggregate`, ...)    |
| `autoembed/config.py`       | Env vars / `.env` loading, offline defaults (`AUTOEMBED_MODEL`, `AUTOEMBED_DB_PATH`) |
| `autoembed/database.py`     | JSON-document collections on SQLite; registers the embedder as an in-database SQL function |
| `autoembed/index.py`        | Automated-embedding index: definition parsing, catalog, triggers, backfill, `PENDING→ACTIVE` |
| `autoembed/search.py`       | `$vectorSearch` stage (ANN/ENN, validation) and the `[$vectorSearch, $project]` pipeline runner |
| `autoembed/embedders.py`    | Model registry: deterministic local hashing embedder + hosted-model swap-in point |
| `autoembed/vectors.py`      | Vector BLOB packing, binary sketches, Hamming distance, cosine, score mapping  |
| `autoembed/sample_data.py`  | 48 bundled `sample_mflix`-style movie documents (`title`, `year`, `genres`, `plot`) |
| `.env.example`              | Placeholder environment variables (offline defaults, optional hosted-model key) |

## Swapping in a real embedding model

The default model, `local-hash-256`, is a deterministic signed
feature-hashing embedder (words, bigrams, character trigrams, and a small
synonym-group lexicon). It is dependency-free and fully offline, and it is
good enough to demonstrate cross-vocabulary matching — but it is a stand-in,
not a neural embedding model. The embedder is the single swap-in point:

1. **Hosted (mirrors upstream):** set `AUTOEMBED_MODEL=voyage-3-large` and
   `VOYAGE_API_KEY=...` (see `.env.example`); `autoembed/embedders.py`
   already ships a stdlib HTTP client for the
   [Voyage AI embeddings API](https://docs.voyageai.com/docs/embeddings).
2. **Local neural:** subclass `EmbeddingModel` (one `embed(text)` method),
   wrap e.g. a [sentence-transformers](https://github.com/UKPLab/sentence-transformers)
   model, and add it to `MODEL_REGISTRY`. Recreate the index and everything
   downstream — triggers, backfill, queries — picks it up unchanged.

Because the model name lives in the index definition, swapping models is a
*reindex*, not an application change — exactly the property that makes the
in-database approach clean.

## Notes and limits

- This is a teaching-scale recreation: candidate selection scans all sketches
  (fine for thousands of documents) instead of an HNSW graph.
- One indexed text field per index; `numDimensions` / `similarity` /
  `quantization` are rejected for `type: "text"` fields, matching the
  upstream rule that automated embedding and self-managed vectors are
  mutually exclusive.
- Related projects if you want to go further:
  [MongoDB Vector Search docs](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-overview/),
  [Voyage AI](https://www.voyageai.com/),
  [sqlite-vec](https://github.com/asg017/sqlite-vec) (a real vector-search
  extension for SQLite), and
  [SQLite JSON1](https://sqlite.org/json1.html) (the document layer used here).
