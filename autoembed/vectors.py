"""Vector storage primitives: packing, binary sketches, distance math.

Every embedding is stored in the database as a single BLOB with two parts:

* ``dim`` little-endian float32 values -- the full embedding vector, and
* ``ceil(dim / 8)`` bytes -- a 1-bit-per-dimension *binary sketch* (the sign
  bit of each component).

The sketch is what makes the ``numCandidates`` semantics of the search stage
honest: approximate nearest-neighbour candidate selection runs on cheap
Hamming distance over the sketches, and only the surviving candidates get an
exact cosine score against the full float vectors. This mirrors the
ANN-then-score shape of a production vector search index at a scale where a
plain scan would also have worked.
"""

from __future__ import annotations

import math
import struct
from typing import List, Sequence


def sketch_bytes(dim: int) -> int:
    """Number of bytes the binary sketch occupies for a given dimension."""
    return (dim + 7) // 8


def blob_size(dim: int) -> int:
    """Total stored BLOB size for a given dimension."""
    return 4 * dim + sketch_bytes(dim)


def make_sketch(vector: Sequence[float]) -> bytes:
    """1-bit-per-dimension sign sketch of a vector."""
    out = bytearray(sketch_bytes(len(vector)))
    for i, value in enumerate(vector):
        if value > 0.0:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def pack_embedding(vector: Sequence[float]) -> bytes:
    """Pack a float vector and its sketch into one BLOB."""
    return struct.pack(f"<{len(vector)}f", *vector) + make_sketch(vector)


def unpack_vector(blob: bytes, dim: int) -> List[float]:
    """Extract the float vector from a packed BLOB."""
    return list(struct.unpack_from(f"<{dim}f", blob, 0))


def unpack_sketch(blob: bytes, dim: int) -> bytes:
    """Extract the binary sketch from a packed BLOB."""
    return blob[4 * dim : 4 * dim + sketch_bytes(dim)]


def hamming(a: bytes, b: bytes) -> int:
    """Hamming distance between two equal-length bit sketches."""
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).bit_count()


def normalize(vector: Sequence[float]) -> List[float]:
    """L2-normalize a vector (zero vectors pass through unchanged)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return list(vector)
    return [v / norm for v in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def score_from_cosine(similarity: float) -> float:
    """Map cosine similarity to the [0, 1] ``vectorSearchScore`` convention.

    Vector search engines that use cosine similarity conventionally report
    ``score = (1 + cosine) / 2`` so results always land between 0 and 1.
    """
    return (1.0 + similarity) / 2.0
