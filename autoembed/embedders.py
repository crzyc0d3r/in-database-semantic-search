"""Embedding models.

The index definition names a *model* (exactly like an automated-embedding
vector index does), and everything else in the system resolves that name
through :func:`get_model`. That makes the embedder the single swap-in point:

* ``local-hash-256`` / ``local-hash-512`` -- the default. A deterministic,
  dependency-free, fully offline embedder built on signed feature hashing of
  words, word bigrams, character trigrams, and a small curated synonym-group
  lexicon. It is a stand-in that captures lexical and light semantic
  similarity well enough to demo the architecture; it is *not* a neural
  embedding model.

* ``voyage-3-large`` / ``voyage-3.5`` / ``voyage-3.5-lite`` -- the hosted
  Voyage AI models that the upstream automated-embedding feature uses. This
  client is provided as the documented swap-in point; it only activates when
  ``VOYAGE_API_KEY`` is set and is never touched by the offline demo.

To plug in any other model (for example a sentence-transformers model),
subclass :class:`EmbeddingModel` and register it in :data:`MODEL_REGISTRY`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from typing import Dict, List

from autoembed.vectors import normalize

# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------


class EmbeddingModel:
    """Minimal embedding-model interface: a name, a dimension, and embed()."""

    name: str = "base"
    dimensions: int = 0

    def embed(self, text: str) -> List[float]:
        """Return an L2-normalized embedding for ``text``."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Local deterministic embedder (offline default)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9']+")

_STOPWORDS = frozenset(
    """a an the of to in on for and or but with by at from as is are was were be
    been being that this these those it its his her him she he they them their
    who whose whom which what when where while after before into over under out
    up down off about against between through during not no nor so than then
    there here s t d ll re ve""".split()
)

# Curated synonym groups. Tokens in the same group share a hashed feature, so
# two texts that use different words for the same concept still overlap in
# embedding space. This is what lets the demo return results whose plots share
# none of the exact words with the query -- the article's core payoff -- while
# staying deterministic and offline.
_SYNONYM_GROUPS: List[List[str]] = [
    ["robot", "robots", "android", "androids", "machine", "machines",
     "automaton", "cyborg", "cyborgs", "ai", "humanoid", "droid", "droids"],
    ["human", "humans", "humanity", "mankind", "people", "person"],
    ["fight", "fights", "fighting", "battle", "battles", "battling", "war",
     "combat", "struggle", "struggles", "clash", "resistance", "uprising"],
    ["survive", "survival", "surviving", "survivor", "survivors", "endure",
     "alive"],
    ["space", "cosmos", "galaxy", "interstellar", "orbit", "orbital",
     "spacecraft", "shuttle", "wormhole"],
    ["astronaut", "astronauts", "cosmonaut", "cosmonauts", "crew"],
    ["stranded", "marooned", "stuck", "left", "trapped", "abandoned",
     "castaway"],
    ["ship", "boat", "boats", "vessel", "liner", "freighter"],
    ["sea", "ocean", "oceans", "maritime", "underwater", "waves"],
    ["love", "loves", "romance", "romantic", "affection", "beloved"],
    ["thief", "thieves", "heist", "heists", "robbery", "robbers", "rob",
     "burglar", "burglars", "steal", "steals", "stealing", "stolen", "con",
     "grifter", "grifters", "loot"],
    ["detective", "detectives", "investigator", "sleuth", "investigation",
     "investigate", "clues"],
    ["murder", "murders", "murdered", "killing", "killer", "homicide",
     "assassin", "assassination"],
    ["ghost", "ghosts", "spirit", "spirits", "haunted", "haunting",
     "paranormal", "supernatural"],
    ["dinosaur", "dinosaurs", "prehistoric"],
    ["king", "queen", "empress", "throne", "crown", "royal", "kingdom",
     "monarch"],
    ["magic", "magical", "wizard", "wizards", "sorcerer", "witch", "spell",
     "spells", "enchanted"],
    ["dream", "dreams", "dreaming", "subconscious", "sleeping"],
    ["memory", "memories", "recall", "amnesia", "forget", "forgetting",
     "remember"],
    ["police", "cop", "cops", "officer", "sheriff", "chief"],
    ["child", "children", "kid", "kids", "boy", "girl", "orphan", "orphaned"],
    ["friend", "friends", "friendship", "companion", "companions", "buddy"],
    ["journey", "voyage", "quest", "expedition", "adventure", "odyssey",
     "trek"],
    ["scientist", "scientists", "science", "researcher", "physicist",
     "engineer", "engineers", "programmer", "hacker", "botanist"],
    ["alien", "aliens", "extraterrestrial", "creature", "creatures",
     "monster", "monsters"],
    ["boxer", "boxing", "heavyweight", "prizefighter"],
    ["underdog", "improbable", "unlikely", "longshot"],
    ["team", "squad", "club"],
    ["soldier", "soldiers", "troops", "paratrooper", "infantry", "army"],
    ["treasure", "hoard", "gold", "riches", "jewel", "jewels", "fortune"],
    ["dragon", "dragons", "wyrm"],
    ["escape", "escapes", "escaped", "flee", "getaway", "breakout"],
    ["doomed", "sinking", "disaster", "catastrophe", "wreck"],
    ["home", "homeward", "return", "returning"],
    ["computer", "computers", "simulation", "simulated", "virtual",
     "artificial", "intelligent", "intelligence"],
]

_SYNONYM_INDEX: Dict[str, int] = {}
for _gid, _group in enumerate(_SYNONYM_GROUPS):
    for _token in _group:
        _SYNONYM_INDEX[_token] = _gid


def _normalize_token(token: str) -> str:
    """Fold possessives so ``humanity's`` matches ``humanity``."""
    if token.endswith("'s"):
        token = token[:-2]
    return token.strip("'")


def _hash64(feature: str) -> int:
    """Stable 64-bit hash of a feature string (independent of PYTHONHASHSEED)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


class LocalHashEmbedder(EmbeddingModel):
    """Deterministic signed-feature-hashing embedder. Zero dependencies.

    Feature families (each hashed into ``dimensions`` signed buckets):

    ==================  ======  ==============================================
    family              weight  purpose
    ==================  ======  ==============================================
    word unigram        1.00    exact word overlap
    synonym group       1.80    cross-vocabulary (semantic-ish) overlap;
                                deliberately the strongest family, since it
                                is what makes different words for the same
                                concept land near each other
    word bigram         0.30    local phrase structure
    char trigram        ~0.20   fuzzy morphology / typo tolerance (scaled by
                                1/sqrt(#trigrams) per word)
    ==================  ======  ==============================================

    The final vector is L2-normalized, and hashing uses BLAKE2b, so the same
    text always produces the same vector on any machine.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.name = f"local-hash-{dimensions}"
        self.dimensions = dimensions

    # -- feature extraction -------------------------------------------------

    def _tokens(self, text: str) -> List[str]:
        raw = _TOKEN_RE.findall(text.lower())
        tokens = []
        for token in raw:
            token = _normalize_token(token)
            if token and token not in _STOPWORDS:
                tokens.append(token)
        return tokens

    def _features(self, text: str) -> Dict[str, float]:
        tokens = self._tokens(text)
        counts: Dict[str, float] = {}

        def bump(feature: str, weight: float) -> None:
            counts[feature] = counts.get(feature, 0.0) + weight

        for token in tokens:
            bump(f"w:{token}", 1.0)
            group = _SYNONYM_INDEX.get(token)
            if group is not None:
                bump(f"g:{group}", 1.8)
            trigrams = [f"#{token}#"[i : i + 3] for i in range(len(token))]
            if trigrams:
                tri_weight = 0.2 / math.sqrt(len(trigrams))
                for tri in trigrams:
                    bump(f"c:{tri}", tri_weight)

        for first, second in zip(tokens, tokens[1:]):
            bump(f"b:{first}_{second}", 0.3)

        return counts

    # -- embedding ----------------------------------------------------------

    def embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        for feature, weight in self._features(text or "").items():
            if feature.startswith("g:"):
                # Synonym groups are the semantic backbone: give each its own
                # dedicated dimension (there are far fewer groups than
                # dimensions) with a positive sign, so cross-vocabulary
                # overlap always adds signal and groups never collide with
                # each other.
                index = int(feature[2:]) % self.dimensions
                sign = 1.0
            else:
                h = _hash64(feature)
                index = (h >> 1) % self.dimensions
                sign = 1.0 if h & 1 else -1.0
            vector[index] += sign * weight
        return normalize(vector)


# ---------------------------------------------------------------------------
# Hosted-model swap-in point (Voyage AI)
# ---------------------------------------------------------------------------


class VoyageAIEmbedder(EmbeddingModel):
    """Client for the hosted Voyage AI embedding models.

    The upstream automated-embedding feature runs these models server-side;
    here they are the documented swap-in point for real semantic embeddings.
    Requires ``VOYAGE_API_KEY`` in the environment. The offline demo never
    instantiates a network call -- this class only reaches the wire if you
    explicitly select a ``voyage-*`` model.
    """

    API_URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, name: str, dimensions: int = 1024) -> None:
        self.name = name
        self.dimensions = dimensions

    def embed(self, text: str) -> List[float]:
        api_key = os.environ.get("VOYAGE_API_KEY")
        if not api_key:
            raise RuntimeError(
                f"Model '{self.name}' is a hosted Voyage AI model and needs "
                "VOYAGE_API_KEY to be set. For a fully offline run, use the "
                "default model 'local-hash-256' instead "
                "(AUTOEMBED_MODEL=local-hash-256)."
            )
        payload = json.dumps({"model": self.name, "input": [text or " "]}).encode("utf-8")
        request = urllib.request.Request(
            self.API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        vector = data["data"][0]["embedding"]
        self.dimensions = len(vector)
        return normalize(vector)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY: Dict[str, EmbeddingModel] = {}


def _register(model: EmbeddingModel) -> None:
    MODEL_REGISTRY[model.name] = model


_register(LocalHashEmbedder(256))
_register(LocalHashEmbedder(512))
_register(VoyageAIEmbedder("voyage-3-large"))
_register(VoyageAIEmbedder("voyage-3.5"))
_register(VoyageAIEmbedder("voyage-3.5-lite"))


def get_model(name: str) -> EmbeddingModel:
    """Resolve a model name from an index definition to an embedder."""
    try:
        return MODEL_REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(
            f"Unknown embedding model '{name}'. Known models: {known}"
        ) from None
