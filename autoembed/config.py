"""Configuration: environment variables, .env loading, offline defaults.

Everything runs fully offline by default. The only reason to touch this file
or the environment is to swap the deterministic local embedder for a hosted
embedding model (see ``autoembed/embedders.py``).

Recognized environment variables (all optional):

======================  =====================================================
AUTOEMBED_DB_PATH       Path of the SQLite database file
                        (default: ``sample_mflix.db``)
AUTOEMBED_MODEL         Embedding model name used by the demo when creating
                        the index (default: ``local-hash-256``). Accepts the
                        hosted model names ``voyage-3-large``, ``voyage-3.5``
                        and ``voyage-3.5-lite`` as a swap-in point.
VOYAGE_API_KEY          Placeholder for a hosted embedding API key. Only read
                        if you opt into a ``voyage-*`` model. Never required
                        for the offline demo.
======================  =====================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_DB_PATH = "sample_mflix.db"
DEFAULT_MODEL = "local-hash-256"


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings."""

    db_path: str
    model: str
    voyage_api_key: str | None

    @property
    def offline(self) -> bool:
        """True when the configured model needs no network access."""
        return self.model.startswith("local-")


def _load_env_file(path: str = ".env") -> None:
    """Tiny .env loader (no third-party dependency).

    Lines of the form ``KEY=VALUE`` are exported unless the variable is
    already set in the process environment. Comments and blank lines are
    ignored. Values may be quoted.
    """
    if not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'\"")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        # A broken .env file must never take the demo down.
        pass


def load_settings(env_file: str = ".env") -> Settings:
    """Load settings from the environment (with optional .env file)."""
    _load_env_file(env_file)
    return Settings(
        db_path=os.environ.get("AUTOEMBED_DB_PATH", DEFAULT_DB_PATH),
        model=os.environ.get("AUTOEMBED_MODEL", DEFAULT_MODEL),
        voyage_api_key=os.environ.get("VOYAGE_API_KEY") or None,
    )
