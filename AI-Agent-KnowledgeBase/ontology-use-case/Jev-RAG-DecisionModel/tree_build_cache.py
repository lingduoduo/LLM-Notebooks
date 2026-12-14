"""Content-addressed reuse for offline tree builds; clustering still runs afresh."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

CACHE_VERSION = 1  # bump if embedding preprocessing or cache semantics change


def validate_vectors(vectors, count: int) -> list[list[float]]:
    if not isinstance(vectors, (list, tuple)) or len(vectors) != count:
        raise ValueError("embedder must return one vector per input text")
    dimension = None
    result = []
    for vector in vectors:
        if not isinstance(vector, (list, tuple)) or not vector:
            raise ValueError("embedding vectors must be nonempty")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in vector):
            raise ValueError("embedding vectors must contain finite numbers")
        dimension = len(vector) if dimension is None else dimension
        if len(vector) != dimension:
            raise ValueError("embedding vector dimensions must match")
        result.append([float(x) for x in vector])
    return result


class TreeBuildCache:
    def __init__(self, directory: Path, *, embed_model: str, describe_model: str,
                 describe_prompt: str):
        self.directory = Path(directory)
        self.embed_model = embed_model
        self.describe_model = describe_model
        self.describe_prompt = describe_prompt
        self.stats = {"embedding_hits": 0, "embedding_misses": 0,
                      "description_hits": 0, "description_misses": 0}

    def _path(self, kind: str, identity) -> Path:
        key = hashlib.sha256(json.dumps([CACHE_VERSION, identity], sort_keys=True,
                                       ensure_ascii=False).encode("utf-8")).hexdigest()
        return self.directory / kind / f"{key}.json"

    def _read(self, path: Path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
            return None
        return data.get("value")

    def _write(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=path.stem + ".", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"version": CACHE_VERSION, "value": value}, stream, ensure_ascii=False)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def embed(self, texts: list[str], inner) -> list[list[float]]:
        unique = list(dict.fromkeys(texts))
        vectors, missing = {}, []
        for text in unique:
            value = self._read(self._path("embeddings", [self.embed_model, text]))
            try:
                vector = validate_vectors([value], 1)[0]
            except ValueError:
                missing.append(text)
                self.stats["embedding_misses"] += 1
            else:
                vectors[text] = vector
                self.stats["embedding_hits"] += 1
        fresh = validate_vectors(inner(missing), len(missing)) if missing else []
        vectors.update(zip(missing, fresh))
        # Check the entire batch before persisting any fresh results.
        result = validate_vectors([vectors[text] for text in texts], len(texts))
        for text in missing:
            self._write(self._path("embeddings", [self.embed_model, text]), vectors[text])
        return result

    def describe(self, examples: list[str], members: list[str], inner) -> str:
        # Full membership matters even if the limited prompt examples stay unchanged.
        path = self._path("descriptions", [self.describe_model, self.describe_prompt,
                                           examples, sorted(members)])
        value = self._read(path)
        if isinstance(value, str) and value.strip():
            self.stats["description_hits"] += 1
            return value
        self.stats["description_misses"] += 1
        value = inner(examples)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("empty description")
        self._write(path, value)
        return value
