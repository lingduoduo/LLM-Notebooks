"""Shared helpers for the SonicJev notebooks.

The notebooks study the scripts in ``upstream/scripts`` (a pinned copy of
https://github.com/orca-zhang/SonicJev). This module keeps the plumbing out of
the notebooks: run-mode detection, locating model files, starting
``llama-server`` and an offline stand-in client.

Run modes (env ``SONICJEV_RUN_MODE``):
  * ``offline`` - never touch a model; ``OfflineSonicJevClient`` returns
    deterministic pseudo-embeddings so every code path still executes.
  * ``live``    - require ``llama-server`` plus a GGUF and ``tool-route.json``;
    fail loudly when they are missing.
  * ``auto``    - (default) ``live`` when both are available, else ``offline``.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
UPSTREAM_REPO = "https://github.com/orca-zhang/SonicJev"
UPSTREAM_COMMIT = "f96ba4599086e0cc49c380471ed2068ee7f2f1612a84c02e72784e4c1d1d32ae"
EVAL_JSON = UPSTREAM / "eval" / "eval.json"

for _p in (UPSTREAM / "sdk" / "python", UPSTREAM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sonicjev import SonicJevClient  # noqa: E402  (vendored SDK)

# Quantization each published checkpoint ships as (README table 1 / eval_10_benchmarks.PRIMARY_QUANT).
PRIMARY_QUANT = {"0.8B": "IQ3_XS", "2B": "IQ4_XS", "4B": "IQ4_XS", "9B": "IQ3_XS", "27B": "IQ2_XS"}


# --------------------------------------------------------------------------- run mode
@dataclass
class RunConfig:
    mode: str  # "live" | "offline"
    reason: str
    llama_server: Path | None = None
    gguf: Path | None = None
    readout: Path | None = None

    def __str__(self) -> str:
        parts = [f"mode={self.mode}", f"reason={self.reason}"]
        if self.mode == "live":
            parts += [f"llama_server={self.llama_server}", f"gguf={self.gguf}", f"readout={self.readout}"]
        return " | ".join(parts)


def find_llama_server() -> Path | None:
    env = os.environ.get("LLAMA_SERVER")
    if env and Path(env).is_file():
        return Path(env)
    found = shutil.which("llama-server")
    return Path(found) if found else None


def resolve_model(size: str | None = None, download: bool | None = None) -> tuple[Path | None, Path | None, str]:
    """Find (gguf, tool-route.json) for a checkpoint.

    Order: ``SONICJEV_GGUF`` + ``SONICJEV_READOUT`` env vars, then the Hugging Face
    repo ``orca-zhang/SonicJev-<size>`` (only when ``SONICJEV_DOWNLOAD=1`` or
    ``download=True``, because the files are 0.4-10 GiB).
    """
    g, r = os.environ.get("SONICJEV_GGUF"), os.environ.get("SONICJEV_READOUT")
    if g and r and Path(g).is_file() and Path(r).is_file():
        return Path(g), Path(r), "env SONICJEV_GGUF/SONICJEV_READOUT"
    size = size or os.environ.get("SONICJEV_SIZE", "0.8B")
    if download is None:
        download = os.environ.get("SONICJEV_DOWNLOAD") == "1"
    if not download:
        return None, None, "no local GGUF (set SONICJEV_GGUF/SONICJEV_READOUT or SONICJEV_DOWNLOAD=1)"
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = f"orca-zhang/SonicJev-{size}"
    ggufs = [f for f in list_repo_files(repo) if f.endswith(".gguf") and "mmproj" not in f.lower()]
    pref = PRIMARY_QUANT.get(size, "")
    name = next((f for f in ggufs if pref and pref in f), ggufs[-1])
    return Path(hf_hub_download(repo, name)), Path(hf_hub_download(repo, "tool-route.json")), f"hf://{repo}/{name}"


def detect_run_mode(size: str | None = None) -> RunConfig:
    want = os.environ.get("SONICJEV_RUN_MODE", "auto").lower()
    if want not in ("auto", "live", "offline"):
        raise ValueError(f"SONICJEV_RUN_MODE must be auto|live|offline, got {want!r}")
    if want == "offline":
        return RunConfig("offline", "SONICJEV_RUN_MODE=offline")
    server = find_llama_server()
    gguf, readout, why = resolve_model(size)
    if server and gguf and readout:
        return RunConfig("live", why, server, gguf, readout)
    missing = []
    if not server:
        missing.append("llama-server not on PATH (or LLAMA_SERVER)")
    if not gguf:
        missing.append(why)
    if want == "live":
        raise RuntimeError("SONICJEV_RUN_MODE=live but " + "; ".join(missing))
    return RunConfig("offline", "auto fallback: " + "; ".join(missing))


# --------------------------------------------------------------------------- llama-server
def wait_server(url: str, timeout: float = 60.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"llama-server at {url} did not become ready within {timeout:.0f}s")


@contextlib.contextmanager
def llama_server(gguf: Path, server: Path, port: int = 9931, ctx: int = 4096,
                 mmproj: Path | None = None, ngl: int = 99) -> Iterator[str]:
    """Start llama-server in embedding mode (last-token pooling, no normalization), as every script does."""
    cmd = [str(server), "-m", str(gguf), "--embedding", "--pooling", "last", "--embd-normalize", "-1",
           "-ngl", str(ngl), "--port", str(port), "-c", str(ctx)]
    if mmproj is not None:
        cmd += ["--mmproj", str(mmproj)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        wait_server(url, 90.0)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


# --------------------------------------------------------------------------- offline stand-in
def write_toy_readout(path: Path, hidden: int = 64, seed: int = 0, temperature: float = 0.5) -> Path:
    """A random 24 x hidden readout in the exact tool-route.json schema."""
    import random

    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(hidden)
    weights = [[rng.gauss(0.0, scale) for _ in range(hidden)] for _ in range(24)]
    path.write_text(json.dumps({
        "version": 1,
        "instructions": "Select the single best option.",
        "temperature": temperature,
        "weights": weights,
    }), encoding="utf-8")
    return path


class OfflineSonicJevClient(SonicJevClient):
    """SonicJevClient whose /embedding call is replaced by a hash-seeded vector.

    Everything else (prompt formatting, readout projection, softmax, >8-way
    tournament, noul/choice/score post-processing) is the vendored SDK code.
    Predictions are NOT meaningful: accuracy from this client is chance-level.
    """

    def __init__(self, readout_path: str | Path, hidden: int = 64) -> None:
        super().__init__(readout_path, server_url="http://offline.invalid")
        self.hidden = hidden
        self.calls = 0
        self.prompts_seen = 0

    def _embed_batch(self, prompts: list[str]) -> list[list[float]]:
        import random

        self.calls += 1
        self.prompts_seen += len(prompts)
        out = []
        for p in prompts:
            seed = int.from_bytes(hashlib.sha256(p.encode("utf-8")).digest()[:8], "little")
            rng = random.Random(seed)
            out.append([rng.gauss(0.0, 1.0) for _ in range(self.hidden)])
        return out


def make_client(cfg: RunConfig, server_url: str | None = None, scratch: Path | None = None) -> SonicJevClient:
    if cfg.mode == "live":
        if server_url is None:
            raise ValueError("live client needs the llama-server URL")
        return SonicJevClient(cfg.readout, server_url=server_url)
    scratch = scratch or (HERE / ".cache")
    scratch.mkdir(parents=True, exist_ok=True)
    return OfflineSonicJevClient(write_toy_readout(scratch / "toy-tool-route.json"))


@contextlib.contextmanager
def client_session(cfg: RunConfig, port: int = 9931, ctx: int = 4096) -> Iterator[SonicJevClient]:
    """Yield a ready client: a live one backed by llama-server, or the offline stand-in."""
    if cfg.mode == "live":
        with llama_server(cfg.gguf, cfg.llama_server, port=port, ctx=ctx) as url:
            yield make_client(cfg, server_url=url)
    else:
        yield make_client(cfg)


# --------------------------------------------------------------------------- data helpers
DEFAULT_TOOL_LABELS = {
    "workflow:compare-quotes": "Compare quotes or prices by item/part number",
    "workflow:table-analysis": "Analyze, group, or summarize CSV/table data",
    "workflow:local-search": "Search existing local library/archive documents",
    "workflow:multi-source-research": "Cross-check web sources and attachments",
    "workflow:research": "Deeply read, extract, or analyze an attached document",
    "workflow:draft": "Draft, rewrite, or polish a document, email, or reply",
    "needs_attachments": "Required file or attachment is missing",
    "clarify": "Request is ambiguous and needs user clarification",
    "generic": "General conversation or standalone knowledge question",
}


def load_eval_cases() -> list[dict[str, Any]]:
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


def case_to_state_and_labels(case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Same mapping as upstream bench_head_to_head.case_to_state_and_labels."""
    conv: list[dict[str, Any]] = [] if not case.get("previous") else [{"role": "user", "content": case["previous"]}]
    if case.get("attachments"):
        conv.append({"role": "attachments", "items": case["attachments"]})
    state = {"prompt": case["prompt"], "app": "mocon", "today": "2026-12-15", "tools": "default", "conversation": conv}
    labels = dict(case["labels"]) if case.get("labels") else dict(DEFAULT_TOOL_LABELS)
    return state, labels


def md_table(rows: list[dict[str, Any]], cols: list[str] | None = None) -> str:
    if not rows:
        return "(empty)"
    cols = cols or list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
