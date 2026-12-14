from __future__ import annotations

import hashlib
import http.client
import json
import math
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tree import Node

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
MODEL = "typesafe/jev-1.13"
TYPESAFE_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
TYPESAFE_MODEL = "jev-latest"  # unpinned alias; the resolved version is in each response
RETRY_DELAYS = (1, 2, 4)  # seconds between attempts for 429/5xx/network errors
USER_AGENT = "jev-decisionrag-prototype/0.1"
USD_PER_INPUT_TOKEN = 0.042e-6  # estimate used when a response reports no usage.cost
CHOICE_KEY = "most_relevant"
MAX_CHOICE_OPTIONS = 255
CHOICE_SUM_TOLERANCE = 1e-3  # allow rounded probabilities without repairing bad answers
BINARY_RULE = ("Present: the candidate is actually present in or relevant to the query. "
               "Absent/negated: it is absent, only mentioned negated, or unrelated.")

Transport = Callable[[dict], dict]


class JevError(RuntimeError):
    pass


@dataclass(frozen=True)
class Provider:
    name: str
    env_key: str
    endpoint: str
    model: str


# In order of preference: the first provider whose key is set is used.
PROVIDERS = (
    Provider("typesafe", "TYPESAFE_API_KEY", TYPESAFE_ENDPOINT, TYPESAFE_MODEL),
    Provider("openrouter", "OPENROUTER_API_KEY", ENDPOINT, MODEL),
)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _state(query: str, candidates: Sequence[Node]) -> dict:
    lines = "\n".join(f"{i}. {n.description}" for i, n in enumerate(candidates, 1))
    return {"query": query, "candidates": lines}


def _binary_question(question: str, index: int) -> dict:
    return {"type": "noul", "instructions": question.format(n=index),
            "criteria": {"true": "Present", "false": "Absent/negated"}}


def build_binary_request(query: str, candidates: Sequence[Node], question: str) -> dict:
    # Keep the full rule and all candidate text in shared state, once per request.
    questions = {f"c{i}": _binary_question(question, i)
                 for i in range(1, len(candidates) + 1)}
    state = {**_state(query, candidates), "rule": BINARY_RULE}
    return {"state": state, "questions": questions}


def _json_bytes(value) -> int:
    # Match HttpTransport's UTF-8 serialization, including JSON escaping.
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def build_choice_request(query: str, candidates: Sequence[Node], question: str) -> dict:
    """Put passages in shared state once; options refer to their numbered entries."""
    if not 2 <= len(candidates) <= MAX_CHOICE_OPTIONS:
        raise JevError(f"choice requires 2–{MAX_CHOICE_OPTIONS} candidates")
    if len({n.id for n in candidates}) != len(candidates):
        raise JevError("choice candidate ids must be unique")
    return {
        "state": _state(query, candidates),
        "questions": {CHOICE_KEY: {"type": "choice", "instructions": question,
                                   "criteria": {n.id: f"Candidate {i} in state.candidates"
                                                for i, n in enumerate(candidates, 1)}}},
    }


def _check(response: dict) -> dict:
    if isinstance(response, dict) and response.get("error"):
        err = response["error"]
        if isinstance(err, dict):
            raise JevError(f"{err.get('code')}: {err.get('message')}")
        raise JevError(str(err))
    return response


def _answer(response: dict, key: str, qtype: str) -> dict:
    _check(response)
    answers = (response.get("answers") if isinstance(response, dict) else None) or {}
    if not isinstance(answers, dict) or key not in answers:
        raise JevError(f"response is missing answer {key!r}")
    ans = answers[key]
    if not isinstance(ans, dict):
        raise JevError(f"answer {key!r} is not an object: {ans!r}")
    if ans.get("type") != qtype:
        raise JevError(f"answer {key!r} has type {ans.get('type')!r}, expected {qtype!r}")
    return ans


def _prob(value, what: str) -> float:
    if not _is_number(value) or not 0.0 <= value <= 1.0:
        raise JevError(f"{what} is not a probability: {value!r}")
    return float(value)


def _noul(response: dict, key: str) -> float:
    return _prob(_answer(response, key, "noul").get("noul"), f"answer {key!r} noul")


def _probabilities(response: dict, key: str) -> dict:
    probs = _answer(response, key, "choice").get("probabilities")
    if not isinstance(probs, dict):
        raise JevError(f"answer {key!r} has no probabilities map: {probs!r}")
    return probs


def parse_binary(response: dict, candidates: Sequence[Node]) -> dict[str, float]:
    return {n.id: _noul(response, f"c{i}") for i, n in enumerate(candidates, 1)}


def _choice_distribution(response: dict, key: str, options: Sequence[str]) -> dict[str, float]:
    probs = _probabilities(response, key)
    if set(probs) - set(options):
        raise JevError(f"answer {key!r} includes unknown choice options")
    values = {opt: _prob(probs.get(opt, 0.0), f"probability of {opt!r}") for opt in options}
    total = math.fsum(values.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=CHOICE_SUM_TOLERANCE):
        raise JevError(f"answer {key!r} choice probabilities must sum to 1 (got {total})")
    return values


def parse_choice(response: dict, candidates: Sequence[Node]) -> dict[str, float]:
    return _choice_distribution(response, CHOICE_KEY, [n.id for n in candidates])


def validate_response(body: dict, response: dict) -> None:
    """Raise JevError unless `response` answers every question in `body` well-formed."""
    _check(response)
    for key, q in (body.get("questions") or {}).items():
        if q.get("type") == "noul":
            _noul(response, key)
        elif q.get("type") == "choice":
            _choice_distribution(response, key, list(q["criteria"]))


class HttpTransport:
    def __init__(self, api_key: str, timeout: float = 60,
                 endpoint: str = ENDPOINT):
        self.endpoint = endpoint
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json",
                         "User-Agent": USER_AGENT}

    def __repr__(self) -> str:  # never expose the key
        return f"HttpTransport(endpoint={self.endpoint!r})"

    def _send_once(self, data: bytes) -> tuple[int, bytes]:
        req = urllib.request.Request(self.endpoint, data=data, method="POST",
                                     headers=self._headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def __call__(self, body: dict) -> dict:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        for attempt in range(len(RETRY_DELAYS) + 1):
            last = attempt == len(RETRY_DELAYS)
            try:
                status, raw = self._send_once(data)
            except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, resets
                if last:
                    raise JevError(f"network error: {getattr(e, 'reason', None) or e!r}") from e
            else:
                if status == 200:
                    try:
                        return json.loads(raw.decode("utf-8"))
                    except ValueError as e:
                        raise JevError(f"invalid JSON in 200 response: {raw[:200]!r}") from e
                if last or not (status == 429 or status >= 500):
                    raise JevError(f"{status}: {_message(raw)}")
            time.sleep(RETRY_DELAYS[attempt])


def _message(raw: bytes) -> str:
    try:
        err = json.loads(raw.decode("utf-8")).get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    except (ValueError, AttributeError):
        pass
    return raw.decode("utf-8", "replace")[:200]


class CachedTransport:
    """Caches responses on disk; only responses that pass `validate` are stored."""

    def __init__(self, inner: Transport, cache_dir: Path,
                 validate: Callable[[dict, dict], None] = validate_response):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.validate = validate
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def __call__(self, body: dict) -> dict:
        key = hashlib.sha256(
            json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        try:
            cached = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            pass
        else:
            try:
                response = json.loads(cached)
                self.validate(body, response)
            except (ValueError, JevError):
                pass  # a legacy or corrupt entry must not bypass response validation
            else:
                with self._lock:
                    self.hits += 1
                return response
        with self._lock:
            self.misses += 1
        response = self.inner(body)
        try:
            self.validate(body, response)
        except JevError:
            return response  # not cached; the caller's parse raises
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return response


def _cost_of(response: dict) -> tuple[float, bool]:
    """(USD, estimated?): the reported usage.cost, else an estimate from input tokens."""
    usage = response.get("usage") or {}
    if _is_number(usage.get("cost")):
        return float(usage["cost"]), False
    tokens = usage.get("input_tokens")
    return (tokens * USD_PER_INPUT_TOKEN if _is_number(tokens) else 0.0), True


class JevJudge:
    """Judge over the Jev decision model. `requests` counts requests sent, cache hits included."""

    def __init__(self, transport: Transport, model: str = MODEL,
                 max_per_request: int = 50, max_workers: int = 8,
                 provider: str = "", rescore_top: int = 0,
                 max_request_bytes: int | None = None):
        if max_per_request < 1 or max_workers < 1:
            raise ValueError("request size and worker count must be positive")
        if rescore_top < 0 or rescore_top > max_per_request or rescore_top == 1:
            raise ValueError("rescore_top must be 0 or between 2 and max_per_request")
        if max_request_bytes is not None and max_request_bytes < 1:
            raise ValueError("max_request_bytes must be positive")
        self.max_request_bytes = max_request_bytes
        self.rescore_top = rescore_top
        self.provider = provider
        self.transport = transport
        self.model = model
        self.max_per_request = max_per_request
        self.max_workers = max_workers
        self.requests = 0
        self.cost_usd = 0.0
        self.cost_estimated = False
        self.models_seen: set[str] = set()
        self._lock = threading.Lock()

    def fork(self) -> JevJudge:
        """A judge with the same transport and settings and fresh usage counters.

        Give each concurrent unit of work its own fork, then `absorb` it, so per-unit
        costs stay exact while totals match a sequential run."""
        return JevJudge(self.transport, model=self.model, max_per_request=self.max_per_request,
                        max_workers=self.max_workers, provider=self.provider,
                        rescore_top=self.rescore_top, max_request_bytes=self.max_request_bytes)

    def absorb(self, other: JevJudge) -> None:
        with self._lock:
            self.requests += other.requests
            self.cost_usd += other.cost_usd
            self.cost_estimated |= other.cost_estimated
            self.models_seen |= other.models_seen

    def binary(self, query: str, candidates: Sequence[Node], question: str) -> dict[str, float]:
        candidates = list(candidates)
        build = lambda chunk: build_binary_request(query, chunk, question)
        chunks = self._binary_chunks(query, candidates, question)
        scores = self._run(candidates, build, parse_binary, chunks=chunks)
        if self.rescore_top and len(chunks) > 1:
            # Stable ties preserve corpus order, independent of worker completion order.
            short = sorted(candidates, key=lambda n: -scores[n.id])[:self.rescore_top]
            scores.update(self._run(short, build, parse_binary, chunks=[short]))
        return scores

    def _binary_chunks(self, query, candidates, question):
        if self.max_request_bytes is None:
            return [candidates[i:i + self.max_per_request]
                    for i in range(0, len(candidates), self.max_per_request)]
        base = _json_bytes({"model": self.model, **build_binary_request(query, [], question)})
        chunks, chunk, used = [], [], base

        def addition(node, index):
            # Remove the outer quotes/braces already present in the empty body.
            state_text = _json_bytes(f"{index}. {node.description}") - 2
            question_text = _json_bytes({f"c{index}": _binary_question(question, index)}) - 2
            # Between candidates: escaped newline in state plus comma+space in questions.
            return state_text + question_text + (4 if index > 1 else 0)

        for node in candidates:
            index = len(chunk) + 1
            extra = addition(node, index)
            if chunk and (index > self.max_per_request or used + extra > self.max_request_bytes):
                chunks.append(chunk)
                chunk, used = [], base
                extra = addition(node, 1)
            if used + extra > self.max_request_bytes:
                raise JevError(f"candidate {node.id!r} exceeds max_request_bytes="
                               f"{self.max_request_bytes}; shorten its description or increase the budget")
            chunk.append(node)
            used += extra
        if chunk:
            chunks.append(chunk)
        return chunks

    def choice(self, query: str, candidates: Sequence[Node], question: str) -> dict[str, float]:
        # One request, never split: probabilities are only comparable within one choice.
        candidates = list(candidates)
        if len(candidates) == 1:
            return {candidates[0].id: 1.0}
        return self._run(candidates, lambda chunk: build_choice_request(query, chunk, question),
                         parse_choice, size=max(len(candidates), 1))

    def _run(self, candidates, build, parse, size: int | None = None,
             *, chunks=None) -> dict[str, float]:
        candidates = list(candidates)
        if not candidates:
            return {}
        size = size or self.max_per_request
        if chunks is None:
            chunks = [candidates[i:i + size] for i in range(0, len(candidates), size)]
        jobs = [(chunk, {"model": self.model, **build(chunk)}) for chunk in chunks]
        # Preflight all bodies before any network calls. Choice/rescore stay unsplit.
        if self.max_request_bytes is not None:
            for _, body in jobs:
                if _json_bytes(body) > self.max_request_bytes:
                    raise JevError(f"shared request exceeds max_request_bytes={self.max_request_bytes}; "
                                   "reduce the choice/rescore shortlist or increase the budget")

        def one(job):
            chunk, body = job
            response = self.transport(body)
            resp = response if isinstance(response, dict) else {}
            cost, estimated = _cost_of(resp)
            with self._lock:
                self.requests += 1
                self.cost_usd += cost
                self.cost_estimated |= estimated
                if isinstance(resp.get("model"), str):
                    self.models_seen.add(resp["model"])
            return parse(response, chunk)

        if len(chunks) == 1:
            parts = [one(jobs[0])]
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                parts = list(pool.map(one, jobs))
        merged: dict[str, float] = {}
        for p in parts:
            merged.update(p)
        return merged
