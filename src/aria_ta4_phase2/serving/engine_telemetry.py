"""Serving-engine telemetry: raw Prometheus snapshots, plus a few headline counters.

This is **extra data**. Every Phase 1 metric still comes from the recording
proxy; nothing here changes a Phase 1 field.

When the run config sets ``engine_metrics_url`` (e.g. ``http://host:8000/metrics``),
the runner snapshots the serving engine's Prometheus metrics before and after
each runner session (the Run and each resume), and every
``engine_metrics_interval_s`` seconds in between if set. Each snapshot is saved
raw in ``<run_dir>/engine-metrics/`` and indexed in ``snapshots.jsonl``. A failed
scrape is logged in the index and never fails the Run.

Reading the snapshots goes through a **serving-engine telemetry adapter**,
chosen by the run config's ``engine`` name. An adapter knows the engine's
metric names and how it reports its context length; the runner only calls
:func:`adapter_for`. To support another engine (e.g. SGLang, whose metric names
differ), define an :class:`EngineTelemetryAdapter` and :func:`register_adapter`
it: the runner needs no change. With no adapter for the engine, raw snapshots
are still saved, but no headline values or context length are extracted.

The headline values are engine-wide: the engine also counts requests from any
other client, and from Task attempts a resume later superseded.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
from typing import Any, Callable, Iterable, Mapping, Optional
import urllib.request

SNAPSHOT_DIR = "engine-metrics"
SNAPSHOT_INDEX = "snapshots.jsonl"
SCRAPE_TIMEOUT_S = 10.0
NOTE = ("Extra data: raw serving-engine Prometheus snapshots and a few headline values read from them. "
        "Engine-wide (includes any other client's requests and superseded Task attempts); the Phase 1 "
        "metrics come from the recording proxy, not from here.")

Fetch = Callable[[str, float], str]


def http_get(url: str, timeout: float = SCRAPE_TIMEOUT_S) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


# --- Prometheus text format -------------------------------------------------

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?\s*$")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> list[tuple[str, dict[str, str], float]]:
    """Samples ``(name, labels, value)`` of a Prometheus text exposition; unparsable lines are skipped."""
    samples = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        name, labels, value = match.groups()
        try:
            number = float(value)
        except ValueError:
            continue
        samples.append((name, {k: v for k, v in _LABEL.findall(labels or "")}, number))
    return samples


class Snapshot:
    """One parsed scrape. Values of a metric are combined over its label sets (e.g. data-parallel engines)."""

    def __init__(self, text: str):
        self.samples = parse_prometheus(text)
        self.names = {name for name, _, _ in self.samples}

    def values(self, name: str) -> list[float]:
        return [v for n, _, v in self.samples if n == name and not math.isnan(v)]

    def combined(self, name: str, combine: str = "sum") -> Optional[float]:
        values = self.values(name)
        if not values:
            return None
        return max(values) if combine == "max" else sum(values)

    def histogram(self, name: str) -> Optional[dict[str, Any]]:
        """Cumulative bucket counts by ``le``, ``sum`` and ``count``, summed over label sets."""
        if f"{name}_count" not in self.names:
            return None
        buckets: dict[str, float] = {}
        for n, labels, v in self.samples:
            if n == f"{name}_bucket" and "le" in labels:
                buckets[labels["le"]] = buckets.get(labels["le"], 0.0) + v
        return {"buckets": buckets, "sum": self.combined(f"{name}_sum") or 0.0,
                "count": self.combined(f"{name}_count") or 0.0}


# --- adapters ---------------------------------------------------------------

@dataclass(frozen=True)
class Metric:
    """A headline value: the engine's metric names for it (first one present wins) and how to combine series."""
    names: tuple[str, ...]
    combine: str = "sum"  # "sum" or "max" over label sets

    def pick(self, *snapshots: Snapshot) -> Optional[str]:
        for name in self.names:
            if any(name in s.names or f"{name}_count" in s.names for s in snapshots):
                return name
        return None


@dataclass(frozen=True)
class EngineTelemetryAdapter:
    """How to read one serving engine's telemetry. Subclass to change how the context length is found."""
    engine: str
    counters: Mapping[str, Metric] = field(default_factory=dict)  # monotonic: reported as after − before
    histograms: Mapping[str, Metric] = field(default_factory=dict)  # reported as after − before
    gauges: Mapping[str, Metric] = field(default_factory=dict)  # reported as the peak over the session's snapshots

    def context_length(self, llm_base_url: str, model: str, fetch: Fetch = http_get) -> Optional[int]:
        """Engine-reported max model length, from ``GET <llm_base_url>/models`` (``max_model_len``)."""
        try:
            data = json.loads(fetch(llm_base_url.rstrip("/") + "/models", SCRAPE_TIMEOUT_S)).get("data") or []
        except (OSError, ValueError, AttributeError):
            return None
        entries = [m for m in data if isinstance(m, dict)]
        chosen = next((m for m in entries if m.get("id") == model), entries[0] if entries else None)
        value = (chosen or {}).get("max_model_len")
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    context_length_source = "GET <llm_base_url>/models: max_model_len of the served model"

    def session_headline(self, snapshots: list[Snapshot]) -> dict[str, Any]:
        """Headline values of one runner session, from its snapshots in order (first = start, last = end)."""
        first, last = snapshots[0], snapshots[-1]
        counters, histograms, gauges, names = {}, {}, {}, {}
        resets = []
        for key, metric in self.counters.items():
            name = metric.pick(first, last)
            names[key] = name
            start = first.combined(name, metric.combine) if name else None
            end = last.combined(name, metric.combine) if name else None
            if start is None or end is None:
                counters[key] = None
            elif end < start:  # the engine restarted during the session
                counters[key] = None
                resets.append(key)
            else:
                counters[key] = end - start
        for key, metric in self.histograms.items():
            name = metric.pick(first, last)
            names[key] = name
            start = first.histogram(name) if name else None
            end = last.histogram(name) if name else None
            if start is None or end is None:
                histograms[key] = None
            elif end["count"] < start["count"]:
                histograms[key] = None
                resets.append(key)
            else:
                histograms[key] = _histogram_delta(start, end)
        for key, metric in self.gauges.items():
            name = metric.pick(*snapshots)
            names[key] = name
            values = [s.combined(name, metric.combine) for s in snapshots] if name else []
            values = [v for v in values if v is not None]
            gauges[key] = max(values) if values else None
        return {"counters": counters, "histograms": histograms, "gauges_peak": gauges,
                "counter_resets": resets, "metric_names": names}


def _histogram_delta(start: dict[str, Any], end: dict[str, Any]) -> dict[str, Any]:
    count = end["count"] - start["count"]
    total = end["sum"] - start["sum"]
    buckets = {le: end["buckets"][le] - start["buckets"].get(le, 0.0) for le in end["buckets"]}
    return {"count": count, "sum": total, "mean": total / count if count else None,
            "buckets": dict(sorted(buckets.items(), key=lambda kv: float(kv[0])))}


VLLM = EngineTelemetryAdapter(
    engine="vllm",
    counters={
        "prompt_tokens": Metric(("vllm:prompt_tokens_total",)),
        "generation_tokens": Metric(("vllm:generation_tokens_total",)),
        "requests_finished": Metric(("vllm:request_success_total",)),
        "preemptions": Metric(("vllm:num_preemptions_total",)),
        "prefix_cache_queries": Metric(("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")),
        "prefix_cache_hits": Metric(("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")),
    },
    histograms={
        "time_to_first_token_s": Metric(("vllm:time_to_first_token_seconds",)),
        "inter_token_latency_s": Metric(("vllm:inter_token_latency_seconds", "vllm:time_per_output_token_seconds")),
        "e2e_request_latency_s": Metric(("vllm:e2e_request_latency_seconds",)),
    },
    gauges={
        "requests_running": Metric(("vllm:num_requests_running",)),
        "requests_waiting": Metric(("vllm:num_requests_waiting",)),
        "kv_cache_usage": Metric(("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"), combine="max"),
    },
)

_ADAPTERS: dict[str, EngineTelemetryAdapter] = {}


def register_adapter(adapter: EngineTelemetryAdapter) -> None:
    """Make ``adapter`` the one used for Runs whose ``engine`` is ``adapter.engine`` (case-insensitive)."""
    _ADAPTERS[adapter.engine.strip().lower()] = adapter


def unregister_adapter(engine: str) -> None:
    _ADAPTERS.pop(engine.strip().lower(), None)


def adapter_for(engine: str) -> Optional[EngineTelemetryAdapter]:
    return _ADAPTERS.get(engine.strip().lower())


register_adapter(VLLM)


# --- recording snapshots during a runner session ----------------------------

def describe(config: Any, fetch: Fetch = http_get) -> Optional[dict[str, Any]]:
    """The Run metadata's ``engine_telemetry`` section; None when no metrics URL is configured."""
    if not config.engine_metrics_url:
        return None
    adapter = adapter_for(config.engine)
    length = adapter.context_length(config.llm_base_url, config.model, fetch) if adapter else None
    return {
        "metrics_url": config.engine_metrics_url,
        "interval_s": config.engine_metrics_interval_s,
        "adapter": adapter.engine if adapter else None,
        "snapshot_dir": SNAPSHOT_DIR,
        "snapshot_index": f"{SNAPSHOT_DIR}/{SNAPSHOT_INDEX}",
        "engine_context_length": length,
        "context_length_source": adapter.context_length_source if adapter else None,
        "context_window_matches": None if length is None else length == config.context_window,
        "note": NOTE,
    }


class SnapshotRecorder:
    """Snapshots the metrics endpoint at the start and end of a runner session, and at intervals in between.

    Use as a context manager around the session. Scrape failures are logged in the index, not raised.
    """

    def __init__(self, metrics_url: str, run_dir: Path, session: str,
                 interval_s: Optional[float] = None, fetch: Fetch = http_get):
        self.metrics_url = metrics_url
        self.dir = Path(run_dir) / SNAPSHOT_DIR
        self.session = session
        self.interval_s = interval_s
        self.fetch = fetch
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def snapshot(self, label: str) -> dict[str, Any]:
        """Scrape once, save the raw text and append its index row (returned)."""
        taken_at = datetime.now(timezone.utc)
        try:
            text, error = self.fetch(self.metrics_url, SCRAPE_TIMEOUT_S), None
        except Exception as exc:  # telemetry must never fail the Run
            text, error = None, f"{type(exc).__name__}: {exc}"
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            row: dict[str, Any] = {"session": self.session, "seq": self._seq, "label": label,
                                   "taken_at": taken_at.isoformat(), "file": None, "error": error}
            if text is not None:
                name = f"{self.session}-{self._seq:04d}-{label}.prom"
                (self.dir / name).write_text(text, encoding="utf-8")
                row["file"] = name
            self._seq += 1
            with (self.dir / SNAPSHOT_INDEX).open("a", encoding="utf-8") as index:
                index.write(json.dumps(row) + "\n")
        return row

    def _every_interval(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.snapshot("interval")

    def __enter__(self) -> "SnapshotRecorder":
        self.snapshot("before")
        if self.interval_s:
            self._thread = threading.Thread(target=self._every_interval, name="engine-metrics", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.snapshot("after")


def session_recorder(config: Any, run_dir: Path, session: str, fetch: Fetch = http_get) -> Any:
    """A :class:`SnapshotRecorder` for the session if a metrics URL is configured, else a no-op context."""
    if not config.engine_metrics_url:
        return nullcontext()
    return SnapshotRecorder(config.engine_metrics_url, run_dir, session, config.engine_metrics_interval_s, fetch)


# --- the supplementary section of the Phase 1 metrics file ------------------

def _read_index(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # cut off by a kill
    return rows


def _sum_or_none(values: Iterable[Optional[float]]) -> Optional[float]:
    values = list(values)
    return None if not values or any(v is None for v in values) else sum(values)


def _total(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Counters and histograms summed over sessions (null if any session lacks them); gauges' overall peak."""
    heads = [s["headline"] for s in sessions]
    counters = {k: _sum_or_none(h["counters"][k] for h in heads) for k in heads[0]["counters"]}
    histograms: dict[str, Any] = {}
    for key in heads[0]["histograms"]:
        parts = [h["histograms"][key] for h in heads]
        if any(p is None for p in parts):
            histograms[key] = None
            continue
        count, total = sum(p["count"] for p in parts), sum(p["sum"] for p in parts)
        buckets: dict[str, float] = {}
        for p in parts:
            for le, v in p["buckets"].items():
                buckets[le] = buckets.get(le, 0.0) + v
        histograms[key] = {"count": count, "sum": total, "mean": total / count if count else None,
                           "buckets": dict(sorted(buckets.items(), key=lambda kv: float(kv[0])))}
    gauges = {}
    for key in heads[0]["gauges_peak"]:
        values = [h["gauges_peak"][key] for h in heads if h["gauges_peak"][key] is not None]
        gauges[key] = max(values) if values else None
    return {"counters": counters, "histograms": histograms, "gauges_peak": gauges}


def summarize(run_dir: Path, run_meta: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """``metrics_….engine_telemetry``: headline values per runner session and in total; None when off.

    A session's values run from its first to its last saved snapshot (``after``, or the last ``interval``
    snapshot if the session was interrupted).
    """
    described = run_meta.get("engine_telemetry")
    if not described:
        return None
    engine = run_meta["config"]["engine"]
    adapter = adapter_for(engine)
    snapshot_dir = Path(run_dir) / SNAPSHOT_DIR
    index_path = snapshot_dir / SNAPSHOT_INDEX
    rows = _read_index(index_path) if index_path.is_file() else []
    section: dict[str, Any] = {
        "adapter": adapter.engine if adapter else None,
        "metrics_url": described.get("metrics_url"),
        "engine_context_length": described.get("engine_context_length"),
        "snapshots": len([r for r in rows if r.get("file")]),
        "failed_scrapes": len([r for r in rows if r.get("error")]),
        "sessions": [],
        "total": None,
        "note": NOTE,
    }
    if adapter is None:
        section["note"] = f"No telemetry adapter for engine {engine!r}; only raw snapshots were saved. " + NOTE
        return section
    by_session: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("file") and (snapshot_dir / row["file"]).is_file():
            by_session.setdefault(row["session"], []).append(row)
    for session, saved in by_session.items():
        saved.sort(key=lambda r: r["seq"])
        entry: dict[str, Any] = {"session": session, "snapshots": len(saved),
                                 "started_at": saved[0]["taken_at"], "ended_at": saved[-1]["taken_at"],
                                 "ended_by": saved[-1]["label"], "headline": None}
        if len(saved) >= 2:
            parsed = [Snapshot((snapshot_dir / r["file"]).read_text(encoding="utf-8")) for r in saved]
            entry["headline"] = adapter.session_headline(parsed)
        section["sessions"].append(entry)
    complete = [s for s in section["sessions"] if s["headline"] is not None]
    if complete and len(complete) == len(section["sessions"]):
        section["total"] = _total(complete)
    return section
