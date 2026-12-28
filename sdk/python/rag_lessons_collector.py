"""Automatic experience collection for external agents (event queue + delivery).

The module lives on the AGENT side (next to the agent, not inside RAG): after
a task ends it turns the events the agent already produced into ONE lesson
draft and delivers it through ``save_lesson`` -- no manual authoring, no LLM.
The assembly is deterministic: every field of the draft is derived from the
event fields by fixed rules, so the same events always produce the same lesson.

Standard library only (``json``, ``os``, ``re``, ``hashlib``, ``threading``,
``datetime``, ``pathlib``); the server is reached through any client object
that has ``save_lesson(**kwargs)`` and ``search_lessons(query, **kwargs)``
(the Python SDK ``RagClient`` satisfies this; the collector never imports it).

Usage:
    from rag_lessons_collector import LessonCollector
    from rag_client import RagClient

    collector = LessonCollector(RagClient("http://127.0.0.1:8080", api_key="..."),
                                kb="team-a", repo="org/app", enabled=True,
                                queue_path="/var/lib/agent/lessons-queue.json")
    collector.record({"event_id": "task-42-start", "kind": "task_failure",
                      "task_id": "task-42", "error": "lock timeout"})
    collector.record({"event_id": "task-42-fix", "kind": "fix",
                      "task_id": "task-42", "fix": "retry with backoff"})
    collector.record({"event_id": "task-42-end", "kind": "task_end",
                      "task_id": "task-42", "outcome": "success",
                      "title": "Fix the lock timeout"})
    with collector:                      # close() = flush + persist
        ...

Disabled by default: ``enabled`` (or the environment variable
``RAG_LESSONS_COLLECTOR_ENABLED`` with a truthy value) turns collection on;
``queue_path`` (or ``RAG_LESSONS_QUEUE``) makes the queue survive restarts.

Event schema v1 (the allowlist -- an unknown field is rejected):

================== ======== =================================================
field              type     rule
================== ======== =================================================
event_id           str      REQUIRED, 1..200 chars, idempotency key
kind               str      REQUIRED, one of task_end / task_failure /
                           attempt / fix / test_run
task_id            str      REQUIRED, 1..200 chars, correlation key
run_id             str      optional, <= 200 chars (groups runs of a task)
attempt_id         str      optional, <= 200 chars
ts                 str      optional, ISO-8601, <= 40 chars; default now UTC
                           with +00:00
title              str      optional, <= 300 chars
goal               str      optional, <= 2000 chars
repro              str      optional, <= 2000 chars
error              str      optional, <= 2000 chars
action             str      optional, <= 2000 chars
fix                str      optional, <= 2000 chars
tests_before       str      optional, <= 2000 chars
tests_after        str      optional, <= 2000 chars
passed             bool     optional (True / False / None)
outcome            str      optional, success / error / unverified; meaningful
                           on task_end
links              list     optional, <= 20 items of <= 500 chars
tags               list     optional, <= 20 items of <= 50 chars
================== ======== =================================================

An empty (``""``) or ``None`` optional field means "field absent". A serialized
event larger than ``MAX_EVENT_BYTES`` (16384) is rejected as ``event too
large``. An event that carries no useful data (no non-empty title/goal/repro/
error/action/fix/tests_before/tests_after/passed/outcome/links/tags) is
rejected as ``no useful data`` -- the kind alone is not data.

Correlation: events of one task share ``task_id`` (the delivery unit);
``run_id`` groups several test runs of the same task, ``attempt_id`` marks
retry attempts. Late or repeated events are safe: ``event_id`` is an
idempotency key (a duplicate inside the queue is rejected), and a task that
was already delivered but received new events is re-sent as a NEW revision
with a different deterministic ``event_id``.

Guarantees: no public method ever raises -- any internal error becomes a
counter (``skipped``) plus ``last_error`` in ``stats()``, so a broken collector
can never change the outcome of the agent's task. Delivery runs OUTSIDE the
collector lock (claim the task group, call ``save_lesson``, commit the result
with a re-check), so a slow or unreachable API never blocks ``record`` /
``stats`` / ``close`` of other threads. The queue is bounded
(``max_events``) and TTL-bounded (``event_ttl_seconds``; the TTL is swept at
claim time as well, not only on load); delivery failures
back off exponentially and become observable (``exhausted`` in ``stats()``)
and safely repeatable (``retry_exhausted()``); with ``queue_path`` the queue
survives a client restart.

Security: every string value is scrubbed BEFORE it is queued or sent --
deterministic patterns mirror ``rag/secrets.py`` (known key formats, DSN
passwords, ``-u user:pass`` basic auth, ``key = value`` assignments) plus
e-mail addresses; the replacement is the literal ``[REDACTED]``. The
limitation is honest: deterministic patterns catch secret FORMATS and e-mails,
while other personal data and semantic secrets are the integrator's duty (the
field allowlist limits the surface). The server re-checks every save and
rejects records that carry secrets with a 400, so a scrubbed queue file and
metrics never contain the original secrets.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA_VERSION = 1
EVENT_KINDS = ("task_end", "task_failure", "attempt", "fix", "test_run")
OUTCOMES = ("success", "error", "unverified")
MAX_EVENT_BYTES = 16384

# --- event field contract (the allowlist) -------------------------------------

_REQUIRED = ("event_id", "kind", "task_id")

# optional string fields -> maximum length (mirrors the server content limits)
_STRING_LIMITS = {
    "run_id": 200,
    "attempt_id": 200,
    "ts": 40,
    "title": 300,
    "goal": 2000,
    "repro": 2000,
    "error": 2000,
    "action": 2000,
    "fix": 2000,
    "tests_before": 2000,
    "tests_after": 2000,
}

# fields that make an event "useful" on their own (the kind does not count)
_USEFUL_FIELDS = ("title", "goal", "repro", "error", "action", "fix",
                  "tests_before", "tests_after")
_LIST_LIMITS = {"links": (20, 500), "tags": (20, 50)}

# server content limits used when the draft is assembled
_LIMIT_TITLE = 300
_LIMIT_CONTEXT = 8000
_LIMIT_SOLUTION = 8000
_LIMIT_RESULT = 4000
_LIMIT_MISTAKES = 4000
_LIMIT_TAGS = 20
_LIMIT_TAG_LEN = 50
_LIMIT_EVIDENCE = 20
_LIMIT_EVIDENCE_LEN = 500
_LIMIT_SOURCE = 300
_LIMIT_AUTHOR = 300

_NO_SOLUTION = "No verified solution: the task ended without an applied fix."

_TRUTHY = ("1", "true", "yes", "on")
_REDACTED = "[REDACTED]"

# --- scrubbing (mirror of rag/secrets.py) --------------------------------------
# Deterministic pre-send scrubbing of agent-authored text. The patterns are a
# mirror of rag/secrets.py (SECRET_FORMAT_RE, SECRET_DSN_RE,
# SECRET_BASIC_AUTH_RE, SECRET_KEYVAL_QUOTED, SECRET_KEYVAL_BARE,
# PLACEHOLDER_RE) plus an e-mail rule; the replacement is the literal
# [REDACTED]. Placeholders (changeme, <token>, xxx, your_*, example*, test*,
# dummy*, ${VAR}, ...) are NOT scrubbed.
#
# The honest limitation: deterministic patterns catch secret FORMATS and
# e-mail addresses; other personal data and semantic secrets (a password that
# is an ordinary word inside an ordinary sentence) are the integrator's duty --
# the field allowlist above limits the surface.

_FORMAT_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])sk-(?:[A-Za-z0-9_]{1,12}-){0,3}[A-Za-z0-9_]{16,}"
    r"|gh[pousr}]?_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9]{20,}"
    r"|xapp-[A-Za-z0-9]{16,}|xox[baprs]-[A-Za-z0-9_\-]{10,}"
    r"|AKIA[0-9A-Z]{16,}|AIza[0-9A-Za-z_\-]{30,}|ya29\.[A-Za-z0-9_\-]{20,}"
    r"|(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}(?:\.[A-Za-z0-9_\-]{4,})?"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer [A-Za-z0-9_\-\.\=]{20,}"
    r"|(?:mongodb\+srv://)?[A-Za-z0-9._%+-]+:[A-Za-z0-9._%+\-]{6,}@"
    r"[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r")"
)
_DSN_RE = re.compile(
    r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|ftp|sftp|"
    r"smtp|smtps|nats)://[^\s'\"`/@]{1,64}:)([^\s'\"`@]{1,128})(@)"
)
_BASIC_RE = re.compile(
    r"(\s-{1,2}u\s+[\"']?)([^\s\"':$]{1,40}):([^\s\"'${}\[\]]{8,})")
_SECRET_KEY = (
    r"(?:secret|passwd|password|pwd|token|api[ _]?key|access[_ _]?key"
    r"|private[_ _]?key|client[_ _]?secret|auth[_ _]?key"
    r"|session[_ _]?secret|credential)"
)
_NO_VAR = r"(?![$(<%])"
_SECRETISH = r"(?=[^'\"`\s]{0,300}[0-9$@!%^&*+=~|<>/])"
_NO_ENV = (
    r"(?!process\.env|os\.environ|os\.getenv|getenv|params|config|settings"
    r"|secrets|cookie|header|value|input|payload)"
)
_QUOTED_RE = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    r"(['\"`])" + _NO_VAR + _SECRETISH + r"(?!\[REDACTED\])([^'\"`\s]{8,})\3"
)
_BARE_RE = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    + _NO_ENV + _NO_VAR
    + r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]{8,}(?:[\s,;)\]}]|$))"
    + r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]*[0-9@#$%^&*])"
    + r"([A-Za-z0-9@#$%^&*+=!~_\-]{8,})"
)
_PLACEHOLDER_RE = re.compile(
    r"(?ix)^(?:x{3,}|<[^>]*>|\.{2,}|REDACTED|CHANGE_?ME|REPLACE\w*|your[_\-]?\w*"
    r"|TODO|TBD|null|undefined|none|false|true|0+|place-?holder|example\w*"
    r"|dummy\w*|sample\w*|test\w*|default\w*|\$\{?\w+\}?|%\w*|__\w+__)$"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _placeholder(value: str) -> bool:
    return bool(_PLACEHOLDER_RE.fullmatch(value))


def scrub_text(text: str) -> str:
    """Replace secret-like values and e-mail addresses with ``[REDACTED]``.

    Mirror of ``rag/secrets.py`` (see the comment above the patterns) plus the
    e-mail rule; deterministic, no network, no LLM.
    """
    def _basic(m):
        if _placeholder(m.group(3)):
            return m.group(0)
        return m.group(1) + m.group(2) + ":" + _REDACTED

    def _dsn(m):
        if _placeholder(m.group(2)):
            return m.group(0)
        return m.group(1) + _REDACTED + m.group(3)

    def _quoted(m):
        if _placeholder(m.group(4)):
            return m.group(0)
        return m.group(1) + m.group(2) + m.group(3) + _REDACTED + m.group(3)

    def _bare(m):
        if _placeholder(m.group(3)):
            return m.group(0)
        return m.group(1) + m.group(2) + _REDACTED

    text = _BASIC_RE.sub(_basic, text)
    text = _DSN_RE.sub(_dsn, text)
    text = _FORMAT_RE.sub(_REDACTED, text)
    text = _QUOTED_RE.sub(_quoted, text)
    text = _BARE_RE.sub(_bare, text)
    return _EMAIL_RE.sub(_REDACTED, text)


# --- time helpers -----------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now().isoformat()


def _parse_ts(value):
    """Parse an ISO-8601 timestamp (``Z`` suffix and naive values allowed)."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _env_flag(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in _TRUTHY


# --- the collector -----------------------------------------------------------------

class LessonCollector:
    """Collect agent task events and deliver lesson drafts to the RAG API.

    ``client`` is any object with ``save_lesson(**kwargs)`` and
    ``search_lessons(query, **kwargs)`` (the SDK ``RagClient`` satisfies this;
    the collector never imports it). No public method raises: internal errors
    become ``skipped`` / ``last_error`` in ``stats()``. Disabled by default;
    ``recall()`` and ``report()`` are explicit agent calls and work regardless
    of the ``enabled`` flag.
    """

    def __init__(self, client, *, kb=None, repo=None, author="",
                 source="agent-collector/v1", enabled=None, queue_path=None,
                 max_events=500, event_ttl_seconds=604800, max_attempts=5,
                 retry_base_seconds=1.0, retry_max_seconds=60.0,
                 ttl_seconds=0, max_tokens=2048, top_k=3):
        self._client = client
        self._kb = kb
        self._repo = repo
        self._author = author
        self._source = source
        self._enabled = (bool(enabled) if enabled is not None
                         else _env_flag("RAG_LESSONS_COLLECTOR_ENABLED"))
        self._queue_path = (str(queue_path) if queue_path
                            else (os.environ.get("RAG_LESSONS_QUEUE") or None))
        self._max_events = int(max_events)
        self._event_ttl_seconds = int(event_ttl_seconds)
        self._max_attempts = int(max_attempts)
        self._retry_base = float(retry_base_seconds)
        self._retry_max = float(retry_max_seconds)
        self._ttl_seconds = int(ttl_seconds)
        self._max_tokens = (int(max_tokens) if max_tokens is not None
                            else None)
        self._top_k = int(top_k) if top_k is not None else None
        self._lock = threading.RLock()
        self._events = {}
        self._exhausted = {}
        self._delivered = {}
        self._attempts = {}
        self._next_retry = {}
        # task_ids whose delivery is in flight (claim -> send -> commit);
        # runtime-only state, never persisted (a restart starts clean)
        self._in_flight = {}
        self._counters = {name: 0 for name in (
            "delivered", "delivery_errors", "retries_exhausted", "accepted",
            "skipped", "duplicates", "expired", "overflow_dropped",
            "queue_reset", "recalled", "feedback_reported")}
        self._last_error = ""
        self._load()

    # -- queue persistence -------------------------------------------------------

    def _load(self):
        """Load the queue file; a corrupt file is a clean start (never raises)."""
        if not self._queue_path:
            return
        path = Path(self._queue_path)
        if not path.exists():
            return  # first run: no queue file yet, a clean start is normal
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != SCHEMA_VERSION:
                raise ValueError("bad queue file")
            self._events = {k: v for k, v in (data.get("events") or {}).items()
                            if isinstance(v, dict)}
            self._exhausted = {k: v for k, v in (data.get("exhausted") or {}).items()
                               if isinstance(v, dict)}
            self._delivered = {k: v for k, v in (data.get("delivered") or {}).items()
                               if isinstance(v, dict)}
            self._attempts = {k: int(v) for k, v in (data.get("attempts") or {}).items()
                              if isinstance(v, int)}
            self._next_retry = {k: str(v) for k, v in
                                (data.get("next_retry") or {}).items()}
            stats = data.get("stats") or {}
            if isinstance(stats, dict):
                for name in self._counters:
                    try:
                        self._counters[name] = int(stats.get(name, 0))
                    except (TypeError, ValueError):
                        pass
                self._last_error = str(stats.get("last_error", "") or "")
        except Exception:
            # a broken queue file must never crash the agent: clean start
            self._events = {}
            self._exhausted = {}
            self._delivered = {}
            self._attempts = {}
            self._next_retry = {}
            self._counters["queue_reset"] += 1
            self._last_error = "queue file unreadable; started clean"
            return
        self._expire()

    def _persist(self):
        """Atomic write of the queue file (tmp + os.replace, chmod 0600)."""
        if not self._queue_path:
            return
        try:
            path = Path(self._queue_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "version": SCHEMA_VERSION,
                "events": self._events,
                "exhausted": self._exhausted,
                "delivered": self._delivered,
                "attempts": self._attempts,
                "next_retry": self._next_retry,
                "stats": dict(self._counters, last_error=self._last_error),
            }
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass  # chmod is best effort (Windows ACLs differ)
            os.replace(tmp, path)
        except Exception as e:
            self._last_error = f"queue persist failed: {e}"

    def _expire(self):
        """Drop events older than the TTL (age by ts, fallback _queued_at)."""
        if self._event_ttl_seconds <= 0:
            return
        cutoff = _now() - timedelta(seconds=self._event_ttl_seconds)
        for store in (self._events, self._exhausted):
            for event_id in list(store.keys()):
                event = store[event_id]
                dt = _parse_ts(event.get("ts")) or _parse_ts(event.get("_queued_at"))
                if dt is not None and dt < cutoff:
                    del store[event_id]
                    self._counters["expired"] += 1

    def _enforce_limit(self):
        """Keep events + exhausted within max_events (drop the oldest queued)."""
        total = len(self._events) + len(self._exhausted)
        if total <= self._max_events:
            return
        entries = []
        for store, name in ((self._events, "events"), (self._exhausted, "exhausted")):
            for event_id, event in store.items():
                entries.append((str(event.get("_queued_at", "")), name, event_id))
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        stores = {"events": self._events, "exhausted": self._exhausted}
        dropped = 0
        for _queued_at, store_name, event_id in entries:
            if total - dropped <= self._max_events:
                break
            stores[store_name].pop(event_id, None)
            dropped += 1
        if dropped:
            self._counters["overflow_dropped"] += dropped

    # -- schema validation ---------------------------------------------------------

    def _validate(self, event):
        """Validate one event; returns (cleaned_event, None) or (None, reason)."""
        if not isinstance(event, dict):
            return None, "internal error: event must be a dict"
        allowed = set(_REQUIRED) | set(_STRING_LIMITS) | {"passed", "outcome",
                                                          "links", "tags"}
        unknown = sorted(key for key in event if key not in allowed)
        if unknown:
            return None, f"unknown field: {unknown[0]}"
        for name in _REQUIRED:
            if name not in event or event[name] is None:
                return None, f"missing required field: {name}"
        kind = event["kind"]
        if kind not in EVENT_KINDS:
            return None, f"invalid kind: {kind}"
        event_id = event["event_id"]
        if not isinstance(event_id, str) or not 1 <= len(event_id) <= 200:
            return None, "invalid event_id"
        task_id = event["task_id"]
        if not isinstance(task_id, str) or not 1 <= len(task_id) <= 200:
            return None, "invalid task_id"

        cleaned = {"event_id": event_id, "kind": kind, "task_id": task_id}
        for name, limit in _STRING_LIMITS.items():
            value = event.get(name)
            if value is None or value == "":
                continue  # empty/None optional field = absent
            if not isinstance(value, str) or len(value) > limit:
                return None, f"invalid field: {name}"
            cleaned[name] = value
        passed = event.get("passed")
        if passed is not None:
            if not isinstance(passed, bool):
                return None, "invalid field: passed"
            cleaned["passed"] = passed
        outcome = event.get("outcome")
        if outcome is not None:
            if outcome not in OUTCOMES:
                return None, "invalid field: outcome"
            cleaned["outcome"] = outcome
        for name, (max_items, max_len) in _LIST_LIMITS.items():
            value = event.get(name)
            if value is None:
                continue
            if not isinstance(value, list) or len(value) > max_items:
                return None, f"invalid field: {name}"
            items = []
            for item in value:
                if not isinstance(item, str) or len(item) > max_len:
                    return None, f"invalid field: {name}"
                items.append(item)
            if items:
                cleaned[name] = items  # an empty list = absent
        if not _has_useful_data(cleaned):
            return None, "no useful data"
        if "ts" not in cleaned:
            cleaned["ts"] = _now_iso()  # default: now, UTC, +00:00
        for name, value in cleaned.items():
            if isinstance(value, str):
                cleaned[name] = scrub_text(value)
            elif isinstance(value, list):
                cleaned[name] = [scrub_text(item) for item in value]
        size = len(json.dumps(cleaned, ensure_ascii=False).encode("utf-8"))
        if size > MAX_EVENT_BYTES:
            return None, "event too large"
        return cleaned, None

    # -- public API (nothing raises) ------------------------------------------------

    def record(self, event):
        """Queue one event; returns ``(True, "accepted")`` or ``(False, reason)``.

        Reasons: ``collector disabled``, ``unknown field: X``, ``missing
        required field: X``, ``invalid kind: X``, ``invalid event_id``,
        ``invalid task_id``, ``invalid field: X``, ``no useful data``,
        ``event too large``, ``duplicate event``, ``internal error: ...``.
        Every string value is scrubbed before it is queued; after a successful
        record a non-forced flush runs (respecting the delivery backoff).
        """
        if not self._enabled:
            return False, "collector disabled"
        try:
            with self._lock:
                result = self._record_locked(event)
            if result[0]:
                self.flush()  # auto-flush: not forced, respects the backoff
            return result
        except Exception as e:
            self._counters["skipped"] += 1
            self._last_error = f"internal error: {e}"
            return False, f"internal error: {e}"

    def _record_locked(self, event):
        cleaned, reason = self._validate(event)
        if cleaned is None:
            return False, reason
        event_id = cleaned["event_id"]
        if event_id in self._events or event_id in self._exhausted:
            self._counters["duplicates"] += 1
            return False, "duplicate event"
        cleaned["_queued_at"] = _now_iso()
        self._events[event_id] = cleaned
        self._counters["accepted"] += 1
        self._enforce_limit()
        self._persist()
        return True, "accepted"

    def flush(self, *, force=False):
        """Deliver ready task groups; returns delivery/pending counters.

        A task is deliverable when it has a ``task_end`` event or ``force`` is
        set; tasks inside the retry backoff are skipped unless ``force``.
        Never raises; a failing delivery increments ``delivery_errors`` and
        backs off exponentially, and after ``max_attempts`` the task's events
        move to ``exhausted`` (observable via ``stats()``).

        Delivery runs OUTSIDE the collector lock: the lock is held only while
        the queue state is claimed (including a TTL sweep) and while each
        result is committed with a re-check, so a slow ``save_lesson`` never
        blocks ``record``/``stats``/``close`` of other threads.
        """
        claims = []
        delivered = 0
        errors = 0
        try:
            claims = self._claim(force)
            for claim in claims:
                error = self._send(claim)  # no lock held during the call
                if self._commit(claim, error):
                    delivered += 1
                else:
                    errors += 1
            with self._lock:
                return {"delivered": delivered, "errors": errors,
                        "pending": len(self._events),
                        "exhausted": len(self._exhausted)}
        except Exception as e:
            self._release_claims(claims)
            self._counters["skipped"] += 1
            self._last_error = f"internal error: {e}"
            with self._lock:
                return {"delivered": delivered, "errors": errors,
                        "pending": len(self._events),
                        "exhausted": len(self._exhausted)}

    def _claim(self, force):
        """Under the lock: expire stale events and mark deliverable task
        groups as in flight (a concurrent flush never delivers a claimed
        group twice). The events STAY in the queue until the commit, so a
        crash mid-delivery loses nothing and record() additions survive.
        Returns the list of claims (possibly empty)."""
        with self._lock:
            if not self._enabled:
                return []
            expired_before = self._counters["expired"]
            self._expire()  # the TTL applies at runtime, not only on load
            if self._counters["expired"] != expired_before:
                self._persist()  # keep the queue file consistent
            now = _now()
            by_task = {}
            for event_id, event in self._events.items():
                by_task.setdefault(str(event.get("task_id", "")), []).append(
                    (event_id, event))
            # oldest first by the earliest _queued_at of the group (deterministic)
            task_ids = sorted(
                by_task,
                key=lambda task_id: (
                    min(str(event.get("_queued_at", ""))
                        for _eid, event in by_task[task_id]),
                    task_id))
            claims = []
            for task_id in task_ids:
                if task_id in self._in_flight:
                    continue  # another flush is delivering this group now
                events = by_task[task_id]
                has_end = any(event.get("kind") == "task_end"
                              for _eid, event in events)
                if not has_end and not force:
                    continue
                retry_at = _parse_ts(self._next_retry.get(task_id))
                if retry_at is not None and retry_at > now and not force:
                    continue  # inside the backoff window
                revision = int(self._delivered.get(task_id, {})
                               .get("revisions", 0))
                payload = self._build_payload(task_id, events, revision)
                claim = {"task_id": task_id, "events": events,
                         "payload": payload, "revision": revision}
                self._in_flight[task_id] = claim
                claims.append(claim)
            return claims

    def _send(self, claim):
        """One save_lesson call OUTSIDE the lock; returns an error string
        ("" on success). Never raises."""
        try:
            response = self._client.save_lesson(**claim["payload"])
            if isinstance(response, dict) and response.get("ok") is False:
                return f"save_lesson returned ok=False: {response!r}"
            return ""
        except Exception as e:
            return f"save_lesson failed: {e}"

    def _commit(self, claim, error):
        """Under the lock: re-check the queue state, record the delivery
        result and release the in-flight claim. Returns True on success.

        The re-check matters because record()/overflow/TTL may have changed
        the queue while the delivery was in flight: claimed events that are
        already gone are not resurrected, and events added during delivery
        stay queued for a later revision.
        """
        task_id = claim["task_id"]
        events = claim["events"]
        with self._lock:
            try:
                if not error:
                    for event_id, _event in events:
                        self._events.pop(event_id, None)
                    self._delivered[task_id] = {
                        "event_id": claim["payload"]["event_id"],
                        "ts": _now_iso(),
                        "revisions": claim["revision"] + 1}
                    self._attempts.pop(task_id, None)
                    self._next_retry.pop(task_id, None)
                    self._counters["delivered"] += 1
                    self._enforce_limit()
                    self._persist()
                    return True
                attempts = int(self._attempts.get(task_id, 0)) + 1
                self._attempts[task_id] = attempts
                delay = min(self._retry_base * (2 ** (attempts - 1)),
                            self._retry_max)
                self._next_retry[task_id] = \
                    (_now() + timedelta(seconds=delay)).isoformat()
                self._counters["delivery_errors"] += 1
                self._last_error = f"task {task_id}: {error}"
                if attempts >= self._max_attempts:
                    for event_id, event in events:
                        if event_id in self._events:
                            self._exhausted[event_id] = event
                            self._events.pop(event_id, None)
                    self._counters["retries_exhausted"] += 1
                self._enforce_limit()
                self._persist()
                return False
            finally:
                self._in_flight.pop(task_id, None)

    def _release_claims(self, claims):
        """Drop the in-flight marks of claims that were never committed
        (the internal-error path of flush); never raises."""
        with self._lock:
            for claim in claims:
                task_id = claim["task_id"]
                if self._in_flight.get(task_id) is claim:
                    del self._in_flight[task_id]

    def recall(self, query, *, top_k=None, max_tokens=None):
        """Explicit search over the lessons; works regardless of ``enabled``.

        Returns the server answer as-is; on a client error returns
        ``{"ok": False, "error": "..."}``. Never raises.
        """
        try:
            kwargs = {}
            if self._kb is not None:
                kwargs["kb"] = self._kb
            if self._repo is not None:
                kwargs["repo"] = self._repo
            kwargs["top_k"] = self._top_k if top_k is None else top_k
            max_tokens = self._max_tokens if max_tokens is None else max_tokens
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            response = self._client.search_lessons(query, **kwargs)
            self._counters["recalled"] += 1
            return response
        except Exception as e:
            self._last_error = f"recall failed: {e}"
            return {"ok": False, "error": str(e) or type(e).__name__}

    def report(self, lesson_id, outcome, note=None, agent=None):
        """Report how re-applying a lesson went (the record never changes).

        Calls ``client.report_lesson_feedback`` when the client has it; a
        missing method or a client error returns ``{"ok": False, "error":
        "..."}``. The note and the agent label are scrubbed before they are
        sent, like every other string the collector passes to the server.
        Never raises.
        """
        try:
            method = getattr(self._client, "report_lesson_feedback", None)
            if not callable(method):
                return {"ok": False,
                        "error": "client has no report_lesson_feedback method"}
            kwargs = {}
            if note is not None:
                kwargs["note"] = (scrub_text(note)
                                  if isinstance(note, str) else note)
            if agent is not None:
                kwargs["agent"] = (scrub_text(agent)
                                   if isinstance(agent, str) else agent)
            response = method(lesson_id, outcome, **kwargs)
            self._counters["feedback_reported"] += 1
            return response
        except Exception as e:
            self._last_error = f"report failed: {e}"
            return {"ok": False, "error": str(e) or type(e).__name__}

    def stats(self):
        """A snapshot of the collector counters (a copy, safe to keep)."""
        with self._lock:
            return {
                "enabled": self._enabled,
                "queue": "file" if self._queue_path else "memory",
                "queue_path": self._queue_path,
                "pending": len(self._events),
                "exhausted": len(self._exhausted),
                "delivered": self._counters["delivered"],
                "delivery_errors": self._counters["delivery_errors"],
                "retries_exhausted": self._counters["retries_exhausted"],
                "accepted": self._counters["accepted"],
                "skipped": self._counters["skipped"],
                "duplicates": self._counters["duplicates"],
                "expired": self._counters["expired"],
                "overflow_dropped": self._counters["overflow_dropped"],
                "queue_reset": self._counters["queue_reset"],
                "recalled": self._counters["recalled"],
                "feedback_reported": self._counters["feedback_reported"],
                "last_error": self._last_error,
            }

    def retry_exhausted(self):
        """Move the exhausted events back into the queue; returns the count.

        The attempts of the affected tasks are reset, so a fixed client can
        deliver them again. Never raises.
        """
        try:
            with self._lock:
                moved = 0
                tasks = set()
                for event_id in list(self._exhausted.keys()):
                    event = self._exhausted.pop(event_id)
                    self._events[event_id] = event
                    tasks.add(str(event.get("task_id", "")))
                    moved += 1
                for task_id in tasks:
                    self._attempts.pop(task_id, None)
                    self._next_retry.pop(task_id, None)
                if moved:
                    self._enforce_limit()
                    self._persist()
                return moved
        except Exception as e:
            self._counters["skipped"] += 1
            self._last_error = f"internal error: {e}"
            return 0

    def close(self):
        """Flush what is deliverable and persist the queue. Never raises."""
        try:
            self.flush()  # outside the lock: a slow delivery cannot block
            with self._lock:
                self._persist()
        except Exception as e:
            self._counters["skipped"] += 1
            self._last_error = f"internal error: {e}"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    # -- draft assembly (deterministic, no LLM) --------------------------------------

    def _build_payload(self, task_id, events, revision):
        """Assemble the save_lesson payload from one task's events.

        The events are sorted chronologically ``(ts, event_id)``; every rule
        is fixed so the same events always produce the same lesson. The
        ``event_id`` of the delivery is deterministic per
        ``(kb, repo, task_id, revision)``, which makes a repeated delivery
        idempotent on the server.
        """
        ordered = sorted(events, key=lambda pair: (str(pair[1].get("ts", "")),
                                                   pair[0]))
        # outcome: the task_end outcome when present, else the honest guess
        outcome = None
        last_test_run = None
        has_fix = False
        for _event_id, event in ordered:
            kind = event.get("kind")
            if kind == "task_end" and event.get("outcome") is not None:
                outcome = event["outcome"]
            elif kind == "fix":
                has_fix = True
            elif kind == "test_run":
                last_test_run = event
        if outcome is None:
            if has_fix and last_test_run is not None and \
                    last_test_run.get("passed") is True:
                outcome = "success"
            else:
                outcome = "unverified"

        # title: the task_end title, else its goal, else a neutral fallback
        title = f"Task {task_id}"
        for _event_id, event in ordered:
            if event.get("kind") == "task_end":
                title = event.get("title") or event.get("goal") or title

        # context: goal / repro / the first failure-or-attempt error
        goal = next((event.get("goal") for _eid, event in ordered
                     if event.get("goal")), "")
        repro = next((event.get("repro") for _eid, event in ordered
                      if event.get("repro")), "")
        error = ""
        for _event_id, event in ordered:
            if event.get("kind") in ("task_failure", "attempt") and \
                    event.get("error"):
                error = event["error"]
                break
        lines = []
        if goal:
            lines.append(f"Goal: {goal}")
        if repro:
            lines.append(f"Repro: {repro}")
        if error:
            lines.append(f"Error: {error}")
        context = "\n".join(lines) if lines else \
            f"Task {task_id} (no descriptive events)"

        # solution: the applied fixes in order, or an honest negative result
        fixes = [event.get("fix") for _eid, event in ordered
                 if event.get("kind") == "fix" and event.get("fix")]
        solution = "\n".join(fixes) if fixes else _NO_SOLUTION

        # result: the outcome line plus one line per test run
        result_lines = [f"Outcome: {outcome}."]
        runs = [event for _eid, event in ordered
                if event.get("kind") == "test_run"]
        if runs:
            for number, event in enumerate(runs, 1):
                run_id = event.get("run_id") or number
                result_lines.append(
                    f"Run {run_id}: before: {event.get('tests_before') or '-'}; "
                    f"after: {event.get('tests_after') or '-'}; "
                    f"passed: {event.get('passed')}")
        else:
            result_lines.append("No test runs recorded.")

        # mistakes: what the failure/attempt events recorded, in order
        mistake_lines = []
        for _event_id, event in ordered:
            if event.get("kind") not in ("task_failure", "attempt"):
                continue
            action = event.get("action") or ""
            error_text = event.get("error") or ""
            if action and error_text:
                text = f"{action} -> {error_text}"
            else:
                text = action or error_text
            if text:
                mistake_lines.append(f"[{event.get('kind')}] {text}")

        # evidence / tags: event links and tags, order preserved, no dupes
        evidence = []
        seen_links = set()
        for _event_id, event in ordered:
            for link in event.get("links", []):
                if link not in seen_links:
                    seen_links.add(link)
                    evidence.append(link[:_LIMIT_EVIDENCE_LEN])
        evidence = evidence[:_LIMIT_EVIDENCE]
        tags = ["auto-collected", f"outcome:{outcome}"]
        seen_tags = set(tags)
        for _event_id, event in ordered:
            for tag in event.get("tags", []):
                if tag not in seen_tags:
                    seen_tags.add(tag)
                    tags.append(tag[:_LIMIT_TAG_LEN])
        tags = tags[:_LIMIT_TAGS]

        digest = hashlib.sha256(
            f"{self._kb}|{self._repo}|{task_id}|{revision}".encode("utf-8")
        ).hexdigest()[:24]
        return {
            "title": title[:_LIMIT_TITLE],
            "context": context[:_LIMIT_CONTEXT],
            "solution": solution[:_LIMIT_SOLUTION],
            "result": "\n".join(result_lines)[:_LIMIT_RESULT],
            "mistakes": "\n".join(mistake_lines)[:_LIMIT_MISTAKES],
            "tags": tags,
            "source": self._source[:_LIMIT_SOURCE],
            "evidence": evidence,
            "author": self._author[:_LIMIT_AUTHOR],
            "kb": self._kb,
            "repo": self._repo,
            "confidence": None,  # a high confidence is never self-confirmed
            "ttl_seconds": self._ttl_seconds,
            "event_id": f"collector-{digest}",
        }


def _has_useful_data(cleaned):
    """True when the event carries at least one useful value (not the kind)."""
    for name in _USEFUL_FIELDS:
        if cleaned.get(name):
            return True
    return (cleaned.get("passed") is not None
            or cleaned.get("outcome") is not None
            or bool(cleaned.get("links"))
            or bool(cleaned.get("tags")))
