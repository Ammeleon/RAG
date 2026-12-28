"""CLI-agnostic lessons bridge: task events in, lesson draft out.

The bridge is the single entry point every CLI agent hook (OpenCode,
Claude Code, Codex, Gemini CLI, ...) calls at a session/task boundary: it
accepts schema v1 events as JSON, runs them through ``LessonCollector``
(queue, scrubbing, deterministic draft assembly) and delivers the draft
through the MCP tool ``save_lesson`` (default transport) or the REST API.
Thin per-CLI adapters only pipe their events in; all collection logic stays
in the SDK modules.

Usage:
    python rag_lessons_bridge.py --enabled --task-id <session-or-turn-id> \
        --event '{"event_id": "t42-end", "kind": "task_end",
                 "task_id": "t42", "title": "Fix the lock timeout"}'
    # or pipe events on stdin (the hook's native shape):
    echo '[{"event_id": "...", ...}]' | python rag_lessons_bridge.py --enabled

One event object, an array of events, or ``{"events": [...]}`` is accepted
from ``--event`` / ``--event-file`` / stdin. ``--task-id`` is substituted
into events that carry no ``task_id`` (the adapters pass the session/turn
id). The queue defaults to the persistent ``~/.rag/lessons-queue.json`` so
short-lived hook processes never lose undelivered events.

Guarantees: opt-in -- disabled unless ``--enabled`` or
``RAG_LESSONS_COLLECTOR_ENABLED`` is truthy (then no client is built, no
network call happens, exit 0, stdout stays empty unless ``--json``).
``main`` never raises and the exit code is ALWAYS 0: a collection failure
can never change the outcome of the agent's task. Event field values, the
API key and the queue file content are never printed; the status line
carries only counters, safe collector reason strings and the saved lesson
ids. The draft decision itself (publish / revoke / keep, access scope) is
made agent-side: the saved lesson ids ride in the status output and the
CLI adapter surfaces a reminder, so the agent asks the owner directly (in
OpenCode via the question tool) and calls the MCP tools with the explicit
answer.

Environment:
    RAG_LESSONS_COLLECTOR_ENABLED  opt-in flag (truthy: 1/true/yes/on)
    RAG_LESSONS_QUEUE              persistent queue file (default
                                   ~/.rag/lessons-queue.json; --no-queue
                                   switches to memory-only)
    RAG_MCP_URL                    MCP streamable-HTTP endpoint (default
                                   http://127.0.0.1:8081/mcp)
    RAG_API_URL                    REST API base URL (default
                                   http://127.0.0.1:8080)
    RAG_API_KEY                    API key for either transport (never
                                   printed)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# The SDK modules are standalone files: make this directory importable so
# the bridge runs from any working directory (python sdk/python/rag_lessons_bridge.py).
_SDK_DIR = str(Path(__file__).resolve().parent)
if _SDK_DIR not in sys.path:
    sys.path.insert(0, _SDK_DIR)

from rag_lessons_collector import LessonCollector  # noqa: E402

DEFAULT_SOURCE = "agent-collector/v1"
DEFAULT_QUEUE = ".rag/lessons-queue.json"  # joined onto the home directory
DEFAULT_API_URL = "http://127.0.0.1:8080"
TRUTHY = ("1", "true", "yes", "on")
NOTE = ("lesson draft saved; call confirm_lesson only with the "
        "explicit owner consent")


# --- argument parsing -------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_lessons_bridge.py",
        description=("Deliver CLI agent task events as RAG lesson drafts "
                     "(schema v1 -> LessonCollector -> save_lesson)."),
    )
    parser.add_argument("--event", action="append", default=[], metavar="JSON",
                        help="one event as a JSON string (repeatable)")
    parser.add_argument("--event-file", action="append", default=[],
                        dest="event_file", metavar="PATH",
                        help="file with one event object, an array of events, "
                             'or {"events": [...]} (repeatable)')
    parser.add_argument("--kb", default=None, help="knowledge base filter")
    parser.add_argument("--repo", default=None, help="repository filter")
    parser.add_argument("--author", default="", help="lesson author label")
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help=f"lesson source label (default {DEFAULT_SOURCE})")
    parser.add_argument("--task-id", default=None, dest="task_id",
                        help="task_id substituted into events that carry none")
    parser.add_argument("--transport", choices=("mcp", "rest"), default="mcp",
                        help="delivery transport (default mcp)")
    parser.add_argument("--mcp-url", default=None, dest="mcp_url",
                        help="MCP streamable-HTTP endpoint (env RAG_MCP_URL)")
    parser.add_argument("--api-url", default=None, dest="api_url",
                        help=f"REST API base URL (env RAG_API_URL, "
                             f"default {DEFAULT_API_URL})")
    parser.add_argument("--api-key", default=None, dest="api_key",
                        help="API key (env RAG_API_KEY; never printed)")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="per-request timeout in seconds (default 30.0)")
    parser.add_argument("--queue", default=None,
                        help="persistent queue file (env RAG_LESSONS_QUEUE, "
                             "default ~/.rag/lessons-queue.json)")
    parser.add_argument("--no-queue", action="store_true", dest="no_queue",
                        help="memory-only queue (no file is written)")
    parser.add_argument("--enabled", action="store_true", default=None,
                        dest="enabled",
                        help="force collection on (default: the environment "
                             "flag RAG_LESSONS_COLLECTOR_ENABLED)")
    parser.add_argument("--no-enabled", action="store_false", dest="enabled",
                        help="force collection off")
    parser.add_argument("--force", action="store_true",
                        help="deliver task groups even without a task_end event")
    parser.add_argument("--quiet", action="store_true",
                        help="print nothing on stdout (overrides --json)")
    parser.add_argument("--json", action="store_true",
                        help="always print the status JSON on one line")
    return parser


def _resolve_enabled(args) -> bool:
    """``--enabled`` / ``--no-enabled`` win over the environment flag."""
    if args.enabled is not None:
        return bool(args.enabled)
    return ((os.environ.get("RAG_LESSONS_COLLECTOR_ENABLED") or "")
            .strip().lower() in TRUTHY)


def _resolve_queue(args):
    """``--queue`` > ``RAG_LESSONS_QUEUE`` > ``~/.rag/lessons-queue.json``.

    ``--no-queue`` switches to a memory-only queue (None). The persistent
    default lets short-lived hook processes survive a timeout or a restart.
    """
    if args.no_queue:
        return None
    if args.queue:
        return args.queue
    env_queue = (os.environ.get("RAG_LESSONS_QUEUE") or "").strip()
    if env_queue:
        return env_queue
    return str(Path.home() / DEFAULT_QUEUE)


def build_client(args):
    """Build the delivery client for ``--transport`` (tests patch this).

    The REST client is imported lazily: the default MCP path never depends
    on it. URLs and the key fall back to the environment inside the clients.
    """
    if args.transport == "rest":
        from rag_client import RagClient  # lazy: only the REST transport
        api_url = args.api_url or os.environ.get("RAG_API_URL") or DEFAULT_API_URL
        api_key = args.api_key or os.environ.get("RAG_API_KEY") or ""
        return RagClient(api_url, api_key, timeout=args.timeout)
    from rag_mcp_client import McpRagClient
    api_key = args.api_key or os.environ.get("RAG_API_KEY") or None
    return McpRagClient(args.mcp_url, api_key, timeout=args.timeout)


class _IdCapturingClient:
    """Proxy around the delivery client: captures the saved lesson ids.

    ``save_lesson`` is intercepted (the response ``id`` rides into
    ``lesson_ids`` for the status output); every other attribute is
    delegated to the wrapped client unchanged.
    """

    def __init__(self, client, lesson_ids):
        self._client = client
        self._lesson_ids = lesson_ids

    def save_lesson(self, **kwargs):
        response = self._client.save_lesson(**kwargs)
        if isinstance(response, dict) and response.get("id"):
            self._lesson_ids.append(str(response["id"]))
        return response

    def __getattr__(self, name):
        return getattr(self._client, name)


# --- event sources -------------------------------------------------------------------

def _events_from_payload(payload):
    """Accept one event object, an array of events, or ``{"events": [...]}``.

    Raises ``ValueError`` for anything else.
    """
    if isinstance(payload, dict):
        events = payload.get("events")
        if isinstance(events, list):
            return list(events)
        return [payload]
    if isinstance(payload, list):
        return list(payload)
    raise ValueError('expected an event object, an array, or {"events": [...]}')


def _collect_events(args):
    """Gather events from ``--event``, ``--event-file`` and stdin, in order.

    Explicit sources win over stdin: stdin is read only when no ``--event``
    / ``--event-file`` was given and stdin is not a TTY. Returns
    ``(events, reasons)``; reasons are short safe strings (never event
    content). ``--task-id`` is substituted into events that carry none.

    The stdin read blocks until EOF: a caller that keeps an empty pipe open
    would hold the bridge until the invocation's own timeout -- events
    already in the persistent queue survive an interrupted run and ride
    along with the next call.
    """
    events = []
    reasons = []

    def take(text, label):
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            reasons.append(f"{label}: invalid JSON")
            return
        try:
            found = _events_from_payload(payload)
        except ValueError as exc:
            reasons.append(f"{label}: {exc}")
            return
        events.extend(found)

    for index, raw in enumerate(args.event):
        take(raw, f"--event[{index}]")
    for index, path in enumerate(args.event_file):
        label = f"--event-file[{index}]"
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError:
            reasons.append(f"{label}: unreadable")
            continue
        take(text, label)
    if not args.event and not args.event_file:
        try:
            if not sys.stdin.isatty():
                text = sys.stdin.read()
                if text and text.strip():
                    take(text, "stdin")
        except Exception:  # noqa: BLE001 - an unreadable stdin means no events
            pass
    if args.task_id:
        for event in events:
            if isinstance(event, dict) and "task_id" not in event:
                event["task_id"] = args.task_id
    return events, reasons


# --- the run -------------------------------------------------------------------------

def _run(args, quiet) -> int:
    if not _resolve_enabled(args):
        if args.json and not quiet:
            print(json.dumps({
                "ok": True, "enabled": False, "accepted": 0, "delivered": 0,
                "errors": 0, "pending": 0, "exhausted": 0, "rejected": 0,
                "rejected_reasons": [], "lesson_ids": [],
                "note": "collector disabled",
            }, ensure_ascii=False))
        return 0

    events, reasons = _collect_events(args)
    lesson_ids = []
    client = build_client(args)
    collector = LessonCollector(
        _IdCapturingClient(client, lesson_ids),
        kb=args.kb, repo=args.repo, author=args.author, source=args.source,
        enabled=True, queue_path=_resolve_queue(args))
    before = collector.stats()  # counters restored from the queue file
    rejected = len(reasons)
    reject_reasons = list(reasons)
    for event in events:
        ok, reason = collector.record(event)
        if not ok:
            rejected += 1
            if reason not in reject_reasons:
                reject_reasons.append(reason)
    if args.force:
        collector.flush(force=True)
    collector.close()  # flush + persist
    after = collector.stats()
    status = {
        "ok": True,
        "enabled": True,
        # per-run deltas: the restored counters describe earlier runs
        "accepted": after["accepted"] - before["accepted"],
        "delivered": after["delivered"] - before["delivered"],
        "errors": after["delivery_errors"] - before["delivery_errors"],
        "pending": after["pending"],
        "exhausted": after["exhausted"],
        "rejected": rejected,
        "rejected_reasons": reject_reasons,
        "lesson_ids": lesson_ids,
        "note": NOTE,
    }
    if not quiet:
        print(json.dumps(status, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    """Entry point: always returns 0; collection never fails the task."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 0  # --help or bad flags: the agent's task must not fail
    quiet = bool(args.quiet)
    try:
        return _run(args, quiet)
    except Exception as exc:  # noqa: BLE001 - the never-raise guarantee
        if not quiet:
            print(f"rag-lessons-bridge: unexpected error: "
                  f"{type(exc).__name__}: {str(exc)[:200]}",
                  file=sys.stderr)
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
