"""CLI-agnostic lessons bridge (offline, fake delivery client).

Covers: the opt-in flag (disabled -> build_client never runs, no output),
the task_end happy path (status JSON, lesson ids), end-to-end scrubbing (a
fake token and a fake e-mail appear only as [REDACTED] in the delivered
payload and in the queue file), duplicate-event idempotency across two
runs, delivery failure recovery (events stay queued, a later run delivers
them exactly once), --force without task_end, stdin parsing (object /
array / {"events": [...]}), --task-id injection, --quiet, --no-queue, the
default queue location and --event-file. The network is never touched:
build_client is monkeypatched to a fake client.
"""
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest


# The SDK modules are standalone files (not an installed package): load them by
# path so the tests exercise the shipped modules themselves (the same pattern
# as tests/test_lessons_collector.py).
def _load_sdk_module(name, filename):
    path = (Path(__file__).resolve().parents[1] / "sdk" / "python"
            / filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge = _load_sdk_module("rag_lessons_bridge_under_test",
                          "rag_lessons_bridge.py")

# Fake secret-shaped values, assembled at runtime so no literal secret shape
# is committed (the same trick as tests/test_lessons_collector.py).
_SECRET_TAIL = "A1b2C3d4E5f6G7h8I9j0"
_FAKE_TOKEN = "gh" + "p_" + _SECRET_TAIL
_FAKE_EMAIL = "ops@example.com"


class FakeClient:
    """Records save_lesson calls; returns a fake lesson id (or raises)."""

    def __init__(self, fail=False):
        self.save_calls = []
        self.fail = fail

    def save_lesson(self, **kwargs):
        if self.fail:
            raise RuntimeError("api down")
        self.save_calls.append(kwargs)
        return {"ok": True, "id": "fakeid123", "status": "draft"}


def _task_end_event(**overrides):
    event = {"event_id": "ev-1", "kind": "task_end", "task_id": "task-1",
             "outcome": "success", "title": "Fix the lock timeout",
             "goal": "make the suite green"}
    event.update(overrides)
    return event


def _setup(monkeypatch, tmp_path, client, zero_backoff=True):
    """Point the bridge at the fake client and isolate the environment.

    The collector's retry backoff is zeroed for the delivery tests: the
    bridge is a one-shot CLI and the backoff semantics themselves are
    covered by tests/test_lessons_collector.py (which also runs with
    retry_base_seconds=0.0). Returns the queue path under tmp_path.
    """
    monkeypatch.setattr(bridge, "build_client", lambda args: client)
    if zero_backoff:
        real_collector = bridge.LessonCollector
        monkeypatch.setattr(
            bridge, "LessonCollector",
            lambda *a, **kw: real_collector(*a, **kw,
                                            retry_base_seconds=0.0))
    for name in ("RAG_LESSONS_COLLECTOR_ENABLED", "RAG_LESSONS_QUEUE",
                 "RAG_API_KEY", "RAG_MCP_URL", "RAG_API_URL"):
        monkeypatch.delenv(name, raising=False)
    # the decision popup must never spawn during bridge tests (it would open
    # a real window on the machine running the suite); the popup itself is
    # covered by tests/test_lessons_popup.py
    monkeypatch.setenv("RAG_LESSONS_POPUP", "false")
    return str(tmp_path / "queue.json")


# ---------------- 1) the opt-in flag -----------------------------------------------------

def test_disabled_by_default_does_not_build_client(monkeypatch, capsys):
    built = []
    monkeypatch.setattr(bridge, "build_client",
                        lambda args: built.append(args) or FakeClient())
    monkeypatch.delenv("RAG_LESSONS_COLLECTOR_ENABLED", raising=False)
    assert bridge.main([]) == 0
    assert built == []  # the client factory never ran (no network possible)
    assert capsys.readouterr().out == ""


def test_disabled_with_json_prints_enabled_false(monkeypatch, capsys):
    built = []
    monkeypatch.setattr(bridge, "build_client",
                        lambda args: built.append(args) or FakeClient())
    monkeypatch.delenv("RAG_LESSONS_COLLECTOR_ENABLED", raising=False)
    assert bridge.main(["--json"]) == 0
    assert built == []
    status = json.loads(capsys.readouterr().out)
    assert status["ok"] is True
    assert status["enabled"] is False


def test_env_flag_enables_without_the_cli_flag(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client, zero_backoff=False)
    monkeypatch.setenv("RAG_LESSONS_COLLECTOR_ENABLED", "yes")
    assert bridge.main(["--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["enabled"] is True
    assert status["delivered"] == 1


def test_no_enabled_overrides_the_env_flag(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    monkeypatch.setenv("RAG_LESSONS_COLLECTOR_ENABLED", "1")
    assert bridge.main(["--no-enabled", "--json", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    assert client.save_calls == []
    status = json.loads(capsys.readouterr().out)
    assert status["enabled"] is False


# ---------------- 2) the happy path -------------------------------------------------------

def test_enabled_task_end_delivers(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status == {
        "ok": True, "enabled": True, "accepted": 1, "delivered": 1,
        "errors": 0, "pending": 0, "exhausted": 0, "rejected": 0,
        "rejected_reasons": [], "lesson_ids": ["fakeid123"],
        "note": "lesson draft saved; call confirm_lesson only with the "
                "explicit owner consent",
    }
    assert len(client.save_calls) == 1
    payload = client.save_calls[0]
    assert payload["title"] == "Fix the lock timeout"
    assert "make the suite green" in payload["context"]
    assert payload["event_id"].startswith("collector-")


# ---------------- 3) scrubbing end to end ---------------------------------------------------

def test_scrubbing_reaches_payload_and_queue_only(monkeypatch, tmp_path,
                                                  capsys):
    event = _task_end_event(
        event_id="ev-scrub",
        goal=f"contact {_FAKE_EMAIL} with token {_FAKE_TOKEN}")
    # phase 1: the delivery fails -> the scrubbed event stays in the queue file
    failing = FakeClient(fail=True)
    queue = _setup(monkeypatch, tmp_path, failing)
    bridge.main(["--enabled", "--queue", queue, "--event",
                 json.dumps(event)])
    capsys.readouterr()
    queue_text = Path(queue).read_text(encoding="utf-8")
    assert _FAKE_TOKEN not in queue_text
    assert _FAKE_EMAIL not in queue_text
    assert "[REDACTED]" in queue_text

    # phase 2: the working client delivers the queued (scrubbed) event
    working = FakeClient()
    monkeypatch.setattr(bridge, "build_client", lambda args: working)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    payload_text = json.dumps(working.save_calls[0], ensure_ascii=False)
    assert _FAKE_TOKEN not in payload_text
    assert _FAKE_EMAIL not in payload_text
    assert "[REDACTED]" in payload_text


# ---------------- 4) idempotency and failure recovery ----------------------------------------

def test_duplicate_event_delivered_once(monkeypatch, tmp_path, capsys):
    event = _task_end_event(event_id="ev-dup")
    # run 1: the delivery fails, the event stays queued
    failing = FakeClient(fail=True)
    queue = _setup(monkeypatch, tmp_path, failing)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == 1
    assert status["delivered"] == 0
    assert status["errors"] >= 1
    assert status["pending"] == 1

    # run 2: the same event_id is a duplicate; the queued event is delivered
    working = FakeClient()
    monkeypatch.setattr(bridge, "build_client", lambda args: working)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["rejected"] == 1
    assert "duplicate event" in status["rejected_reasons"]
    assert status["delivered"] == 1
    assert status["lesson_ids"] == ["fakeid123"]
    assert len(working.save_calls) == 1  # saved exactly once


def test_force_delivers_group_without_task_end(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    event = {"event_id": "ev-fix", "kind": "fix", "task_id": "task-1",
             "action": "tweak the retry", "fix": "retry with backoff"}
    # without --force the group is not deliverable (no task_end)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 0
    assert status["pending"] == 1
    assert client.save_calls == []
    # with --force the queued event is delivered (the re-record is a duplicate)
    assert bridge.main(["--enabled", "--force", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    assert status["rejected"] == 1
    assert len(client.save_calls) == 1


# ---------------- 5) event sources -------------------------------------------------------------

@pytest.mark.parametrize("payload,accepted,delivered", [
    (json.dumps(_task_end_event(event_id="ev-a")), 1, 1),
    # an array: the task_end delivers, the fix event alone stays pending
    (json.dumps([_task_end_event(event_id="ev-b"),
                 {"event_id": "ev-c", "kind": "fix", "task_id": "task-1",
                  "fix": "retry with backoff"}]), 2, 1),
    (json.dumps({"events": [_task_end_event(event_id="ev-d")]}), 1, 1),
])
def test_stdin_event_forms(monkeypatch, tmp_path, capsys, payload, accepted,
                           delivered):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert bridge.main(["--enabled", "--queue", queue]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == accepted
    assert status["delivered"] == delivered


def test_event_file_is_read_and_missing_is_safe(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    event_file = tmp_path / "events.json"
    event_file.write_text(
        json.dumps({"events": [_task_end_event(event_id="ev-file")]}),
        encoding="utf-8")
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event-file", str(event_file)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == 1
    assert status["delivered"] == 1
    # a missing file is a safe reason, never a crash
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event-file", str(tmp_path / "missing.json")]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["rejected"] == 1
    assert any("unreadable" in reason for reason in status["rejected_reasons"])


def test_task_id_substitution(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    event = {"event_id": "ev-no-task", "kind": "task_end",
             "outcome": "success"}  # no task_id, no title
    assert bridge.main(["--enabled", "--queue", queue, "--task-id", "task-9",
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == 1
    assert status["delivered"] == 1
    payload = client.save_calls[0]
    assert payload["title"] == "Task task-9"  # the fallback uses the id

    # an event that carries its own task_id keeps it
    capsys.readouterr()
    client2 = FakeClient()
    monkeypatch.setattr(bridge, "build_client", lambda args: client2)
    own = {"event_id": "ev-own", "kind": "task_end", "task_id": "own-task",
           "outcome": "success"}  # no title: the fallback reveals the task_id
    assert bridge.main(["--enabled", "--queue", str(tmp_path / "q2.json"),
                        "--task-id", "task-9",
                        "--event", json.dumps(own)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    assert client2.save_calls[0]["title"] == "Task own-task"


# ---------------- 6) output and queue modes ----------------------------------------------------

def test_quiet_prints_nothing(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    assert bridge.main(["--enabled", "--quiet", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    assert capsys.readouterr().out == ""
    assert len(client.save_calls) == 1


def test_no_queue_writes_no_file(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    # redirect the default queue location so "no file" is observable
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert bridge.main(["--enabled", "--no-queue",
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    assert not (tmp_path / ".rag").exists()  # memory-only: nothing on disk


def test_default_queue_file_is_created_under_home(monkeypatch, tmp_path,
                                                  capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert bridge.main(["--enabled",
                        "--event", json.dumps(_task_end_event())]) == 0
    queue_path = tmp_path / ".rag" / "lessons-queue.json"
    assert queue_path.exists()  # the directory is created on write
