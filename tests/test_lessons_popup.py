"""Lesson decision popup (offline: no GUI, no network).

Covers: the display gating per platform, the spawn command per platform
(detached flags, DEVNULL stdio), the temp data file (event_id and None
values excluded), the decision logic against a fake MCP client (keep /
revoke / publish with and without scope / re-save dedup / failures), the
never-raise contract of main(), and the bridge integration (popup spawned
after a delivery with the draft content, --no-popup / env / headless
gating, the data file removed when the child never starts, popup errors
never breaking the run). The network and tkinter are never touched.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


def _load_sdk_module(name, filename):
    path = (Path(__file__).resolve().parents[1] / "sdk" / "python"
            / filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The bridge resolves "rag_lessons_popup" lazily inside _maybe_popup, so
# the module is registered under its canonical name: the monkeypatches
# below then apply to the object the bridge actually imports.
popup = _load_sdk_module("rag_lessons_popup", "rag_lessons_popup.py")
sys.modules["rag_lessons_popup"] = popup

bridge = _load_sdk_module("rag_lessons_bridge_popup_test",
                          "rag_lessons_bridge.py")


class FakePopupClient:
    """Records call_tool / save_lesson; the popup's only dependencies."""

    def __init__(self, save_id="newid456", save_error=None):
        self.calls = []
        self.saves = []
        self.save_id = save_id
        self.save_error = save_error

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "confirm_lesson":
            return {"result": "Lesson confirmed."}
        if name == "invalidate_lesson":
            return {"result": "Lesson invalidated."}
        return {}

    def save_lesson(self, **kwargs):
        self.saves.append(kwargs)
        if self.save_error is not None:
            raise self.save_error
        return {"ok": True, "id": self.save_id, "status": "draft"}


LESSON = {
    "id": "les-1",
    "title": "Fix the lock timeout",
    "context": "The suite deadlocks under contention",
    "solution": "Raise the lock timeout and retry with backoff",
    "result": "green",
    "mistakes": "",
    "tags": [],
    "source": "agent-collector/v1",
    "author": "",
    "kb": None,
    "repo": None,
    "confidence": None,
    "ttl_seconds": 0,
    "event_id": "collector-xyz",
}


def _lesson(**overrides):
    lesson = dict(LESSON)
    lesson.update(overrides)
    return lesson


# ---------------- 1) display gating ------------------------------------------------------

@pytest.mark.parametrize("platform,env,expected", [
    ("win32", {}, True),
    ("darwin", {}, True),
    ("linux", {}, False),
    ("linux", {"DISPLAY": ":0"}, True),
    ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, True),
    ("linux", {"DISPLAY": "   "}, False),
    ("cygwin", {}, False),
])
def test_gui_available(platform, env, expected):
    assert popup.gui_available(platform=platform, env=env) is expected


# ---------------- 2) spawning -------------------------------------------------------------

def test_spawn_popup_headless_returns_none_without_popen(monkeypatch):
    spawned = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append(a))
    result = popup.spawn_popup("data.json", python="py", platform="linux",
                               env={})
    assert result is None
    assert spawned == []  # the child never starts without a display


def test_spawn_popup_posix_uses_new_session(monkeypatch):
    recorded = {}

    def fake_popen(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded.update(kwargs)
        return "proc"

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    result = popup.spawn_popup("data.json", python="py", platform="linux",
                               env={"DISPLAY": ":0"})
    assert result == "proc"
    assert recorded["cmd"][0] == "py"
    assert recorded["cmd"][1].endswith("rag_lessons_popup.py")
    assert recorded["cmd"][2:] == ["--data", "data.json"]
    assert recorded["start_new_session"] is True
    assert recorded["stdout"] == subprocess.DEVNULL
    assert "creationflags" not in recorded


def test_spawn_popup_windows_uses_detached_flags(monkeypatch):
    recorded = {}

    def fake_popen(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded.update(kwargs)
        return "proc"

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    result = popup.spawn_popup("data.json", python="py", platform="win32")
    assert result == "proc"
    flags = recorded["creationflags"]
    assert flags & getattr(subprocess, "DETACHED_PROCESS", 0x8)
    assert flags & getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
    assert "start_new_session" not in recorded


def test_spawn_popup_swallows_spawn_errors(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no interpreter")

    monkeypatch.setattr(subprocess, "Popen", boom)
    assert popup.spawn_popup("data.json", python="py",
                             platform="win32") is None


# ---------------- 3) the data file ---------------------------------------------------------

def test_write_data_file_drops_event_id_and_none_values():
    path = popup.write_data_file(_lesson(), mcp_url="http://mcp.test/mcp")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert data["id"] == "les-1"
        assert data["title"] == "Fix the lock timeout"
        assert data["mcp_url"] == "http://mcp.test/mcp"
        assert "event_id" not in data  # the scoped re-save is a new record
        assert "kb" not in data  # None values never ride along
        assert "repo" not in data
    finally:
        popup._unlink_quiet(path)


# ---------------- 4) the decision logic ------------------------------------------------------

def test_keep_touches_nothing():
    client = FakePopupClient()
    message = popup.apply_decision(client, _lesson(), "keep")
    assert "Kept" in message
    assert client.calls == []
    assert client.saves == []


def test_revoke_invalidates_the_draft():
    client = FakePopupClient()
    message = popup.apply_decision(client, _lesson(), "revoke")
    assert "Revoked" in message
    assert client.calls == [
        ("invalidate_lesson",
         {"id": "les-1", "status": "revoked",
          "reason": "owner declined via the lesson popup"}),
    ]
    assert client.saves == []


def test_publish_without_scope_confirms_directly():
    client = FakePopupClient()
    message = popup.apply_decision(client, _lesson(), "publish")
    assert "Confirmed" in message
    assert client.calls == [("confirm_lesson", {"id": "les-1"})]
    assert client.saves == []  # the saved scope is empty: nothing to re-save


def test_publish_with_scope_resaves_confirms_and_revokes_the_old():
    client = FakePopupClient()
    message = popup.apply_decision(client, _lesson(), "publish",
                                   kb="", repo="Ascaronus/RAG")
    assert "Confirmed with scope" in message
    assert len(client.saves) == 1
    payload = client.saves[0]
    assert payload["repo"] == "Ascaronus/RAG"
    assert payload["kb"] == ""
    assert payload["title"] == "Fix the lock timeout"
    assert "event_id" not in payload
    assert client.calls == [
        ("confirm_lesson", {"id": "newid456"}),
        ("invalidate_lesson",
         {"id": "les-1", "status": "revoked",
          "reason": "re-saved with scope via the lesson popup"}),
    ]


def test_publish_with_the_saved_scope_skips_the_resave():
    client = FakePopupClient()
    lesson = _lesson(kb="infra", repo="Ascaronus/RAG")
    message = popup.apply_decision(client, lesson, "publish",
                                   kb="infra", repo="Ascaronus/RAG")
    assert "Confirmed" in message
    assert client.saves == []
    assert client.calls == [("confirm_lesson", {"id": "les-1"})]


def test_publish_when_the_resave_dedups_onto_the_same_id():
    client = FakePopupClient(save_id="les-1")
    message = popup.apply_decision(client, _lesson(), "publish",
                                   repo="Ascaronus/RAG")
    assert "Confirmed" in message
    assert client.calls == [("confirm_lesson", {"id": "les-1"})]


def test_publish_survives_a_failing_resave():
    client = FakePopupClient(save_error=RuntimeError("api down"))
    message = popup.apply_decision(client, _lesson(), "publish",
                                   repo="Ascaronus/RAG")
    assert message.startswith("Failed")
    assert client.calls == []  # nothing confirmed or revoked


def test_publish_survives_a_failing_confirm():
    class ConfirmFails(FakePopupClient):
        def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            if name == "confirm_lesson":
                raise RuntimeError("no confirm right")
            return {}

    client = ConfirmFails()
    message = popup.apply_decision(client, _lesson(), "publish")
    assert message.startswith("Failed")


def test_publish_without_an_id_fails_safely():
    client = FakePopupClient()
    message = popup.apply_decision(client, _lesson(id=""), "publish")
    assert message.startswith("Failed")
    assert client.calls == []


def test_unknown_decision_fails_safely():
    client = FakePopupClient()
    message = popup.apply_decision(client, _lesson(), "destroy")
    assert message.startswith("Failed")
    assert client.calls == []


# ---------------- 5) the popup CLI contract ---------------------------------------------------

def test_main_without_flags_returns_zero():
    assert popup.main([]) == 0  # argparse's SystemExit is swallowed


def test_main_with_a_missing_data_file_returns_zero(capsys):
    code = popup.main(["--data", "no-such-file.json"])
    assert code == 0
    assert "unreadable" in capsys.readouterr().err


# ---------------- 6) the bridge integration ----------------------------------------------------

def _task_end_event():
    return {"event_id": "ev-1", "kind": "task_end", "task_id": "task-1",
            "outcome": "success", "title": "Fix the lock timeout",
            "goal": "make the suite green"}


class FakeBridgeClient:
    def __init__(self):
        self.save_calls = []

    def save_lesson(self, **kwargs):
        self.save_calls.append(kwargs)
        return {"ok": True, "id": "fakeid123", "status": "draft"}


def _setup_bridge(monkeypatch, tmp_path, client):
    monkeypatch.setattr(bridge, "build_client", lambda args: client)
    real_collector = bridge.LessonCollector
    monkeypatch.setattr(
        bridge, "LessonCollector",
        lambda *a, **kw: real_collector(*a, **kw, retry_base_seconds=0.0))
    for name in ("RAG_LESSONS_COLLECTOR_ENABLED", "RAG_LESSONS_QUEUE",
                 "RAG_API_KEY", "RAG_MCP_URL", "RAG_API_URL",
                 "RAG_LESSONS_POPUP"):
        monkeypatch.delenv(name, raising=False)
    return str(tmp_path / "queue.json")


def _record_spawns(monkeypatch, gui=True):
    spawned = []
    monkeypatch.setattr(popup, "gui_available", lambda: gui)
    monkeypatch.setattr(popup, "spawn_popup",
                        lambda data_path, **kw: spawned.append(data_path)
                        or object())
    return spawned


def test_bridge_spawns_the_popup_after_a_delivery(monkeypatch, tmp_path,
                                                  capsys):
    queue = _setup_bridge(monkeypatch, tmp_path, FakeBridgeClient())
    spawned = _record_spawns(monkeypatch)
    # write_data_file stays the real one: the data file is inspected below
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    try:
        assert len(spawned) == 1
        data = json.loads(Path(spawned[0]).read_text(encoding="utf-8"))
        assert data["id"] == "fakeid123"
        assert data["title"] == "Fix the lock timeout"
        assert "event_id" not in data
    finally:
        for path in spawned:
            popup._unlink_quiet(path)


def test_bridge_no_popup_flag_skips_the_spawn(monkeypatch, tmp_path,
                                               capsys):
    queue = _setup_bridge(monkeypatch, tmp_path, FakeBridgeClient())
    spawned = []
    monkeypatch.setattr(popup, "gui_available", lambda: True)
    monkeypatch.setattr(popup, "spawn_popup",
                        lambda data_path, **kw: spawned.append(data_path))
    assert bridge.main(["--enabled", "--no-popup", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1  # the delivery is unaffected
    assert spawned == []


def test_bridge_env_flag_disables_the_popup(monkeypatch, tmp_path, capsys):
    queue = _setup_bridge(monkeypatch, tmp_path, FakeBridgeClient())
    monkeypatch.setenv("RAG_LESSONS_POPUP", "false")
    spawned = []
    monkeypatch.setattr(popup, "gui_available", lambda: True)
    monkeypatch.setattr(popup, "spawn_popup",
                        lambda data_path, **kw: spawned.append(data_path))
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    assert spawned == []


def test_bridge_headless_skips_the_popup_but_delivers(monkeypatch, tmp_path,
                                                      capsys):
    queue = _setup_bridge(monkeypatch, tmp_path, FakeBridgeClient())
    spawned = []
    monkeypatch.setattr(popup, "gui_available", lambda: False)
    monkeypatch.setattr(popup, "spawn_popup",
                        lambda data_path, **kw: spawned.append(data_path))
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    assert spawned == []


def test_bridge_failed_spawn_leaves_no_data_file(monkeypatch, tmp_path,
                                                 capsys):
    queue = _setup_bridge(monkeypatch, tmp_path, FakeBridgeClient())
    paths = []
    monkeypatch.setattr(popup, "gui_available", lambda: True)
    monkeypatch.setattr(popup, "spawn_popup",
                        lambda data_path, **kw: paths.append(data_path)
                        or None)  # None: the child never started
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    assert len(paths) == 1
    assert not Path(paths[0]).exists()  # the content does not linger


def test_bridge_popup_errors_never_break_the_run(monkeypatch, tmp_path,
                                                 capsys):
    queue = _setup_bridge(monkeypatch, tmp_path, FakeBridgeClient())
    monkeypatch.setattr(popup, "gui_available", lambda: True)

    def boom(*args, **kwargs):
        raise RuntimeError("popup exploded")

    monkeypatch.setattr(popup, "spawn_popup", boom)
    # the data file is faked so the failing path leaves no temp litter
    monkeypatch.setattr(popup, "write_data_file",
                        lambda lesson, **kw: str(tmp_path / "fake-data.json"))
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1  # exit 0 and the delivery stand
