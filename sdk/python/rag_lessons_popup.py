"""Lesson decision popup: a native window to publish / revoke / keep a draft.

The bridge spawns this module as a DETACHED process right after a lesson
draft is delivered (``save_lesson``), so every CLI adapter (OpenCode,
Claude Code, Codex, Gemini CLI, generic command hooks) gets the same
decision window without any CLI-specific code. The window asks the owner
what to do with the draft and, on a button click, the popup process calls
the MCP tools directly: the click IS the owner's explicit consent, so the
contract "RAG never confirms on its own" holds -- a human presses the
button.

Cross-platform (tkinter, standard library only):

- Windows: detached via ``DETACHED_PROCESS``; the windowed interpreter
  ``pythonw.exe`` is preferred when it sits next to the running Python
  (no console flash).
- macOS / Linux: detached via ``start_new_session``. On macOS the window
  is raised and forced to the front; a detached helper may still need the
  owner to click it once. Linux needs a display (X11 ``DISPLAY`` or
  ``WAYLAND_DISPLAY``) and the distro's python3-tk package; without a
  display the popup is skipped silently and the agent-side chat reminder
  stays the reliable channel.

Privacy and safety: the draft content travels in a short-lived temp JSON
file (written by the bridge, deleted by the popup when it closes); the
API key is NEVER written to disk -- it rides in the environment like for
the bridge. The popup process always exits 0 and never prints lesson
content to stdout.

Usage (the bridge does this; for debugging):
    python rag_lessons_popup.py --data <path-to-popup-data.json>

Environment (read by the popup process):
    RAG_MCP_URL   MCP endpoint (default http://127.0.0.1:8081/mcp; the
                  bridge passes its resolved URL in the data file)
    RAG_API_KEY   API key for the MCP endpoint (never printed)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# The SDK modules are standalone files: make this directory importable so
# the popup runs from any working directory (and the sibling MCP client
# resolves when run_popup builds the client in-process).
_SDK_DIR = str(Path(__file__).resolve().parent)
if _SDK_DIR not in sys.path:
    sys.path.insert(0, _SDK_DIR)

DEFAULT_MCP_URL = "http://127.0.0.1:8081/mcp"
DEFAULT_TIMEOUT = 15.0
# The lesson fields a re-save with a new scope carries over. ``event_id``
# is deliberately excluded: the scoped copy is a new record on purpose.
CONTENT_FIELDS = ("title", "context", "solution", "result", "mistakes",
                  "tags", "source", "author", "confidence", "ttl_seconds")


# --- small helpers -------------------------------------------------------------------

def _stderr(text: str) -> None:
    try:
        sys.stderr.write(text + "\n")
    except Exception:  # noqa: BLE001 - a dead stderr must not raise
        pass


def _unlink_quiet(path) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


# --- environment gating ----------------------------------------------------------------

def gui_available(*, platform=None, env=None) -> bool:
    """True when a graphical session is plausibly present on this host.

    Windows and macOS always have a session; Linux/FreeBSD need X11 or
    Wayland. Anything else (headless containers, CI) gets no popup -- the
    draft is still saved and the chat reminder still fires.
    """
    plat = (platform or sys.platform).lower()
    if plat.startswith("win") or plat == "darwin":
        return True
    if plat.startswith("linux") or plat.startswith("freebsd"):
        source = os.environ if env is None else env
        return bool((source.get("DISPLAY") or "").strip()
                    or (source.get("WAYLAND_DISPLAY") or "").strip())
    return False


def _interpreter(python=None, *, platform=None) -> str:
    """The interpreter for the popup child (pythonw.exe on Windows)."""
    exe = python or sys.executable
    plat = (platform or sys.platform).lower()
    if plat.startswith("win") and exe:
        candidate = Path(exe).with_name("pythonw.exe")
        try:
            if candidate.exists():
                return str(candidate)
        except OSError:
            pass
    return exe


# --- spawning (the bridge side) ----------------------------------------------------------

def spawn_popup(data_path, *, python=None, platform=None, env=None):
    """Spawn the detached popup process; returns the Popen or None.

    Never raises: a failed spawn only means "no popup this time" (the
    bridge contract -- exit 0 -- is untouched).
    """
    try:
        if not gui_available(platform=platform, env=env):
            return None
        cmd = [_interpreter(python, platform=platform),
               str(Path(__file__).resolve()), "--data", str(data_path)]
        kwargs = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        plat = (platform or sys.platform).lower()
        if plat.startswith("win"):
            flags = (getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                     | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP",
                               0x00000200))
            kwargs["creationflags"] = flags
        else:
            kwargs["start_new_session"] = True
        return subprocess.Popen(cmd, **kwargs)
    except Exception:  # noqa: BLE001 - best effort by contract
        return None


def write_data_file(lesson, *, mcp_url=None) -> str:
    """Write the popup data file (lesson id + draft content); return its path.

    ``event_id`` never rides along (the scoped copy is a new record on
    purpose) and no secret is written: the API key stays in the
    environment. The popup deletes the file when it closes.
    """
    data = {key: value for key, value in lesson.items()
            if key != "event_id" and value is not None}
    if mcp_url:
        data["mcp_url"] = str(mcp_url)
    handle, path = tempfile.mkstemp(prefix="rag-lesson-popup-",
                                    suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False)
    except Exception:
        _unlink_quiet(path)
        raise
    return path


# --- the decision logic (the popup side, GUI-free and testable) --------------------------

def apply_decision(client, lesson, decision, *, kb=None, repo=None) -> str:
    """Apply the owner's popup decision; returns a result string, never raises.

    - ``keep``: nothing happens (the contract: refusal or silence leaves
      the draft untouched).
    - ``revoke``: ``invalidate_lesson`` (status revoked).
    - ``publish`` without a scope: ``confirm_lesson`` on the draft.
    - ``publish`` with a scope: the access area is fixed at save time
      (``confirm_lesson`` takes only the id, ``update_lesson`` has no
      kb/repo), so the draft content is re-saved via ``save_lesson`` with
      the chosen kb/repo, the NEW record is confirmed and the old draft
      revoked. When the chosen scope equals the saved one (or the re-save
      is deduplicated onto the same id) the draft is simply confirmed.
    """
    lesson_id = str(lesson.get("id") or "")
    try:
        if not lesson_id:
            return "Failed: the draft carries no id"
        if decision == "keep":
            return "Kept: the draft stays untouched (invisible to search)."
        if decision == "revoke":
            client.call_tool(
                "invalidate_lesson",
                {"id": lesson_id, "status": "revoked",
                 "reason": "owner declined via the lesson popup"})
            return "Revoked: the draft left the memory space."
        if decision != "publish":
            return f"Failed: unknown decision {decision!r}"

        new_kb = (kb or "").strip()
        new_repo = (repo or "").strip()
        saved_kb = lesson.get("kb") or ""
        saved_repo = lesson.get("repo") or ""
        if new_kb == saved_kb and new_repo == saved_repo:
            client.call_tool("confirm_lesson", {"id": lesson_id})
            return "Confirmed: the draft is now searchable."

        payload = {field: lesson[field] for field in CONTENT_FIELDS
                   if lesson.get(field) not in (None, "")}
        payload["kb"] = new_kb
        payload["repo"] = new_repo
        response = client.save_lesson(**payload)
        new_id = str((response or {}).get("id") or "")
        if not new_id:
            return "Failed: the re-save returned no id"
        client.call_tool("confirm_lesson", {"id": new_id})
        if new_id != lesson_id:
            client.call_tool(
                "invalidate_lesson",
                {"id": lesson_id, "status": "revoked",
                 "reason": "re-saved with scope via the lesson popup"})
            return (f"Confirmed with scope (kb={new_kb or '-'}, "
                    f"repo={new_repo or '-'}); the previous draft was "
                    f"revoked.")
        return "Confirmed: the draft is now searchable."
    except Exception as exc:  # noqa: BLE001 - the popup must not crash
        return f"Failed: {type(exc).__name__}: {str(exc)[:200]}"


def _build_client(lesson):
    """The MCP client for the popup process (key from the environment)."""
    from rag_mcp_client import McpRagClient  # lazy: sibling SDK module
    url = (str(lesson.get("mcp_url") or "").strip()
           or (os.environ.get("RAG_MCP_URL") or "").strip()
           or DEFAULT_MCP_URL)
    key = os.environ.get("RAG_API_KEY") or None
    return McpRagClient(url, key, timeout=DEFAULT_TIMEOUT)


# --- the tkinter window -------------------------------------------------------------------

def _run_window(lesson) -> None:
    """Build and run the decision window; raises when tkinter cannot start."""
    import tkinter as tk

    root = tk.Tk()
    root.title("RAG lesson draft")
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass

    body = tk.Frame(root, padding=12)
    body.pack(fill="both", expand=True)

    lesson_id = str(lesson.get("id") or "")
    title = str(lesson.get("title") or "")[:200]
    context = str(lesson.get("context") or "")[:300]

    tk.Label(body, text=f"Lesson draft {lesson_id}",
             font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
    if title:
        tk.Label(body, text=title, wraplength=440,
                 justify="left").pack(anchor="w", pady=(4, 0))
    if context:
        tk.Label(body, text=context, wraplength=440, justify="left",
                 fg="#444444").pack(anchor="w", pady=(4, 8))

    tk.Label(body, text="Publish, revoke, or keep? Access scope is optional:",
             wraplength=440, justify="left").pack(anchor="w", pady=(6, 2))

    scope = tk.Frame(body)
    scope.pack(anchor="w", pady=(0, 8))
    tk.Label(scope, text="kb").pack(side="left")
    kb_entry = tk.Entry(scope, width=22)
    kb_entry.pack(side="left", padx=(4, 12))
    tk.Label(scope, text="repo").pack(side="left")
    repo_entry = tk.Entry(scope, width=22)
    repo_entry.pack(side="left", padx=(4, 0))

    buttons = tk.Frame(body)
    buttons.pack(anchor="w")
    status = tk.Label(body, text="", wraplength=440, justify="left")
    status.pack(anchor="w", pady=(8, 0))

    client_box = {}

    def _client():
        if "client" not in client_box:
            client_box["client"] = _build_client(lesson)
        return client_box["client"]

    def decide(decision):
        for button in decision_buttons:
            button.config(state="disabled")
        status.config(text="Working...", fg="#444444")
        root.update_idletasks()
        try:
            result = apply_decision(_client(), lesson, decision,
                                    kb=kb_entry.get(), repo=repo_entry.get())
        except Exception as exc:  # noqa: BLE001 - apply_decision does not
            result = f"Failed: {type(exc).__name__}: {exc}"[:300]  # raise
        status.config(text=result,
                      fg="#b00020" if result.startswith("Failed")
                      else "#0a7d00")
        root.after(12000, root.destroy)

    decision_buttons = []
    for text, decision in (("Publish", "publish"), ("Revoke", "revoke"),
                           ("Keep", "keep")):
        button = tk.Button(buttons, text=text, width=10,
                           command=lambda d=decision: decide(d))
        button.pack(side="left", padx=(0, 6))
        decision_buttons.append(button)

    # closing the window (or Escape) is a silent "keep": no action at all
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.bind("<Escape>", lambda _event: root.destroy())
    try:
        root.lift()
        root.focus_force()
    except tk.TclError:
        pass
    root.mainloop()


def run_popup(data_path) -> int:
    """Open the decision window for one delivered draft; always returns 0."""
    path = Path(data_path)
    try:
        lesson = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _stderr(f"rag-lessons-popup: unreadable data file: {exc}")
        return 0
    try:
        if not isinstance(lesson, dict):
            _stderr("rag-lessons-popup: data file is not an object")
            return 0
        _run_window(lesson)
    except Exception as exc:  # noqa: BLE001 - no tkinter / no display
        _stderr(f"rag-lessons-popup: window unavailable: "
                f"{type(exc).__name__}: {str(exc)[:200]}")
    finally:
        _unlink_quiet(path)  # the draft content never lingers on disk
    return 0


def main(argv=None) -> int:
    """Entry point: always returns 0; the popup never fails a task."""
    parser = argparse.ArgumentParser(
        prog="rag_lessons_popup.py",
        description=("Decision window for a delivered RAG lesson draft "
                     "(publish / revoke / keep + access scope)."),
    )
    parser.add_argument("--data", required=True,
                        help="JSON data file written by the bridge "
                             "(lesson id + draft content)")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 0  # bad flags: never fail the caller
    try:
        return run_popup(args.data)
    except Exception as exc:  # noqa: BLE001 - the never-raise guarantee
        _stderr(f"rag-lessons-popup: unexpected error: "
                f"{type(exc).__name__}: {str(exc)[:200]}")
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
