"""Demo of the automatic lesson collector from an external agent.

Runs one simulated task end-to-end: failure -> attempt -> fix -> test run ->
task end. The collector assembles ONE lesson draft from the events and
delivers it through the RAG API. No LLM is involved: the assembly is
deterministic.

Two modes:

* offline (default, no server needed): a built-in fake client prints the
  payloads instead of sending them;
* live: set ``RAG_API_URL`` and ``RAG_API_KEY`` (a key with the ``write``
  right on the lessons surface) and the same events go to a real API.

Usage:
    python agent_demo.py
    RAG_API_URL=http://127.0.0.1:8080 RAG_API_KEY=<key> python agent_demo.py

The demo needs the two SDK modules (sdk/python/); the script adds that
directory to sys.path itself, so it runs from anywhere.
"""
import os
import sys
import tempfile
from pathlib import Path

SDK_DIR = Path(__file__).resolve().parents[2] / "sdk" / "python"
sys.path.insert(0, str(SDK_DIR))

from rag_client import RagClient  # noqa: E402
from rag_lessons_collector import LessonCollector  # noqa: E402

# Fake secret-shaped values assembled at runtime so no literal secret shape
# is committed; the collector must scrub them before queueing.
_SECRET_TAIL = "A1b2C3d4E5f6G7h8I9j0"
_FAKE_TOKEN = "gh" + "p_" + _SECRET_TAIL


class FakeClient:
    """Prints the payloads instead of sending them (offline demo mode)."""

    def save_lesson(self, **kwargs):
        print("\n[offline] save_lesson would send:")
        for key in ("title", "context", "solution", "result", "mistakes",
                    "tags", "event_id"):
            value = kwargs.get(key)
            if value:
                print(f"  {key}: {value}")
        return {"ok": True, "id": "les-demo", "status": "draft"}

    def search_lessons(self, query, **kwargs):
        print(f"\n[offline] search_lessons would query: {query!r}")
        return {"ok": True, "results": []}

    def report_lesson_feedback(self, lesson_id, outcome, *, note=None,
                               agent=None):
        print(f"\n[offline] report_lesson_feedback would report: "
              f"{lesson_id} -> {outcome}")
        return {"ok": True, "id": lesson_id, "outcome": outcome}


def make_client():
    """A live RagClient when RAG_API_URL and RAG_API_KEY are set, else fake."""
    url = os.environ.get("RAG_API_URL", "").strip()
    key = os.environ.get("RAG_API_KEY", "").strip()
    if url and key:
        print(f"Live mode: {url}")
        return RagClient(url, api_key=key)
    print("Offline mode: no RAG_API_URL/RAG_API_KEY, payloads are printed.")
    return FakeClient()


def main():
    client = make_client()
    queue = os.path.join(tempfile.gettempdir(), "rag-lesson-demo-queue.json")
    with LessonCollector(
            client,
            kb=None,                    # scope the lessons via the key instead
            repo="org/demo-app",
            author="demo-agent",
            enabled=True,
            queue_path=queue,           # survives restarts; delete freely
    ) as collector:
        # events as the agent produces them during one task; the error text
        # carries a fake secret on purpose to show the scrubbing
        ok, reason = collector.record({
            "event_id": "demo-fail", "kind": "task_failure",
            "task_id": "task-demo",
            "goal": "Make the nightly sync survive an empty shard list",
            "error": f"sync crashed on an empty list, log mentioned {_FAKE_TOKEN}",
        })
        print(f"record task_failure: {ok} ({reason})")
        collector.record({
            "event_id": "demo-attempt", "kind": "attempt",
            "task_id": "task-demo",
            "action": "guarded the empty list and added a regression test",
            "error": "still failed: the retry loop reused a stale cursor",
        })
        collector.record({
            "event_id": "demo-fix", "kind": "fix", "task_id": "task-demo",
            "fix": "reset the cursor when the shard list is empty",
        })
        collector.record({
            "event_id": "demo-test", "kind": "test_run", "task_id": "task-demo",
            "run_id": "run-1", "tests_before": "3 failed",
            "tests_after": "0 failed", "passed": True,
        })
        # task_end makes the task deliverable: the collector flushes
        # automatically right here (no manual flush needed)
        ok, reason = collector.record({
            "event_id": "demo-end", "kind": "task_end", "task_id": "task-demo",
            "outcome": "success",
            "title": "Nightly sync survives an empty shard list",
            "links": ["https://ci.example.com/run/42"],
        })
        print(f"record task_end: {ok} ({reason})")

        stats = collector.stats()
        print(f"\ncollector stats: delivered={stats['delivered']} "
              f"errors={stats['delivery_errors']} pending={stats['pending']}")
        if stats["last_error"]:
            print(f"last error: {stats['last_error']}")

        # the queue file holds no secret, only redaction marks
        queue_text = Path(queue).read_text(encoding="utf-8")
        print(f"queue file clean of the secret: {_FAKE_TOKEN not in queue_text}")

        # explicit calls work regardless of the enabled flag:
        # recall the lessons of a similar task, then report how re-using one
        # went (the record itself never changes; the fact goes to the audit)
        collector.recall("sync crashes on an empty shard list")
        collector.report("les-demo", "helpful", note="applied to a similar sync bug")

    print(f"\nqueue file kept at: {queue} (safe to delete)")


if __name__ == "__main__":
    main()
