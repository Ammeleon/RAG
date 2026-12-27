"""MCP streamable-HTTP lessons client (offline, stubbed transport).

Covers: the lazy initialize handshake (request shape, mcp-session-id
capture, notifications/initialized), tools/call framing, the save_lesson
argument mapping (tags/evidence lists -> ONE comma string, None/empty
dropped, required fields), the id/status extraction from all three rendered
answers, the structuredContent scalar wrapper the live server emits (the
rendered text is unwrapped, not stringified), SSE vs plain-JSON parsing
(the last valid data line wins),
JSON-RPC error and result.isError, HTTP 500, unparseable replies, the
stale-session recovery (400 with a known session -> one re-initialize +
retry; a second 400 raises, never a loop), the Bearer header only with a
configured key, and the key never reaching exception text or stdout. The
network is never touched: _raw_post is stubbed (and, for the transport
tests, urllib.request.urlopen).
"""
import importlib.util
import io
import json
import urllib.error
import urllib.request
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


mcp_client = _load_sdk_module("rag_mcp_client_under_test", "rag_mcp_client.py")
McpRagClient = mcp_client.McpRagClient
RagMcpError = mcp_client.RagMcpError

# Fake key assembled at runtime so no literal credential shape is committed.
_FAKE_KEY = "mcp" + "-testkey-" + "B1c2D3e4F5g6"


def _reply(obj, status=200, content_type="application/json", session_id=""):
    headers = {"Content-Type": content_type}
    if session_id:
        headers["mcp-session-id"] = session_id
    return (status, headers, json.dumps(obj))


def _init_reply(session_id):
    return _reply({"jsonrpc": "2.0", "id": 1,
                   "result": {"protocolVersion": "2025-06-18",
                              "serverInfo": {"name": "rag-mcp",
                                             "version": "1.0.0"}}},
                  session_id=session_id)


_NOTIFY_OK = (202, {}, "")


def _tool_reply(text):
    return _reply({"jsonrpc": "2.0", "id": 1,
                   "result": {"content": [{"type": "text", "text": text}]}})


def _structured_reply(text):
    """The live server shape: text blocks PLUS the FastMCP scalar wrapper in
    structuredContent (``{"result": "<text>"}``)."""
    return _reply({"jsonrpc": "2.0", "id": 1,
                   "result": {"content": [{"type": "text", "text": text}],
                              "structuredContent": {"result": text}}})


class FakeTransport:
    """Stands in for ``_raw_post``: records calls, replays a script.

    The last scripted response repeats for further hits (the same idea as
    the stub server in tests/test_http_client.py).
    """

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, data, timeout):
        self.calls.append((url, headers, data))
        index = len(self.calls) - 1
        return self.responses[index] if index < len(self.responses) \
            else self.responses[-1]


def _client(transport, api_key=None, base_url="http://mcp.test/mcp"):
    client = McpRagClient(base_url, api_key)
    client._raw_post = transport
    return client


# ---------------- 1) handshake and framing ------------------------------------------

def test_lazy_handshake_shape_and_session_capture(monkeypatch):
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    transport = FakeTransport(
        _init_reply("sess-1"), _NOTIFY_OK,
        _tool_reply("Lesson les-1 (status=draft, revision=1) saved as a draft."))
    client = _client(transport, api_key=_FAKE_KEY)
    assert transport.calls == []  # nothing before the first call (lazy)

    result = client.call_tool("search_lessons", {"query": "lock"})

    assert result == "Lesson les-1 (status=draft, revision=1) saved as a draft."
    url, init_headers, init_body = transport.calls[0]
    assert url == "http://mcp.test/mcp"
    assert init_body["method"] == "initialize"
    params = init_body["params"]
    assert params["protocolVersion"] == "2025-06-18"
    assert params["capabilities"] == {}
    assert params["clientInfo"] == {"name": "rag-lessons-bridge",
                                    "version": "1.0.0"}
    assert init_headers["Accept"] == "application/json, text/event-stream"
    assert init_headers["Authorization"] == f"Bearer {_FAKE_KEY}"
    # the notification carries the captured session id
    _url, notify_headers, notify_body = transport.calls[1]
    assert notify_body == {"jsonrpc": "2.0",
                           "method": "notifications/initialized"}
    assert notify_headers["mcp-session-id"] == "sess-1"
    # the tool call carries the session id and the framed params
    _url, call_headers, call_body = transport.calls[2]
    assert call_body["method"] == "tools/call"
    assert call_body["params"] == {"name": "search_lessons",
                                   "arguments": {"query": "lock"}}
    assert call_headers["mcp-session-id"] == "sess-1"

    # a second call reuses the session: no new handshake
    client.call_tool("search_lessons", {"query": "again"})
    assert len(transport.calls) == 4
    assert transport.calls[3][2]["method"] == "tools/call"


def test_bearer_header_only_with_key(monkeypatch):
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK, _tool_reply("x"))
    client = _client(transport)  # no api_key argument, no environment key
    client.call_tool("search_lessons", {"query": "q"})
    for _url, headers, _body in transport.calls:
        assert "Authorization" not in headers


def test_key_never_in_exceptions_or_stdout(capsys, monkeypatch):
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    transport = FakeTransport(
        _init_reply("s"), _NOTIFY_OK,
        (500, {"Content-Type": "application/json"}, "boom"))
    client = _client(transport, api_key=_FAKE_KEY)
    with pytest.raises(RagMcpError) as excinfo:
        client.save_lesson(title="T", context="C", solution="S")
    assert "HTTP 500" in str(excinfo.value)
    assert _FAKE_KEY not in str(excinfo.value)
    assert capsys.readouterr().out == ""


# ---------------- 2) reply parsing ---------------------------------------------------

def test_sse_reply_last_valid_data_wins():
    sse = (
        "event: message\n"
        'data: {"jsonrpc": "2.0", "id": 1, "result": {"content": '
        '[{"type": "text", "text": "first"}]}}\n'
        "\n"
        "data: {not json\n"
        "\n"
        'data: {"jsonrpc": "2.0", "id": 1, "result": {"content": '
        '[{"type": "text", "text": "second"}]}}\n'
        "\n"
    )
    transport = FakeTransport(
        _init_reply("s"), _NOTIFY_OK,
        (200, {"Content-Type": "text/event-stream"}, sse))
    client = _client(transport)
    assert client.call_tool("search_lessons", {"query": "q"}) == "second"


def test_unparseable_reply_raises():
    transport = FakeTransport(
        _init_reply("s"), _NOTIFY_OK,
        (200, {"Content-Type": "application/json"}, "not json"))
    client = _client(transport)
    with pytest.raises(RagMcpError):
        client.call_tool("search_lessons", {"query": "q"})


def test_jsonrpc_error_raises_with_the_message():
    body = {"jsonrpc": "2.0", "id": 1,
            "error": {"code": -32602, "message": "invalid params"}}
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK, _reply(body))
    client = _client(transport)
    with pytest.raises(RagMcpError) as excinfo:
        client.call_tool("search_lessons", {"query": "q"})
    assert "invalid params" in str(excinfo.value)


def test_tool_iserror_raises_with_the_content():
    body = {"jsonrpc": "2.0", "id": 1,
            "result": {"isError": True,
                       "content": [{"type": "text",
                                    "text": "lessons disabled"}]}}
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK, _reply(body))
    client = _client(transport)
    with pytest.raises(RagMcpError) as excinfo:
        client.call_tool("search_lessons", {"query": "q"})
    assert "lessons disabled" in str(excinfo.value)


# ---------------- 3) stale session recovery -------------------------------------------

_STALE = (400, {"Content-Type": "application/json"},
          "No valid session ID provided")


def test_stale_session_reinitializes_and_retries_once():
    transport = FakeTransport(
        _init_reply("sess-old"), _NOTIFY_OK, _STALE,
        _init_reply("sess-new"), _NOTIFY_OK, _tool_reply("recovered"))
    client = _client(transport)
    assert client.call_tool("search_lessons", {"query": "q"}) == "recovered"
    assert len(transport.calls) == 6  # init, notify, call, init, notify, call
    assert transport.calls[2][1]["mcp-session-id"] == "sess-old"
    assert transport.calls[5][1]["mcp-session-id"] == "sess-new"


def test_second_stale_reply_raises_without_loop():
    transport = FakeTransport(
        _init_reply("sess-old"), _NOTIFY_OK, _STALE,
        _init_reply("sess-new"), _NOTIFY_OK, _STALE)
    client = _client(transport)
    with pytest.raises(RagMcpError):
        client.call_tool("search_lessons", {"query": "q"})
    assert len(transport.calls) == 6  # exactly one retry, never a loop


# ---------------- 4) save_lesson mapping ------------------------------------------------

def test_save_lesson_maps_lists_and_drops_empty():
    transport = FakeTransport(
        _init_reply("s"), _NOTIFY_OK,
        _tool_reply("Lesson les-9 (status=draft, revision=1) saved as a "
                    "draft; it is searchable only after confirm_lesson."))
    client = _client(transport)
    result = client.save_lesson(
        title="T", context="C", solution="S",
        result=None, mistakes=None, source=None, author=None,
        kb=None, repo="", event_id="ev-1", confidence=None, ttl_seconds=0,
        tags=["auto-collected", " outcome:success ", ""],
        evidence=["https://example.com/a", "  ", None])
    args = transport.calls[-1][2]["params"]["arguments"]
    assert args == {"title": "T", "context": "C", "solution": "S",
                    "event_id": "ev-1", "ttl_seconds": 0,
                    "tags": "auto-collected,outcome:success",
                    "evidence": "https://example.com/a"}
    assert result == {"ok": True,
                      "text": ("Lesson les-9 (status=draft, revision=1) "
                               "saved as a draft; it is searchable only "
                               "after confirm_lesson."),
                      "id": "les-9", "status": "draft"}


def test_save_lesson_required_fields_only():
    transport = FakeTransport(
        _init_reply("s"), _NOTIFY_OK,
        _tool_reply("Lesson les-2 (status=draft, revision=1) saved as a draft."))
    client = _client(transport)
    client.save_lesson(title="T", context="C", solution="S")
    args = transport.calls[-1][2]["params"]["arguments"]
    assert args == {"title": "T", "context": "C", "solution": "S"}


@pytest.mark.parametrize("text,expected_id,expected_status", [
    ("Lesson les-1 (status=draft, revision=1) saved as a draft; it is "
     "searchable only after confirm_lesson.", "les-1", "draft"),
    ("Lesson les-1 (status=draft, revision=2) not created: a duplicate "
     "already exists in this area.", "les-1", "draft"),
    ("Lesson les-1 (status=stale, revision=2) returned unchanged "
     "(event_id match).", "les-1", "stale"),
])
def test_save_lesson_idempotent_answers_are_successes(text, expected_id,
                                                      expected_status):
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK, _tool_reply(text))
    client = _client(transport)
    result = client.save_lesson(title="T", context="C", solution="S")
    assert result == {"ok": True, "text": text, "id": expected_id,
                      "status": expected_status}


def test_save_lesson_unrecognized_text_is_still_ok():
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK,
                              _tool_reply("Lesson not found / not visible."))
    client = _client(transport)
    result = client.save_lesson(title="T", context="C", solution="S")
    assert result["ok"] is True
    assert result["id"] == ""
    assert result["status"] == ""


def test_save_lesson_unwraps_structured_content():
    rendered = ("Lesson les-7 (status=draft, revision=1) saved as a draft; "
                "it is searchable only after confirm_lesson.")
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK,
                              _structured_reply(rendered))
    client = _client(transport)
    result = client.save_lesson(title="T", context="C", solution="S")
    assert result == {"ok": True, "text": rendered,
                      "id": "les-7", "status": "draft"}


def test_save_lesson_structured_dict_fallback_is_json():
    body = {"jsonrpc": "2.0", "id": 1,
            "result": {"content": [],
                       "structuredContent": {"ok": True, "count": 2}}}
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK, _reply(body))
    client = _client(transport)
    result = client.save_lesson(title="T", context="C", solution="S")
    assert result["ok"] is True
    assert result["id"] == ""  # no rendered "Lesson <id>" line to match
    assert json.loads(result["text"]) == {"ok": True, "count": 2}


# ---------------- 5) search and feedback -------------------------------------------------

def test_search_lessons_maps_kwargs():
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK, _tool_reply("hits"))
    client = _client(transport)
    result = client.search_lessons(
        "lock timeout", top_k=5, max_tokens=1024, hybrid=True,
        kb="team-a", repo="org/app", min_confidence=0.5,
        tags=["t1", " t2 "], status=["draft"])
    args = transport.calls[-1][2]["params"]["arguments"]
    assert args == {"query": "lock timeout", "top_k": 5, "max_tokens": 1024,
                    "hybrid": True, "kb": "team-a", "repo": "org/app",
                    "min_confidence": 0.5, "tags": "t1,t2", "status": "draft"}
    assert result == {"ok": True, "text": "hits"}


def test_search_lessons_unwraps_structured_content():
    rendered = "3 confirmed lessons found (top score 0.81)."
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK,
                              _structured_reply(rendered))
    client = _client(transport)
    assert client.search_lessons("lock") == {"ok": True, "text": rendered}


def test_report_lesson_feedback_shape():
    transport = FakeTransport(_init_reply("s"), _NOTIFY_OK,
                              _tool_reply("recorded"))
    client = _client(transport)
    result = client.report_lesson_feedback("les-1", "helpful", note="n",
                                           agent="a")
    args = transport.calls[-1][2]["params"]["arguments"]
    assert args == {"lesson_id": "les-1", "outcome": "helpful", "note": "n",
                    "agent": "a"}
    assert result == {"ok": True, "text": "recorded"}
    # optional keys are dropped when None
    client.report_lesson_feedback("les-2", "neutral")
    args = transport.calls[-1][2]["params"]["arguments"]
    assert args == {"lesson_id": "les-2", "outcome": "neutral"}


# ---------------- 6) the urllib layer -----------------------------------------------------

class _FakeHttpResponse:
    """A minimal urlopen context-manager reply."""

    def __init__(self, status, headers, text):
        self.status = status
        self.headers = headers
        self._text = text

    def read(self):
        return self._text.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_raw_post_builds_the_request(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        captured["timeout"] = timeout
        return _FakeHttpResponse(
            200, {"Content-Type": "application/json"},
            '{"jsonrpc": "2.0", "id": 1, "result": {}}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = McpRagClient("http://mcp.test/mcp", _FAKE_KEY)
    status, headers, text = client._raw_post(
        "http://mcp.test/mcp",
        {"Accept": "application/json, text/event-stream",
         "Authorization": f"Bearer {_FAKE_KEY}"},
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"}, 5.0)
    assert status == 200
    assert text == '{"jsonrpc": "2.0", "id": 1, "result": {}}'
    req = captured["req"]
    assert req.full_url == "http://mcp.test/mcp"
    assert req.get_method() == "POST"
    assert captured["timeout"] == 5.0
    sent = {name.lower(): value for name, value in req.headers.items()}
    assert sent["content-type"] == "application/json"
    assert sent["accept"] == "application/json, text/event-stream"
    assert sent["authorization"] == f"Bearer {_FAKE_KEY}"
    assert json.loads(req.data.decode("utf-8"))["method"] == "initialize"


def test_raw_post_http_error_is_a_normal_reply(monkeypatch):
    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url, 400, "No valid session", {},
            io.BytesIO(b'{"error": "stale"}'))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = McpRagClient("http://mcp.test/mcp")
    status, headers, text = client._raw_post(
        "http://mcp.test/mcp", {}, {"x": 1}, 1.0)
    assert status == 400
    assert text == '{"error": "stale"}'
