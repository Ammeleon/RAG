"""Minimal MCP streamable-HTTP client for the RAG lessons tools (stdlib only).

The RAG MCP server exposes the agent-memory surface (``save_lesson``,
``search_lessons``, ``report_lesson_feedback``, ...) over streamable HTTP:
one ``initialize`` handshake, then ``tools/call`` per request. This client
is the bridge-side transport for ``LessonCollector``: it satisfies the
collector's client contract (``save_lesson(**kwargs)`` /
``search_lessons(query, **kwargs)``) while speaking MCP instead of REST, so
a CLI agent never needs the REST API to deliver lesson drafts.

Usage:
    from rag_mcp_client import McpRagClient

    client = McpRagClient("http://127.0.0.1:8081/mcp", api_key="...")
    print(client.save_lesson(title="...", context="...", solution="...",
                             tags=["auto-collected"], event_id="collector-x"))
    print(client.search_lessons("lock timeout", top_k=3))

The MCP tools take ``tags`` / ``evidence`` / ``status`` as ONE comma-
separated string (the server splits, trims, drops blanks, dedups in order),
while the collector produces lists: this client maps the lists to the comma
string. It answers the rendered text of the tool, wrapped in the
collector-compatible ``{"ok": True, "text": ..., "id": ..., "status": ...}``
shape; ``save_lesson`` treats the duplicate and the ``event_id``-match
answers as successes (server-side idempotency). Transport problems raise
``RagMcpError`` and never come back as ``ok=False`` -- the collector's own
backoff handles them. A stale session after a server restart (HTTP 400/404,
the documented failure mode of the in-memory MCP sessions) is recovered by
exactly one re-initialize + retry.

Standard library only; Python 3.9+; single-threaded (one CLI process, one
session per client). The API key is sent as ``Authorization: Bearer`` only
when configured and is never printed nor included in exception text.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MCP_URL = "http://127.0.0.1:8081/mcp"
DEFAULT_TIMEOUT = 30.0
MCP_PROTOCOL_VERSION = "2025-06-18"
CLIENT_NAME = "rag-lessons-bridge"
CLIENT_VERSION = "1.0.0"

# Statuses that count as "the notification was accepted": the streamable
# HTTP transport may answer a notification with 202 Accepted and no body.
_NOTIFICATION_OK = (200, 202, 204)

_SSE_DATA_RE = re.compile(r"^data:\s*(.*?)\s*$")

# The rendered save_lesson answer starts with one of:
#   Lesson <id> (status=<status>, revision=<n>) saved as a draft; ...
#   Lesson <id> (status=<status>, revision=<n>) not created: a duplicate ...
#   Lesson <id> (status=<status>, revision=<n>) returned unchanged (event_id match).
_LESSON_SAVED_RE = re.compile(r"^Lesson (\S+) \(status=([^,)]+)", re.MULTILINE)


class RagMcpError(RuntimeError):
    """Transport or tool error from the RAG MCP server."""


def _join_list(value: Any) -> str:
    """Map a list (or a string) to the ONE comma-separated MCP string.

    Items are stripped and blanks dropped. Known limitation: an item that
    itself contains a comma rides along as-is and the server splits it into
    two items (the collector's tags/links never contain commas).
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    items = []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            items.append(text)
    return ",".join(items)


def _content_text(result: dict) -> str:
    """Concatenate the text of every ``content[]`` element of a tool result."""
    parts = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
    return "\n".join(parts)


def _rpc_error_text(error) -> str:
    """Readable text of a JSON-RPC error object (message + short detail)."""
    if isinstance(error, dict):
        message = str(error.get("message", "") or "").strip()
        detail = str(error.get("data", "") or "").strip()
        text = f"{message}: {detail}" if detail else message
        return text[:300] or "unknown error"
    return str(error)[:300] or "unknown error"


def _rendered_text(value: Any) -> str:
    """Coerce a ``call_tool`` result into the tool's rendered text.

    The live RAG MCP server emits ``structuredContent`` next to the text
    blocks; for string-returning tools it is the scalar wrapper
    ``{"result": "<text>"}`` (the FastMCP shape). Unwrap that so the lessons
    surface keeps working with the rendered answer. Other dicts are
    serialized back to JSON; everything else is stringified as a last resort.
    """
    if isinstance(value, dict):
        inner = value.get("result")
        if isinstance(inner, str):
            return inner
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


class McpRagClient:
    """Stdlib MCP streamable-HTTP client for the RAG lesson tools.

    ``base_url`` falls back to ``RAG_MCP_URL`` (default
    ``http://127.0.0.1:8081/mcp``); ``api_key`` falls back to ``RAG_API_KEY``
    and is sent as ``Authorization: Bearer`` only when set. The MCP session
    is created lazily on the first call and re-created once when the server
    rejects the known session with 400/404 (restart failure mode).
    """

    def __init__(self, base_url: str | None = None,
                 api_key: str | None = None, *,
                 timeout: float = DEFAULT_TIMEOUT):
        self.base_url = (base_url or os.environ.get("RAG_MCP_URL")
                         or DEFAULT_MCP_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("RAG_API_KEY") or ""
        self.timeout = float(timeout)
        self._session_id = ""
        self._next_id = 1

    # -- transport -----------------------------------------------------------

    def _raw_post(self, url: str, headers: dict, data: dict,
                  timeout: float) -> tuple:
        """One HTTP POST; returns ``(status, headers, text)``.

        4xx/5xx come back as normal replies (the caller decides what a
        status means); only transport-level failures raise ``RagMcpError``.
        """
        body = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        for key, value in headers.items():
            req.add_header(key, value)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", "replace")
                return resp.status, resp.headers, text
        except urllib.error.HTTPError as exc:
            try:
                text = exc.read().decode("utf-8", "replace")
            except Exception:  # noqa: BLE001 - unreadable body; the code is enough
                text = ""
            return exc.code, exc.headers, text
        except (urllib.error.URLError, OSError) as exc:
            raise RagMcpError(f"cannot reach {url}: {exc}") from None

    def _headers(self) -> dict:
        headers = {"Accept": "application/json, text/event-stream"}
        if self._session_id:
            headers["mcp-session-id"] = self._session_id
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _parse_reply(headers, text: str):
        """Parse a JSON-RPC reply that may arrive as plain JSON or as SSE.

        With ``text/event-stream`` the payload sits in ``data: {...}`` lines
        and the last valid one wins (same as the reference clients); None
        when there is no parseable body.
        """
        if not text or not text.strip():
            return None
        content_type = ""
        try:
            content_type = str(headers.get("Content-Type", "") or "")
        except Exception:  # noqa: BLE001 - exotic header containers
            content_type = ""
        if "text/event-stream" in content_type:
            parsed = None
            for line in text.splitlines():
                match = _SSE_DATA_RE.match(line)
                if match:
                    try:
                        parsed = json.loads(match.group(1))
                    except json.JSONDecodeError:
                        continue  # skip keep-alive / non-JSON events
            return parsed
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def _next_payload_id(self) -> int:
        payload_id = self._next_id
        self._next_id += 1
        return payload_id

    def _ensure_session(self) -> None:
        """Run the MCP handshake: initialize + notifications/initialized."""
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_payload_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
            },
        }
        status, headers, text = self._raw_post(
            self.base_url, self._headers(), payload, self.timeout)
        if status != 200:
            raise RagMcpError(f"initialize failed: HTTP {status}")
        body = self._parse_reply(headers, text)
        if not isinstance(body, dict):
            raise RagMcpError("initialize: empty or unparseable reply")
        if body.get("error") is not None:
            raise RagMcpError(f"initialize: {_rpc_error_text(body['error'])}")
        if not isinstance(body.get("result"), dict):
            raise RagMcpError("initialize: response carries no 'result' object")
        try:
            self._session_id = str(headers.get("mcp-session-id", "") or "")
        except Exception:  # noqa: BLE001 - exotic header containers
            self._session_id = ""
        notify = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        status, _headers, _text = self._raw_post(
            self.base_url, self._headers(), notify, self.timeout)
        if status not in _NOTIFICATION_OK:
            raise RagMcpError(
                f"notifications/initialized failed: HTTP {status}")

    # -- tool calls ------------------------------------------------------------

    def call_tool(self, name: str, arguments: dict) -> Any:
        """Call one MCP tool; returns structuredContent or the rendered text.

        A JSON-RPC ``error`` or ``result.isError`` raises ``RagMcpError``
        with the server's text. A request with a known session that gets
        400/404 (stale after a server restart) re-initializes once and
        retries exactly once -- never in a loop.
        """
        if not self._session_id:
            self._ensure_session()
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_payload_id(),
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        status, headers, text = self._raw_post(
            self.base_url, self._headers(), payload, self.timeout)
        if status in (400, 404) and self._session_id:
            # documented failure mode: the server restarted and the in-memory
            # session is gone -> re-initialize once, retry, never loop
            self._session_id = ""
            self._ensure_session()
            status, headers, text = self._raw_post(
                self.base_url, self._headers(), payload, self.timeout)
        if status != 200:
            raise RagMcpError(f"tools/call {name}: HTTP {status}")
        body = self._parse_reply(headers, text)
        if not isinstance(body, dict):
            raise RagMcpError(f"tools/call {name}: empty or unparseable reply")
        if body.get("error") is not None:
            raise RagMcpError(
                f"tools/call {name}: {_rpc_error_text(body['error'])}")
        result = body.get("result")
        if not isinstance(result, dict):
            raise RagMcpError(
                f"tools/call {name}: response carries no 'result' object")
        if result.get("isError"):
            detail = _content_text(result) or "tool reported an error"
            raise RagMcpError(f"tools/call {name}: {detail[:500]}")
        structured = result.get("structuredContent")
        if structured is not None:
            return structured
        return _content_text(result)

    # -- lessons surface (collector-compatible) ----------------------------------

    def save_lesson(self, **kwargs) -> dict:
        """Deliver one lesson draft; collector-compatible result shape.

        Maps the collector payload to the MCP tool schema: None and empty
        strings are dropped, ``tags`` / ``evidence`` lists become ONE
        comma-separated string, the remaining fields ride as-is. Returns
        ``{"ok": True, "text": rendered, "id": ..., "status": ...}``; the
        duplicate and the ``event_id``-match answers are successes
        (server-side idempotency). Transport problems raise ``RagMcpError``
        (the collector backs off); ``ok=False`` is never returned here.
        """
        args: dict = {}
        for key in ("title", "context", "solution", "result", "mistakes",
                    "source", "author", "kb", "repo", "event_id"):
            value = kwargs.get(key)
            if value is None or value == "":
                continue
            args[key] = value
        for key in ("tags", "evidence"):
            joined = _join_list(kwargs.get(key))
            if joined:
                args[key] = joined
        if kwargs.get("confidence") is not None:
            args["confidence"] = kwargs["confidence"]
        if kwargs.get("ttl_seconds") is not None:
            args["ttl_seconds"] = kwargs["ttl_seconds"]
        text = _rendered_text(self.call_tool("save_lesson", args))
        match = _LESSON_SAVED_RE.search(text)
        return {"ok": True, "text": text,
                "id": match.group(1) if match else "",
                "status": match.group(2) if match else ""}

    def search_lessons(self, query: str, **kwargs) -> dict:
        """Search lessons via MCP; returns ``{"ok": True, "text": rendered}``.

        Note: through MCP the answer is the RENDERED text of the tool (the
        human/agent readable lesson listing), not the JSON hits of the REST
        ``/lessons/search``; a collector ``recall`` gets that text as-is.
        """
        args: dict = {"query": query}
        for key in ("top_k", "max_tokens", "hybrid", "kb", "repo",
                    "min_confidence"):
            value = kwargs.get(key)
            if value is not None:
                args[key] = value
        for key in ("tags", "status"):
            joined = _join_list(kwargs.get(key))
            if joined:
                args[key] = joined
        text = _rendered_text(self.call_tool("search_lessons", args))
        return {"ok": True, "text": text}

    def report_lesson_feedback(self, lesson_id: str, outcome: str,
                               note: str | None = None,
                               agent: str | None = None) -> dict:
        """Report how re-applying a lesson went; ``{"ok": True, "text": ...}``."""
        args: dict = {"lesson_id": lesson_id, "outcome": outcome}
        if note is not None:
            args["note"] = note
        if agent is not None:
            args["agent"] = agent
        text = _rendered_text(self.call_tool("report_lesson_feedback", args))
        return {"ok": True, "text": text}
