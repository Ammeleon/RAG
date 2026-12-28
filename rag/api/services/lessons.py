"""The Agent Memory service: lessons learned over REST (ADR-0004).

Five operations -- save, search, update, confirm, invalidate -- on the
versioned JSON lessons store (``rag.lessons`` is the core; this module is the
api-service layer around it). Design notes:

- the JSON file is the single source of truth and the api is its single
  writer: every mutation takes a process-level lock, re-reads the file under
  the lock (no cache), applies one pure core function and writes the file
  back atomically (``save_store``: validate + tmp + ``os.replace`` + ``.bak``);
- the dense ``lessons`` collection is only a search accelerator: points are
  upserted on the confirm transition and deleted on invalidation, best
  effort (a vector store outage degrades the dense channel to the in-process
  BM25 channel and is journaled, it never fails a request or the startup);
- rights (ADR-0004): search needs ``read``, save/update ``write``, confirm
  ``confirm``, invalidate ``revoke``; a key without the right gets a 403
  (``RightError`` is a ``ScopeError`` subclass, the existing handlers work);
- visibility: a record is issued only to a principal that may see it
  (``lessons.visible``); an unknown OR invisible id is ``200
  {"ok": false, "found": false}`` -- never a 404 (the /documents principle:
  the existence of a foreign record is not disclosed);
- settings (``LESSONS_FILE``/``LESSONS_COLLECTION``/``LESSONS_SIM_THRESHOLD``)
  and the store seams (``deps.STORE``/``deps.get_model``) are read at call
  time, so tests can patch them per request;
- journaling: every operation produces one ``lesson_*`` event with the
  principal NAME (secret-free) and the ``request_id``; record content never
  reaches the journal (ids, statuses and counts only; the search query goes
  as a scrubbed preview like the main search).
"""
import threading
import time
import uuid

from fastapi import HTTPException

from rag import acl, chunking, config, events, lexical, lessons
from rag.api import deps, settings

# The single-writer lock (ADR-0004): the api service is the only writer of
# the lessons file; a mutation holds the lock across read-modify-write. The
# file writes are atomic (tmp + os.replace), so concurrent readers (search)
# need no lock -- they always see a complete state.
_LOCK = threading.Lock()

# The lesson fields the token budget counts and the dense vector represents
# (the core content; metadata like author/confidence stays out of the count).
_TEXT_FIELDS = ("title", "context", "solution", "result", "mistakes")

# The fields the server-side secret re-check covers (every text the client
# controls: the core content, the origin label, the author and the list
# items; the lifecycle/metadata fields are server-owned).
_SECRET_CHECK_FIELDS = ("title", "context", "solution", "result", "mistakes",
                        "source", "author")
# The reuse-feedback outcomes (the /lessons/feedback contract): the agent
# that re-applied a lesson reports how it went; the lesson status NEVER
# changes from a report (an explicit confirmation stays the only path).
FEEDBACK_OUTCOMES = ("helpful", "not_helpful", "neutral")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _lesson_text(rec: dict) -> str:
    """The lesson content text: budget counting and dense embedding share it."""
    return "\n".join(str(rec.get(field) or "") for field in _TEXT_FIELDS)


def _clean(value):
    """A stripped string or None (an empty/blank value counts as absent)."""
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def _secret_violations(rec: dict) -> list:
    """The NAMES of the record fields that still carry secret-like values.

    The server-side re-check of the automatic-collection contract: the client
    scrubs secrets and personal data before sending (its duty), the server
    verifies. Only field names are reported -- the matched content never
    leaves this function, so the rejection message cannot leak the secret.
    """
    out = []
    for field in _SECRET_CHECK_FIELDS:
        if lessons.secret_value_count(rec.get(field)) > 0:
            out.append(field)
    for field in ("tags", "evidence"):
        for item in rec.get(field) or []:
            if lessons.secret_value_count(item) > 0:
                out.append(f"{field}[]")
                break
    return out


def _load() -> dict:
    """The lessons store as ``{id: record}``; a broken file is a 503.

    The startup hook already failed fast on a corrupt file, so this path
    covers a file that broke AFTER the start (external edit): the request
    fails with 503, never with a silently wrong store.
    """
    try:
        return lessons.load_store(settings.LESSONS_FILE)
    except lessons.LessonStoreError as e:
        raise HTTPException(
            status_code=503, detail=f"lessons store unavailable: {e}") from None


def _save_store(store: dict) -> None:
    """Atomic write of the whole store; a validation/IO failure is a 503."""
    try:
        lessons.save_store(store, settings.LESSONS_FILE)
    except lessons.LessonStoreError as e:
        raise HTTPException(
            status_code=503, detail=f"lessons store unavailable: {e}") from None


def _journal(operation: str, request_id: str, channel: str, principal,
             ok: bool, error: str | None = None, **fields) -> None:
    """One ``lesson_*`` journal event per operation (metadata only: no record
    content, the principal NAME instead of the secret). ``append_event`` never
    raises, so journaling can not break a request."""
    event = {
        "type": operation,
        "request_id": request_id,
        "channel": channel,
        "principal": principal.name if principal is not None else None,
        "ok": ok,
        "error": error,
    }
    event.update(fields)
    events.append_event("api", event)


def _journal_warning(operation: str, message: str,
                     request_id: str | None = None, principal=None) -> None:
    """An ``error``-type event for a degraded (but successful) operation."""
    events.append_event("api", {
        "type": "error",
        "component": "api",
        "operation": operation,
        "source": None,
        "message": deps.redact(str(message))[:300],
        "request_id": request_id,
        "principal": principal.name if principal is not None else None,
    })


# ---------------------------------------------------------------------------
# Scope rules (ADR-0004: the access area of a record is kb + repo)
# ---------------------------------------------------------------------------


def _resolve_save_scope(principal, kb, repo) -> tuple:
    """The (kb, repo) values a new record is created with.

    An explicit value outside the principal's scope is a ``ScopeError`` (403,
    decided before any storage read). A restricted dimension WITHOUT an
    explicit value is completed by the server only when the key allows
    exactly one value there; a multi-valued scope demands an explicit value
    (the silent substitution of a multi-valued scope is forbidden).
    """
    acl.check_scope(principal, {"kb": kb, "repo": repo})
    out = [kb, repo]
    for index, dim in enumerate(("kb", "repo")):
        allowed = getattr(principal, dim, None)
        if allowed is None or out[index] is not None:
            continue
        if len(allowed) == 1:
            out[index] = allowed[0]
        else:
            raise HTTPException(
                status_code=400,
                detail=f"explicit {dim} required: the key allows several "
                       f"{dim} values; state one explicitly")
    return out[0], out[1]


def _norm_filter(raw):
    """A search filter value (kb/repo): None (absent) or a list of strings."""
    if raw is None:
        return None
    values = [raw] if isinstance(raw, str) else raw
    if not isinstance(values, list) or not all(
            isinstance(v, str) and v.strip() for v in values):
        raise HTTPException(
            status_code=400,
            detail="kb/repo filters must be strings or lists of strings")
    out = [v.strip() for v in values if v.strip()]
    return out or None


def _norm_statuses(raw) -> tuple:
    """The requested statuses: absent -> (confirmed,); a string or a list.

    An unknown status name is a 400 (the contract carries the four core
    statuses); a debug list (draft/stale/revoked) is honoured but the
    issuance stays limited to what the principal may see.
    """
    if raw is None:
        return (lessons.STATUS_CONFIRMED,)
    values = [raw] if isinstance(raw, str) else raw
    if not isinstance(values, list) or not values:
        raise HTTPException(
            status_code=400,
            detail="status must be a status name or a non-empty list")
    out: list[str] = []
    for v in values:
        if not isinstance(v, str) or v.strip() not in lessons.STATUSES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown status {v!r} (allowed: {list(lessons.STATUSES)})")
        name = v.strip()
        if name not in out:
            out.append(name)
    return tuple(out)


# ---------------------------------------------------------------------------
# The dense accelerator (best effort: JSON is the truth, the collection is not)
# ---------------------------------------------------------------------------


def _point_payload(rec: dict) -> dict:
    """The dense point payload: the scope fields + status (ADR-0004)."""
    return {"kb": rec.get("kb"), "repo": rec.get("repo"),
            "status": rec.get("status")}


def _upsert_point(rec: dict, request_id: str | None = None,
                  principal=None) -> None:
    """Best-effort dense point upsert (the confirm transition). Never raises:
    a vector store outage degrades the dense channel and is journaled."""
    try:
        vector = list(deps.get_model().embed([_lesson_text(rec)]))[0]
        deps.STORE.upsert_points(settings.LESSONS_COLLECTION, [{
            "id": rec["id"],
            "vector": [float(x) for x in vector],
            "payload": _point_payload(rec),
        }])
    except Exception as e:
        _journal_warning("lessons_point_sync",
                         f"lessons dense point upsert failed for "
                         f"{rec.get('id')!r}: {e}",
                         request_id=request_id, principal=principal)


def _delete_point(rid: str, request_id: str | None = None,
                  principal=None) -> None:
    """Best-effort dense point deletion (the invalidation transition)."""
    try:
        deps.STORE.delete_ids(settings.LESSONS_COLLECTION, [rid])
    except Exception as e:
        _journal_warning("lessons_point_sync",
                         f"lessons dense point delete failed for {rid!r}: {e}",
                         request_id=request_id, principal=principal)


def _ensure_collection() -> None:
    """Guarantee the lessons collection exists (created on demand). Best
    effort: a store outage or a dimension mismatch is journaled, never fatal
    (the dense channel degrades to the in-process BM25 channel)."""
    name = settings.LESSONS_COLLECTION
    try:
        deps.STORE.collection_info(name)
        return
    except Exception:
        pass  # missing (or unreachable): try to create it below
    try:
        deps.STORE.create_collection(name, config.EMBED_DIM)
    except Exception as e:
        _journal_warning("lessons_collection",
                         f"lessons collection {name!r} could not be created: {e}")


def _reconcile_points(store: dict) -> None:
    """Re-upsert the points of the confirmed, non-expired records.

    Self-healing after a lost collection or a failed transition upsert: the
    JSON file is the truth, so the accelerator can always be rebuilt from it.
    Additive only (stray points of revoked records are harmless: the search
    validates every dense hit against the file before issuing it).
    """
    confirmed = [r for r in store.values()
                 if isinstance(r, dict)
                 and r.get("status") == lessons.STATUS_CONFIRMED
                 and not lessons.is_expired(r)]
    if not confirmed:
        return
    vectors = deps.get_model().embed([_lesson_text(r) for r in confirmed])
    points = [{"id": r["id"], "vector": [float(x) for x in v],
               "payload": _point_payload(r)}
              for r, v in zip(confirmed, vectors)]
    deps.STORE.upsert_points(settings.LESSONS_COLLECTION, points)


def ensure_ready() -> None:
    """Startup preparation of the lessons surface; never raises.

    Called from the api startup hook (feature on only): the dense collection
    guarantee plus the point reconcile. A vector store failure degrades the
    dense channel -- the service keeps running (JSON is the truth).
    """
    try:
        store = lessons.load_store(settings.LESSONS_FILE)
    except lessons.LessonStoreError:
        return  # the startup hook already failed fast on a broken file
    try:
        _ensure_collection()
        _reconcile_points(store)
    except Exception as e:
        _journal_warning("lessons_startup",
                         f"lessons accelerator preparation failed: {e}")


# ---------------------------------------------------------------------------
# POST /lessons -- save a lesson (draft)
# ---------------------------------------------------------------------------


def _save(req, principal) -> dict:
    kb = _clean(req.kb)
    repo = _clean(req.repo)
    kb, repo = _resolve_save_scope(principal, kb, repo)
    rec = lessons.new_record(
        title=req.title, context=req.context, solution=req.solution,
        result=req.result, mistakes=req.mistakes, tags=req.tags,
        source=req.source, evidence=req.evidence, author=req.author,
        kb=kb, repo=repo, confidence=req.confidence,
        ttl_seconds=req.ttl_seconds, event_id=req.event_id)
    # the server-side secret re-check (the automatic-collection contract):
    # the client scrubs before sending, the server rejects a record that
    # still carries secret-like values -- field NAMES only, never content
    violations = _secret_violations(rec)
    if violations:
        raise lessons.LessonValidationError(
            "secret-like content detected in fields: "
            + ", ".join(sorted(violations))
            + "; scrub secrets (and personal data) before saving the lesson")
    with _LOCK:
        store = _load()
        # the visibility-filtered view: an idempotency or duplicate match on
        # an INVISIBLE record must not disclose its existence
        visible = {rid: r for rid, r in store.items()
                   if lessons.visible(r, principal)}
        scope = lessons.scope_key(rec)
        if rec.get("event_id"):
            existing = lessons.find_by_event(visible, rec["event_id"], scope)
            if existing is not None:
                # idempotent re-delivery: the existing record is returned,
                # nothing is created (ADR-0004 save idempotency)
                return {"ok": True, "id": existing["id"],
                        "status": existing["status"],
                        "revision": existing["revision"], "created": False,
                        "duplicate": False, "possible_duplicates": [],
                        "contradictions": 0}
        existing = lessons.find_duplicate(visible, rec)
        if existing is not None:
            # same access area + same content hash: duplicate, no second record
            return {"ok": True, "id": existing["id"],
                    "status": existing["status"],
                    "revision": existing["revision"], "created": False,
                    "duplicate": True, "possible_duplicates": [],
                    "contradictions": 0}
        # the LLM-free near-duplicate heuristic: same scope, different hash,
        # Jaccard over the main text >= the threshold. Both records are kept;
        # the flag only binds them for review (a confirmed record is never
        # overwritten automatically).
        dups = lessons.possible_duplicates(
            rec, list(visible.values()),
            threshold=settings.LESSONS_SIM_THRESHOLD)
        if dups:
            rec["possible_duplicate"] = True
        # the contradiction review links (the automatic-collection contract):
        # a draft stating the same problem as a confirmed lesson with a
        # DIFFERENT fix is linked for review; both records stay untouched
        contra = lessons.contradicting_records(
            rec, list(visible.values()),
            problem_threshold=settings.LESSONS_CONTRADICTION_PROBLEM_SIM,
            solution_threshold=settings.LESSONS_CONTRADICTION_SOL_SIM,
            limit=settings.LESSONS_CONTRADICTION_LIMIT)
        if contra:
            rec["contradictions"] = contra
        store[rec["id"]] = rec
        _save_store(store)
    return {"ok": True, "id": rec["id"], "status": rec["status"],
            "revision": rec["revision"], "created": True, "duplicate": False,
            "possible_duplicates": [{"id": d["id"], "title": d["title"]}
                                    for d in dups],
            "contradictions": len(contra)}


def save_lesson(req, channel: str = "api", principal=None) -> dict:
    """The journal wrapper of :func:`_save` (one ``lesson_save`` event)."""
    request_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    try:
        acl.check_right(principal, "write")
        result = _save(req, principal)
    except acl.ScopeError as e:
        _journal("lesson_save", request_id, channel, principal, False, str(e))
        raise HTTPException(status_code=403, detail=str(e)) from None
    except lessons.LessonValidationError as e:
        _journal("lesson_save", request_id, channel, principal, False, str(e))
        raise HTTPException(status_code=400, detail=str(e)) from None
    except HTTPException as e:
        _journal("lesson_save", request_id, channel, principal, False,
                 str(e.detail))
        raise
    except Exception as e:
        _journal("lesson_save", request_id, channel, principal, False,
                 str(e)[:300])
        raise
    _journal("lesson_save", request_id, channel, principal, True, None,
             duration_ms=round((time.monotonic() - started) * 1000, 1),
             lesson_id=result.get("id"), status=result.get("status"),
             revision=result.get("revision"), created=result.get("created"),
             duplicate=result.get("duplicate"),
             possible_duplicates=len(result.get("possible_duplicates") or []),
             contradictions=result.get("contradictions", 0))
    result["request_id"] = request_id
    return result


# ---------------------------------------------------------------------------
# POST /lessons/search -- hybrid search over the confirmed experience
# ---------------------------------------------------------------------------


def _dense_filter(principal, kb, repo) -> dict:
    """The forced clauses of the dense query: the key scope, ``status=
    confirmed`` (the collection only ever holds confirmed records) and the
    request's kb/repo narrowing. Everything else (visibility, TTL, tags,
    min_confidence) is validated against the JSON store after the merge: the
    file is the truth, a decayed point can never leak or misissue."""
    clauses = list(acl.principal_clauses(principal)) if principal is not None \
        else []
    clauses.append({"key": "status",
                    "match": {"value": lessons.STATUS_CONFIRMED}})
    if kb:
        clauses.append({"key": "kb", "match": {"any": kb}})
    if repo:
        clauses.append({"key": "repo", "match": {"any": repo}})
    return {"must": clauses}


def _search(req, request_id: str, principal) -> dict:
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query is empty")
    statuses = _norm_statuses(req.status)
    top_k = max(1, min(req.top_k, 20))
    budget = min(req.max_tokens or config.MAX_CONTEXT_TOKENS,
                 config.MAX_CONTEXT_TOKENS)
    kb = _norm_filter(req.kb)
    repo = _norm_filter(req.repo)
    # an explicit out-of-scope filter is a 403 (the owner rejected the silent
    # empty result), decided before any storage read
    acl.check_scope(principal, {"kb": kb, "repo": repo})

    store = _load()
    # the visible corpus in the requested statuses: TTL-expired records stay
    # in the file but are excluded from issuance (ADR-0004)
    corpus = []
    for rec in store.values():
        if not lessons.visible(rec, principal):
            continue
        if rec.get("status") not in statuses:
            continue
        if lessons.is_expired(rec):
            continue
        if kb is not None and rec.get("kb") not in kb:
            continue
        if repo is not None and rec.get("repo") not in repo:
            continue
        if req.tags and not (set(rec.get("tags") or []) & set(req.tags)):
            continue
        if req.min_confidence is not None:
            conf = rec.get("confidence")
            if conf is None or conf < req.min_confidence:
                continue
        corpus.append(rec)
    by_id = {r["id"]: r for r in corpus}

    # 1) dense channel: the lessons collection, the same embedding model,
    # the forced scope + status clauses. Any failure degrades to the lexical
    # channel (ADR-0004: index decay never becomes a leak or a lost record).
    dense_ids: list[str] = []
    dense_scores: dict[str, float] = {}
    dense_ranks: dict[str, int] = {}
    if lessons.STATUS_CONFIRMED in statuses:
        try:
            vector = list(deps.get_model().embed([query]))[0]
            fetch = min(max(top_k * settings.SEARCH_FETCH_MULT,
                            settings.SEARCH_FETCH_MIN), 256)
            res = deps.STORE.dense_search(
                settings.LESSONS_COLLECTION, [float(x) for x in vector],
                _dense_filter(principal, kb, repo), fetch)
            for rank, h in enumerate(res.get("result", []), start=1):
                pid = str(h.get("id"))
                if pid in dense_scores:
                    continue  # dedup: the first (best-scored) position wins
                dense_ids.append(pid)
                dense_scores[pid] = h.get("score", 0.0)
                dense_ranks[pid] = rank
        except Exception as e:
            message = f"lessons dense channel degraded: {str(e)[:300]}"
            print(f"[lessons] {message}", flush=True)
            _journal_warning("lessons_dense", message, request_id=request_id,
                             principal=principal)

    # 2) lexical channel: in-process BM25 over the visible corpus (no sparse
    # mirror: the lesson corpus is small and identical on both backends)
    want_hybrid = req.hybrid if req.hybrid is not None else True
    lex_ids: list[str] = []
    lex_ranks: dict[str, int] = {}
    if want_hybrid:
        ranked = lessons.bm25_rank(corpus, query, limit=len(corpus))
        for rank, (rid, _score) in enumerate(ranked, start=1):
            lex_ids.append(rid)
            lex_ranks[rid] = rank

    # 3) RRF merge (the same constants as the main search)
    rrf = lexical.rrf_scores(
        dense_ids, lex_ids, (settings.RRF_K_DENSE, settings.RRF_K_LEX),
        (1.0, settings.LEX_WEIGHT))
    merged_ids = sorted(set(dense_ids) | set(lex_ids),
                        key=lambda i: (-rrf.get(i, 0.0), i))

    # 4) token budget: a hit that does not fit is SKIPPED (ADR-0004; the
    # /search first-hit truncation does not apply to lessons)
    enc = chunking.get_encoding()
    used = 0
    results = []
    for rid in merged_ids:
        rec = by_id.get(rid)
        if rec is None:
            continue  # a stray/decayed dense point: the file is the truth
        text = _lesson_text(rec)
        tokens = len(enc.encode_ordinary(text))
        if used + tokens > budget:
            continue
        used += tokens
        results.append({
            "rank": len(results) + 1,
            "id": rid,
            "score": round(dense_scores.get(rid, 0.0), 6),
            "rrf": round(rrf.get(rid, 0.0), 6),
            "dense_rank": dense_ranks.get(rid, 0),
            "lex_rank": lex_ranks.get(rid, 0),
            "title": rec.get("title", ""),
            "status": rec.get("status"),
            "revision": rec.get("revision"),
            "tags": rec.get("tags") or [],
            "kb": rec.get("kb"),
            "repo": rec.get("repo"),
            "source": rec.get("source", ""),
            "evidence": rec.get("evidence") or [],
            "author": rec.get("author", ""),
            "confidence": rec.get("confidence"),
            "created_at": rec.get("created_at"),
            "updated_at": rec.get("updated_at"),
            "expires_at": rec.get("expires_at"),
            "context": rec.get("context", ""),
            "solution": rec.get("solution", ""),
            "result": rec.get("result", ""),
            "mistakes": rec.get("mistakes", ""),
            "tokens": tokens,
        })
        if len(results) >= top_k:
            break

    return {
        "query": req.query,
        "results": results,
        "tokens": used,
        "budget": budget,
        "hybrid": bool(lex_ids),
        "dense_hits": len(dense_ids),
        "lexical_hits": len(lex_ids),
        "merged": len(merged_ids),
    }


def search_lessons(req, channel: str = "api", principal=None) -> dict:
    """The journal wrapper of :func:`_search` (one ``lesson_search`` event)."""
    request_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    try:
        acl.check_right(principal, "read")
        result = _search(req, request_id, principal)
    except acl.ScopeError as e:
        _journal("lesson_search", request_id, channel, principal, False,
                 str(e), query_preview=events.preview(req.query or ""))
        raise HTTPException(status_code=403, detail=str(e)) from None
    except lessons.LessonValidationError as e:
        _journal("lesson_search", request_id, channel, principal, False,
                 str(e), query_preview=events.preview(req.query or ""))
        raise HTTPException(status_code=400, detail=str(e)) from None
    except HTTPException as e:
        _journal("lesson_search", request_id, channel, principal, False,
                 str(e.detail), query_preview=events.preview(req.query or ""))
        raise
    except Exception as e:
        _journal("lesson_search", request_id, channel, principal, False,
                 str(e)[:300], query_preview=events.preview(req.query or ""))
        raise
    _journal("lesson_search", request_id, channel, principal, True, None,
             duration_ms=round((time.monotonic() - started) * 1000, 1),
             query_preview=events.preview(req.query or ""),
             results=len(result["results"]), tokens=result["tokens"],
             hybrid=result["hybrid"])
    result["request_id"] = request_id
    return result


# ---------------------------------------------------------------------------
# POST /lessons/update -- a new revision of a draft/stale record
# ---------------------------------------------------------------------------


def _update(req, principal) -> dict:
    rid = _clean(req.id)
    if not rid:
        raise HTTPException(status_code=400, detail="id is required")
    # only the fields the client SET explicitly are replaced (an explicit
    # null of a required field is a core validation error -> 400)
    changes = req.model_dump(exclude_unset=True, exclude={"id"})
    if not changes:
        raise HTTPException(status_code=400, detail="no fields to update")
    with _LOCK:
        store = _load()
        rec = store.get(rid)
        if rec is None or not lessons.visible(rec, principal):
            # unknown OR invisible: the same answer (the /documents principle)
            return {"ok": False, "found": False}
        try:
            new_rec = lessons.update_record(rec, changes)
        except lessons.LessonConflict as e:
            raise HTTPException(status_code=409, detail=str(e)) from None
        # the server-side secret re-check covers revisions too
        violations = _secret_violations(new_rec)
        if violations:
            raise lessons.LessonValidationError(
                "secret-like content detected in fields: "
                + ", ".join(sorted(violations))
                + "; scrub secrets (and personal data) before updating the "
                  "lesson")
        # the contradiction links follow the new content (recomputed, the
        # stale links of the previous revision must not survive it)
        others = [r for other_id, r in store.items()
                  if other_id != rid and lessons.visible(r, principal)]
        contra = lessons.contradicting_records(
            new_rec, others,
            problem_threshold=settings.LESSONS_CONTRADICTION_PROBLEM_SIM,
            solution_threshold=settings.LESSONS_CONTRADICTION_SOL_SIM,
            limit=settings.LESSONS_CONTRADICTION_LIMIT)
        if contra:
            new_rec["contradictions"] = contra
        else:
            new_rec.pop("contradictions", None)
        store[rid] = new_rec
        _save_store(store)
    return {"ok": True, "id": new_rec["id"], "revision": new_rec["revision"]}


def update_lesson(req, channel: str = "api", principal=None) -> dict:
    """The journal wrapper of :func:`_update` (one ``lesson_update`` event)."""
    request_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    try:
        acl.check_right(principal, "write")
        result = _update(req, principal)
    except acl.ScopeError as e:
        _journal("lesson_update", request_id, channel, principal, False,
                 str(e), lesson_id=_clean(req.id))
        raise HTTPException(status_code=403, detail=str(e)) from None
    except lessons.LessonValidationError as e:
        _journal("lesson_update", request_id, channel, principal, False,
                 str(e), lesson_id=_clean(req.id))
        raise HTTPException(status_code=400, detail=str(e)) from None
    except HTTPException as e:
        _journal("lesson_update", request_id, channel, principal, False,
                 str(e.detail), lesson_id=_clean(req.id))
        raise
    except Exception as e:
        _journal("lesson_update", request_id, channel, principal, False,
                 str(e)[:300], lesson_id=_clean(req.id))
        raise
    _journal("lesson_update", request_id, channel, principal, True, None,
             duration_ms=round((time.monotonic() - started) * 1000, 1),
             lesson_id=result.get("id"), revision=result.get("revision"),
             found=result.get("found", True))
    result["request_id"] = request_id
    return result


# ---------------------------------------------------------------------------
# POST /lessons/confirm -- the explicit confirmation step (right: confirm)
# ---------------------------------------------------------------------------


def _confirm(req, principal) -> dict:
    rid = _clean(req.id)
    if not rid:
        raise HTTPException(status_code=400, detail="id is required")
    with _LOCK:
        store = _load()
        rec = store.get(rid)
        if rec is None or not lessons.visible(rec, principal):
            return {"ok": False, "found": False}
        try:
            new_rec = lessons.confirm_record(rec)
        except lessons.LessonConflict as e:
            raise HTTPException(status_code=409, detail=str(e)) from None
        store[rid] = new_rec
        _save_store(store)
    # the confirm transition indexes the record (best effort, outside the
    # file lock: the JSON is already the truth at this point)
    _upsert_point(new_rec)
    return {"ok": True, "id": new_rec["id"], "status": new_rec["status"]}


def confirm_lesson(req, channel: str = "api", principal=None) -> dict:
    """The journal wrapper of :func:`_confirm` (one ``lesson_confirm`` event;
    every status change is an audit fact with the principal and the time)."""
    request_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    try:
        acl.check_right(principal, "confirm")
        result = _confirm(req, principal)
    except acl.ScopeError as e:
        _journal("lesson_confirm", request_id, channel, principal, False,
                 str(e), lesson_id=_clean(req.id))
        raise HTTPException(status_code=403, detail=str(e)) from None
    except lessons.LessonValidationError as e:
        _journal("lesson_confirm", request_id, channel, principal, False,
                 str(e), lesson_id=_clean(req.id))
        raise HTTPException(status_code=400, detail=str(e)) from None
    except HTTPException as e:
        _journal("lesson_confirm", request_id, channel, principal, False,
                 str(e.detail), lesson_id=_clean(req.id))
        raise
    except Exception as e:
        _journal("lesson_confirm", request_id, channel, principal, False,
                 str(e)[:300], lesson_id=_clean(req.id))
        raise
    _journal("lesson_confirm", request_id, channel, principal, True, None,
             duration_ms=round((time.monotonic() - started) * 1000, 1),
             lesson_id=result.get("id"), status=result.get("status"),
             found=result.get("found", True))
    result["request_id"] = request_id
    return result


# ---------------------------------------------------------------------------
# POST /lessons/invalidate -- withdrawal (right: revoke)
# ---------------------------------------------------------------------------


def _invalidate(req, principal) -> dict:
    rid = _clean(req.id)
    if not rid:
        raise HTTPException(status_code=400, detail="id is required")
    status = _clean(req.status) or lessons.STATUS_REVOKED
    with _LOCK:
        store = _load()
        rec = store.get(rid)
        if rec is None or not lessons.visible(rec, principal):
            return {"ok": False, "found": False}
        try:
            new_rec = lessons.invalidate_record(rec, status=status,
                                                reason=req.reason)
        except lessons.LessonValidationError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        store[rid] = new_rec
        _save_store(store)
    # the invalidation transition de-indexes the record (best effort; the
    # delete is idempotent, so a draft/stale record without a point is fine)
    _delete_point(new_rec["id"])
    return {"ok": True, "id": new_rec["id"], "status": new_rec["status"]}


def invalidate_lesson(req, channel: str = "api", principal=None) -> dict:
    """The journal wrapper of :func:`_invalidate` (one ``lesson_invalidate``
    event: the withdrawal is an audit fact with the principal and the time)."""
    request_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    try:
        acl.check_right(principal, "revoke")
        result = _invalidate(req, principal)
    except acl.ScopeError as e:
        _journal("lesson_invalidate", request_id, channel, principal, False,
                 str(e), lesson_id=_clean(req.id))
        raise HTTPException(status_code=403, detail=str(e)) from None
    except lessons.LessonValidationError as e:
        _journal("lesson_invalidate", request_id, channel, principal, False,
                 str(e), lesson_id=_clean(req.id))
        raise HTTPException(status_code=400, detail=str(e)) from None
    except HTTPException as e:
        _journal("lesson_invalidate", request_id, channel, principal, False,
                 str(e.detail), lesson_id=_clean(req.id))
        raise
    except Exception as e:
        _journal("lesson_invalidate", request_id, channel, principal, False,
                 str(e)[:300], lesson_id=_clean(req.id))
        raise
    _journal("lesson_invalidate", request_id, channel, principal, True, None,
             duration_ms=round((time.monotonic() - started) * 1000, 1),
             lesson_id=result.get("id"), status=result.get("status"),
             found=result.get("found", True))
    result["request_id"] = request_id
    return result


# ---------------------------------------------------------------------------
# POST /lessons/contradictions -- the review queue (right: confirm)
# ---------------------------------------------------------------------------


def _contradictions_report(req, principal) -> dict:
    """The editable records whose content contradicts a confirmed lesson.

    The review surface of the automatic-collection contract: every visible
    ``draft``/``stale`` record carrying ``contradictions`` links, with the
    linked confirmed records resolved (both sides, evidence and version
    tokens) so an authorized reviewer can decide without extra calls. The
    report is self-contained: the draft texts AND the linked fixes travel
    with the items. Oldest updated first (a review backlog must not starve).
    """
    kb = _norm_filter(req.kb)
    repo = _norm_filter(req.repo)
    acl.check_scope(principal, {"kb": kb, "repo": repo})
    limit = max(1, min(req.limit or 20, 50))
    store = _load()
    items = []
    for rec in store.values():
        if not isinstance(rec, dict) or not lessons.visible(rec, principal):
            continue
        if rec.get("status") not in (lessons.STATUS_DRAFT,
                                     lessons.STATUS_STALE):
            continue  # the review queue holds editable records only
        links_in = rec.get("contradictions")
        if not links_in:
            continue
        if kb is not None and rec.get("kb") not in kb:
            continue
        if repo is not None and rec.get("repo") not in repo:
            continue
        links = []
        for link in links_in:
            other = store.get(link.get("id"))
            if not isinstance(other, dict) \
                    or not lessons.visible(other, principal):
                continue  # linked record gone or invisible: nothing to review
            links.append({
                "id": other.get("id"), "title": other.get("title", ""),
                "status": other.get("status"),
                "revision": other.get("revision"),
                "updated_at": other.get("updated_at"),
                "expires_at": other.get("expires_at"),
                "expired": lessons.is_expired(other),
                "solution": other.get("solution", ""),
                "similarity": link.get("similarity"),
                "versions_mine": link.get("versions_mine") or [],
                "versions_other": link.get("versions_other") or [],
            })
        if not links:
            continue
        items.append({
            "id": rec.get("id"), "title": rec.get("title", ""),
            "status": rec.get("status"), "revision": rec.get("revision"),
            "updated_at": rec.get("updated_at"),
            "context": rec.get("context", ""),
            "solution": rec.get("solution", ""),
            "result": rec.get("result", ""),
            "mistakes": rec.get("mistakes", ""),
            "tags": rec.get("tags") or [],
            "evidence": rec.get("evidence") or [],
            "kb": rec.get("kb"), "repo": rec.get("repo"),
            "contradictions": links,
        })
    items.sort(key=lambda d: (str(d.get("updated_at") or ""),
                              str(d.get("id") or "")))
    return {"ok": True, "items": items[:limit], "count": len(items)}


def contradictions_report(req, channel: str = "api", principal=None) -> dict:
    """The journal wrapper of :func:`_contradictions_report` (one
    ``lesson_contradictions`` event; counts only, never record content)."""
    request_id = uuid.uuid4().hex[:12]
    try:
        acl.check_right(principal, "confirm")
        result = _contradictions_report(req, principal)
    except acl.ScopeError as e:
        _journal("lesson_contradictions", request_id, channel, principal,
                 False, str(e))
        raise HTTPException(status_code=403, detail=str(e)) from None
    except HTTPException as e:
        _journal("lesson_contradictions", request_id, channel, principal,
                 False, str(e.detail))
        raise
    except Exception as e:
        _journal("lesson_contradictions", request_id, channel, principal,
                 False, str(e)[:300])
        raise
    _journal("lesson_contradictions", request_id, channel, principal, True,
             None, items=len(result["items"]), total=result["count"])
    result["request_id"] = request_id
    return result


# ---------------------------------------------------------------------------
# POST /lessons/feedback -- reuse feedback (right: write; no status change)
# ---------------------------------------------------------------------------


def _feedback(req, principal) -> dict:
    """Record that the agent re-applied a lesson and how it went.

    The record is NEVER mutated by feedback (no automatic status change --
    an explicit confirmation stays the only path to ``confirmed``): the fact
    travels as one ``lesson_reuse`` journal event with the lesson id, the
    outcome, the (scrubbed) agent label and a scrubbed note preview. An
    unknown or invisible lesson id is ``{"ok": false, "found": false}`` like
    every other id-addressed operation.
    """
    rid = _clean(req.lesson_id)
    if not rid:
        raise HTTPException(status_code=400, detail="lesson_id is required")
    outcome = (req.outcome or "").strip()
    if outcome not in FEEDBACK_OUTCOMES:
        raise HTTPException(
            status_code=400,
            detail=f"unknown outcome {req.outcome!r} "
                   f"(allowed: {list(FEEDBACK_OUTCOMES)})")
    note = (req.note or "").strip()
    if len(note) > lessons.MAX_NOTE:
        raise HTTPException(
            status_code=400,
            detail=f"'note' is too long ({len(note)} > {lessons.MAX_NOTE})")
    agent = (req.agent or "").strip()
    if len(agent) > lessons.MAX_AUTHOR:
        raise HTTPException(
            status_code=400,
            detail=f"'agent' is too long ({len(agent)} > {lessons.MAX_AUTHOR})")
    store = _load()
    rec = store.get(rid)
    if rec is None or not lessons.visible(rec, principal):
        return {"ok": False, "found": False}
    return {"ok": True, "id": rid, "recorded": True,
            "status": rec.get("status"), "outcome": outcome}


def feedback(req, channel: str = "api", principal=None) -> dict:
    """The journal wrapper of :func:`_feedback` (one ``lesson_reuse`` event).

    The note and the agent label reach the journal only as scrubbed,
    truncated previews: pattern-based secret scrubbing (``events.preview``)
    plus the known-value redaction (``deps.redact``) for the label -- a
    secret-like value never reaches the journal in either field. The record
    itself is never changed.
    """
    request_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    try:
        acl.check_right(principal, "write")
        result = _feedback(req, principal)
    except acl.ScopeError as e:
        _journal("lesson_reuse", request_id, channel, principal, False,
                 str(e), lesson_id=_clean(req.lesson_id))
        raise HTTPException(status_code=403, detail=str(e)) from None
    except HTTPException as e:
        _journal("lesson_reuse", request_id, channel, principal, False,
                 str(e.detail), lesson_id=_clean(req.lesson_id))
        raise
    except Exception as e:
        _journal("lesson_reuse", request_id, channel, principal, False,
                 str(e)[:300], lesson_id=_clean(req.lesson_id))
        raise
    _journal("lesson_reuse", request_id, channel, principal, True, None,
             duration_ms=round((time.monotonic() - started) * 1000, 1),
             lesson_id=result.get("id"), outcome=result.get("outcome"),
             found=result.get("found", True),
             agent=events.preview(deps.redact(_clean(req.agent) or ""), 300),
             note_preview=events.preview(req.note or ""))
    result["request_id"] = request_id
    return result
