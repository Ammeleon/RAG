"""POST /status — collection stats, facets, lexical channel, search config."""
from fastapi import APIRouter, HTTPException, Request

from rag import events
from rag.api import settings
from rag.api.auth import check_key
from rag.api.services import status as status_svc

router = APIRouter()


def _lessons_section(principal) -> dict | None:
    """The additive ``lessons`` section (ADR-0004); ``None`` omits it.

    The counts are scoped to the caller: only records inside the principal's
    memory area are counted, so a scoped key never learns the size or the
    status mix of another team's space (the same scoping principle as the
    facet counters of the status service). Best effort by contract: a lessons
    file that cannot be read leaves the section out instead of failing
    /status (the startup hook already failed fast on a corrupt store; this
    covers a file that broke afterwards). The shape is ``{"enabled": true,
    "records": N, "by_status": {...}, "contradictions_pending": N}``.
    """
    try:
        from rag import lessons

        store = lessons.load_store(settings.LESSONS_FILE)
        mine = {rid: rec for rid, rec in store.items()
                if lessons.visible(rec, principal)}
        return {"enabled": True, **lessons.status_counts(mine)}
    except Exception:
        return None


@router.post("/status")
def status(request: Request):
    principal = check_key(request)
    try:
        out = status_svc.build_status(principal)
    except HTTPException as e:
        if e.status_code == 502:
            # journal the outage (component/operation for the error filters);
            # the detail is already redacted by the status service
            events.append_event("api", {
                "type": "error",
                "component": "api",
                "operation": "status",
                "source": None,
                "message": str(e.detail)[:300],
                "request_id": None,
            })
        raise
    if settings.LESSONS_ENABLED:
        # additive section (ADR-0004): absent with the feature off, so the
        # historical response shape is unchanged
        section = _lessons_section(principal)
        if section is not None:
            out["lessons"] = section
    return out
