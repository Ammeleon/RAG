/**
 * RAG lessons plugin for OpenCode V2 (plugin API verified against CLI 2.1.4).
 *
 * Purpose: collect the session experience automatically. Tool errors are
 * buffered per session and, at every execution end (succeeded / failed /
 * interrupted), the buffered attempts plus one task_end/task_failure event
 * are piped as schema v1 JSON into the CLI-agnostic lessons bridge
 * (sdk/python/rag_lessons_bridge.py). The bridge stays the single delivery
 * point: queueing, secret scrubbing and draft assembly happen there, never
 * here. The saved lesson is only a DRAFT -- confirming it (confirm_lesson)
 * is the owner's explicit decision, never this plugin's.
 *
 * Options (plugins[].options in opencode.json(c), see opencode.snippet.jsonc):
 *   enabled     boolean   default: env RAG_LESSONS_COLLECTOR_ENABLED (truthy:
 *                         1/true/yes/on), otherwise false -- collection is
 *                         OFF unless turned on explicitly
 *   bridge      string    path to rag_lessons_bridge.py; default: env
 *                         RAG_LESSONS_BRIDGE; unresolved -> one console
 *                         warning and every hook becomes a no-op
 *   python      string    interpreter for the bridge; default: env
 *                         RAG_LESSONS_PYTHON, otherwise "python" on win32
 *                         and "python3" elsewhere
 *   mcpUrl      string    MCP endpoint for the bridge; default: env RAG_MCP_URL
 *   kb          string    lesson scope filter; default: env RAG_LESSONS_KB
 *   repo        string    lesson scope filter; default: env RAG_LESSONS_REPO
 *   timeoutMs   number    bridge timeout in milliseconds (default 25000)
 *
 * Registration: copy this directory to `.opencode/plugins/rag-lessons/`
 * (the host provides the `@opencode/plugin` module), or reference it from
 * the `plugins` array in opencode.json(c) with `options` (the object form
 * in opencode.snippet.jsonc next to this file).
 *
 * Guarantees: opt-in (off by default -- nothing is subscribed and nothing
 * is spawned); no handler ever throws into the host (every callback and
 * every storage/push call is wrapped); the bridge call is fire-and-forget
 * (a missing interpreter, a spawn error or a timeout never touches the
 * agent loop); only lesson ids are handled, never event content. After a
 * draft is saved the plugin notifies the session (best-effort push) and
 * injects a one-time reminder into the next context build, asking the
 * owner whether to confirm the draft and which access scope (kb/repo) to
 * set.
 */
import { Plugin } from "@opencode/plugin"
import { spawn } from "child_process"

const TRUTHY = new Set(["1", "true", "yes", "on"])
const PENDING_KEY = "rag-lessons-pending"
const MAX_ATTEMPTS_PER_SESSION = 20
const MAX_EXCERPT = 600
const MAX_FIELD = 1800
const DEFAULT_TIMEOUT_MS = 25000
const MAX_TRACKED_SESSIONS = 256

// Minimal typing on purpose: the host event schema may drift between CLI
// versions, so every field below is read defensively (`any` + optional
// chains); a missing field only means "nothing to collect from it".

function envFlag(name: string): boolean | undefined {
  const raw = process.env[name]
  if (raw === undefined) return undefined
  return TRUTHY.has(raw.trim().toLowerCase())
}

function envText(name: string): string | undefined {
  const raw = process.env[name]
  if (raw === undefined) return undefined
  const trimmed = raw.trim()
  return trimmed === "" ? undefined : trimmed
}

function cut(value: unknown, limit: number): string {
  try {
    if (value === null || value === undefined) return ""
    const text = typeof value === "string" ? value : String(value)
    return text.slice(0, limit)
  } catch {
    return ""
  }
}

// Bounded per-session bookkeeping: a long-running host sees thousands of
// sessions over its lifetime, so every per-session map is capped and the
// oldest entry is evicted past the cap. Evicting a session only loses its
// fallback event-id counter -- the bus event id (unique per emission) is
// preferred whenever the schema provides one.
function evictOldest<T>(map: Map<string, T>): void {
  while (map.size > MAX_TRACKED_SESSIONS) {
    const oldest = map.keys().next()
    if (oldest.done) return
    map.delete(oldest.value)
  }
}

type Resolved = {
  enabled: boolean
  bridge?: string
  python: string
  mcpUrl?: string
  kb?: string
  repo?: string
  timeoutMs: number
}

function resolveOptions(raw: any): Resolved {
  const opt = raw && typeof raw === "object" ? raw : {}
  const enabled =
    typeof opt.enabled === "boolean"
      ? opt.enabled
      : (envFlag("RAG_LESSONS_COLLECTOR_ENABLED") ?? false)
  const bridge = cut(opt.bridge ?? envText("RAG_LESSONS_BRIDGE") ?? "", 1000)
  const timeoutMs =
    typeof opt.timeoutMs === "number" && opt.timeoutMs > 0
      ? opt.timeoutMs
      : DEFAULT_TIMEOUT_MS
  return {
    enabled,
    bridge: bridge || undefined,
    python:
      cut(opt.python ?? envText("RAG_LESSONS_PYTHON") ?? "", 500) ||
      (process.platform === "win32" ? "python" : "python3"),
    mcpUrl: cut(opt.mcpUrl ?? envText("RAG_MCP_URL") ?? "", 500) || undefined,
    kb: cut(opt.kb ?? envText("RAG_LESSONS_KB") ?? "", 200) || undefined,
    repo: cut(opt.repo ?? envText("RAG_LESSONS_REPO") ?? "", 200) || undefined,
    timeoutMs,
  }
}

export default Plugin.define({
  id: "rag-lessons",
  async setup(ctx: any) {
    // The whole setup is wrapped: a broken plugin must never break the host.
    try {
      const options = resolveOptions(ctx?.options)
      const registrations: any[] = []
      const controller = new AbortController()
      const attempts = new Map<string, any[]>() // sessionID -> buffered attempts
      const completed = new Map<string, number>() // sessionID -> finished runs
      const attemptSeq = new Map<string, number>() // sessionID -> attempt counter
      const pending = new Map<string, string[]>() // sessionID -> lesson ids

      const cleanup = () => {
        controller.abort()
        for (const reg of registrations) {
          try {
            reg?.dispose?.()
          } catch {
            // disposal is best effort
          }
        }
      }

      if (!options.enabled) {
        return cleanup // opt-in: collect nothing, spawn nothing
      }
      if (!options.bridge) {
        console.warn(
          "rag-lessons: no bridge path resolved (set options.bridge or " +
            "RAG_LESSONS_BRIDGE); the plugin stays a no-op",
        )
        return cleanup
      }

      // -- pending draft reminders (persisted via ctx.storage) ----------------

      const persistPending = () => {
        try {
          const snapshot: Record<string, string[]> = {}
          for (const [key, value] of pending) snapshot[key] = value
          const result: any = ctx?.storage?.set?.(PENDING_KEY, snapshot)
          if (result && typeof result.catch === "function") {
            result.catch(() => {})
          }
        } catch {
          // persistence is best effort; the in-memory map still works
        }
      }

      try {
        const stored: any = ctx?.storage?.get?.(PENDING_KEY)
        const resolved: any =
          stored && typeof stored.then === "function" ? await stored : stored
        if (resolved && typeof resolved === "object") {
          for (const [sid, ids] of Object.entries(resolved)) {
            if (Array.isArray(ids) && ids.length > 0) {
              pending.set(String(sid), ids.map((id) => cut(id, 100)))
            }
          }
          evictOldest(pending)
        }
      } catch {
        // a missing/corrupt store only loses old reminders
      }

      const rememberPending = (sid: string, ids: string[]) => {
        if (!sid || ids.length === 0) return
        const known = pending.get(sid) ?? []
        const merged = [...known]
        for (const id of ids) {
          if (!merged.includes(id)) merged.push(id)
        }
        pending.set(sid, merged)
        evictOldest(pending)
        persistPending()
        // proactive notification: best effort (no channel / unknown session
        // is a no-op); the context hook below is the reliable reminder
        try {
          const result: any = ctx?.experimental?.push?.send?.({
            id: `rag-lesson-${ids[0]}`,
            sessionID: sid,
            body: `Lesson draft saved (${ids.join(", ")}): ask the owner via the question tool (publish/revoke/keep + scope).`,
          })
          if (result && typeof result.catch === "function") {
            result.catch(() => {})
          }
        } catch {
          // no push channel: nothing to do
        }
      }

      // one-time context injection per saved draft (registered exactly once):
      // remind the agent to ask the owner via the question tool (the
      // interactive in-session dialog); confirm_lesson stays the owner's
      // explicit decision
      const contextReg = ctx?.session?.hook?.("context", (event: any) => {
        try {
          const sid = cut(
            event?.data?.sessionID ??
              event?.sessionID ??
              event?.properties?.sessionID ??
              "",
            200,
          )
          if (!sid) return
          const ids = pending.get(sid)
          if (!ids || ids.length === 0) return
          const system = event?.system
          if (!Array.isArray(system)) return // nothing to inject into
          system.push({
            type: "text",
            text:
              `Pending RAG lesson draft(s) ${ids.join(", ")} from this session: ` +
              "ask the owner NOW via the question tool (the interactive " +
              "in-session question dialog): publish, revoke or keep the " +
              "draft, and which access scope (kb/repo) to set (or none). " +
              "Call confirm_lesson (tamir-rag MCP tool) ONLY with the " +
              "owner's explicit yes; on refusal or no answer leave the " +
              "draft untouched. The scope is fixed at save time " +
              "(confirm_lesson takes only the id, update_lesson has no " +
              "kb/repo): to publish WITH a scope, fetch the draft content " +
              "(search_lessons, status=draft), re-save it with save_lesson " +
              "passing the chosen kb/repo and no event_id; confirm the " +
              "returned id and invalidate_lesson the old draft only when " +
              "the re-save created a different record.",
          })
          pending.delete(sid) // one-time injection: forget after delivery
          persistPending()
        } catch {
          // the reminder is best effort
        }
      })
      if (contextReg) registrations.push(contextReg)

      // -- the bridge call (fire and forget) ------------------------------------

      const callBridge = (taskId: string, events: any[]) => {
        if (!taskId || events.length === 0) return
        try {
          const args: string[] = ["--enabled", "--task-id", taskId]
          if (options.kb) args.push("--kb", options.kb)
          if (options.repo) args.push("--repo", options.repo)
          if (options.mcpUrl) args.push("--mcp-url", options.mcpUrl)
          args.push("--timeout", String(options.timeoutMs / 1000))
          args.push("--json")
          // the bridge script path must be the FIRST interpreter argument
          const child = spawn(options.python, [options.bridge, ...args], {
            timeout: options.timeoutMs,
          })
          // every failure mode is swallowed: the agent loop is never touched
          child.on("error", () => {})
          child.stdin?.on("error", () => {})
          child.stdout?.on("error", () => {})
          child.stderr?.resume() // never block the child on a full pipe
          let out = ""
          child.stdout?.on("data", (chunk: any) => {
            out += cut(chunk, 100000)
          })
          child.on("close", () => {
            try {
              const lines = out.split(/\r?\n/)
              for (let i = lines.length - 1; i >= 0; i--) {
                const line = lines[i].trim()
                if (!line.startsWith("{")) continue
                let status: any = null
                try {
                  status = JSON.parse(line)
                } catch {
                  continue // keep looking for the status line
                }
                if (
                  status &&
                  Array.isArray(status.lesson_ids) &&
                  status.lesson_ids.length > 0
                ) {
                  rememberPending(
                    taskId,
                    status.lesson_ids.map((id: any) => cut(id, 100)),
                  )
                }
                break
              }
            } catch {
              // unparsable status: nothing to remind about
            }
          })
          try {
            child.stdin?.write(JSON.stringify(events))
            child.stdin?.end()
          } catch {
            // the child may already be dead: the error handler covers it
          }
        } catch {
          // spawn itself failed: fire and forget
        }
      }

      // -- session lifecycle events ---------------------------------------------

      const drainAttempts = (sid: string) => {
        const buffered = attempts.get(sid) ?? []
        attempts.set(sid, [])
        evictOldest(attempts)
        return buffered
      }

      const handleEvent = (event: any) => {
        const type = cut(event?.type ?? "", 100)
        if (!type.startsWith("session.execution.")) return
        // the schema may drift: read the session id defensively (CLI 2.1.4
        // delivers it under `data`, older shapes under `properties`)
        const sid = cut(
          event?.data?.sessionID ??
            event?.properties?.sessionID ??
            event?.sessionID ??
            "",
          200,
        )
        if (!sid) return
        const phase = type.slice("session.execution.".length)
        if (
          phase !== "succeeded" &&
          phase !== "failed" &&
          phase !== "interrupted"
        ) {
          return
        }
        // The counter must stay monotonic per session: resetting it when a
        // new execution starts would reuse event ids, and the collector
        // deduplicates by event id -- a later run's task_end would be
        // silently dropped while an earlier one is still queued. The bus
        // event id (present in CLI 2.1.4) is unique per emission and is
        // preferred whenever the schema provides it.
        const count = completed.get(sid) ?? 0
        completed.set(sid, count + 1)
        evictOldest(completed)
        const runTag = cut(event?.id ?? "", 64) || `run-${count}`
        const idBase = cut(`opencode-${sid}-${runTag}`, 180)
        // the buffered tool errors ride into this execution-end call
        const events = drainAttempts(sid)
        if (phase === "succeeded") {
          events.push({
            event_id: `${idBase}-end`,
            kind: "task_end",
            task_id: sid,
            outcome: "success",
          })
        } else if (phase === "failed") {
          const details = event?.data ?? event?.properties ?? {}
          const message = cut(
            details?.error?.message ??
              details?.error ??
              event?.error?.message ??
              "",
            MAX_FIELD,
          )
          events.push({
            event_id: `${idBase}-fail`,
            kind: "task_failure",
            task_id: sid,
            error: message || "the execution failed",
          })
          events.push({
            event_id: `${idBase}-end`,
            kind: "task_end",
            task_id: sid,
            outcome: "error",
          })
        } else {
          events.push({
            event_id: `${idBase}-end`,
            kind: "task_end",
            task_id: sid,
            outcome: "unverified",
          })
        }
        callBridge(sid, events)
      }

      // subscribe WITHOUT a type filter (schema-drift protection): every
      // event is filtered and read defensively inside the loop
      const subscription: any = ctx?.event?.subscribe?.({
        signal: controller.signal,
      })
      if (
        subscription &&
        typeof subscription[Symbol.asyncIterator] === "function"
      ) {
        void (async () => {
          try {
            for await (const event of subscription) {
              try {
                handleEvent(event)
              } catch {
                // one bad event never kills the loop
              }
            }
          } catch {
            // abort or stream end: silent
          }
        })()
      }

      // -- tool errors -------------------------------------------------------------

      // a failing tool execution is buffered per session (cap 20) and rides
      // into the next execution-end bridge call
      const toolReg = ctx?.tool?.hook?.("execute.after", (event: any) => {
        try {
          // every field is read defensively: the hook payload shape may
          // drift between CLI versions (2.1.4 nests session fields under
          // `data`), and a missing field only means "nothing to buffer"
          const details = event?.data ?? event?.properties ?? {}
          const status = event?.status ?? details?.status
          if (status !== "error") return
          const sid = cut(
            event?.sessionID ??
              details?.sessionID ??
              event?.properties?.sessionID ??
              "",
            200,
          )
          if (!sid) return
          const tool = cut(
            event?.tool ?? details?.tool ?? "tool",
            100,
          )
          const message = cut(
            details?.error?.message ??
              details?.error ??
              event?.error?.message ??
              event?.error ??
              "",
            MAX_EXCERPT,
          )
          const seq = (attemptSeq.get(sid) ?? 0) + 1
          attemptSeq.set(sid, seq)
          evictOldest(attemptSeq)
          // prefer the bus event id (unique per emission); the per-session
          // counter is the fallback when the schema provides no id
          const attemptTag = cut(event?.id ?? "", 64) || `${sid}-attempt-${seq}`
          const queue = attempts.get(sid) ?? []
          if (queue.length >= MAX_ATTEMPTS_PER_SESSION) queue.shift()
          queue.push({
            event_id: cut(`opencode-${attemptTag}`, 180),
            kind: "attempt",
            task_id: sid,
            error: cut(
              `${tool}: ${message || "tool execution error"}`,
              MAX_EXCERPT,
            ),
          })
          attempts.set(sid, queue)
          evictOldest(attempts)
        } catch {
          // a tool hook never breaks the agent
        }
      })
      if (toolReg) registrations.push(toolReg)

      return cleanup
    } catch {
      // the plugin must never break the host's startup
    }
  },
})
