import { Brain, Check, Database, Loader2, MinusCircle, X } from 'lucide-react'
import { fmtMs, label } from '../services/format'

function pendingNode(steps) {
  if (!steps.length) return 'input_classifier'
  const last = steps[steps.length - 1].node
  if (last === 'final_response') return null
  if (last === 'input_classifier') return 'supervisor'
  if (last === 'supervisor') return (steps[steps.length - 1].metadata?.agents?.[0] || 'text') + '_agent'
  if (last.endsWith('_agent')) {
    const planned = (steps.find((s) => s.node === 'supervisor')?.metadata?.agents || []).map((a) => `${a}_agent`)
    const done = new Set(steps.map((s) => s.node))
    return planned.find((n) => !done.has(n)) || 'response_synthesizer'
  }
  return last === 'response_synthesizer' ? 'final_response' : null
}

const StatusIcon = ({ status }) => status === 'success' ? <Check className="size-3.5 text-ok" aria-label="succeeded" />
  : status === 'error' ? <X className="size-3.5 text-bad" aria-label="failed" /> : <MinusCircle className="size-3.5 text-muted" aria-label="skipped" />

export default function ActivityPanel({ steps, running, usage, totalMs, contextStats }) {
  const pending = running ? pendingNode(steps) : null
  const failed = steps.filter((s) => s.status === 'error').length
  const pct = contextStats?.utilization_pct ?? 0

  return (
    <aside aria-label="Agent activity" className="flex h-full flex-col bg-surface">
      <div className="border-b border-line px-4 py-3.5">
        <h2 className="text-sm font-semibold">Agent activity</h2>
        <p className="mt-0.5 text-xs text-muted" role="status">
          {running
            ? (pending ? `Running: ${label(pending)}` : 'Finishing…')
            : steps.length
              ? `${steps.length - failed} of ${steps.length} steps succeeded${failed ? `, ${failed} failed` : ''}`
              : 'Runs appear here as they happen.'}
        </p>
      </div>

      {/* Context Window Meter */}
      {contextStats && (
        <div className="border-b border-line bg-bg/50 px-4 py-3">
          <div className="flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 font-medium">
              <Brain className="size-3.5 text-accent" aria-hidden /> Context window
            </span>
            <span className="tabular font-medium text-muted">{pct}%</span>
          </div>
          <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-raised" aria-hidden>
            <div
              className="brand-gradient h-full rounded-full transition-all duration-300"
              style={{ width: `${Math.max(2, Math.min(100, pct))}%` }}
            />
          </div>
          <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted tabular">
            <span>{(contextStats.estimated_tokens || 0).toLocaleString()} / {(contextStats.token_budget || 24000).toLocaleString()} tok</span>
            <span>{contextStats.window_messages || 0} msgs</span>
            {contextStats.compacted_messages > 0 && <span>{contextStats.compacted_messages} compacted</span>}
            {contextStats.memory_hits > 0 && (
              <span className="inline-flex items-center gap-1 text-accent">
                <Database className="size-3" /> {contextStats.memory_hits} mem
              </span>
            )}
            {contextStats.rag_hits > 0 && (
              <span className="text-ok">{contextStats.rag_hits} doc chunks</span>
            )}
          </div>
        </div>
      )}

      <ol className="flex-1 overflow-y-auto px-4 py-3">
        {steps.map((s, i) => (
          <li key={i} className="relative flex gap-3 pb-4 last:pb-0">
            {(i < steps.length - 1 || pending) && <span className="absolute left-[9px] top-5 h-full w-px bg-line" aria-hidden />}
            <span className="z-10 mt-0.5 grid size-5 shrink-0 place-items-center rounded-full border border-line bg-surface">
              <StatusIcon status={s.status} />
            </span>
            <div className="min-w-0 text-sm">
              <p className="flex items-baseline gap-2">
                <span className="font-medium">{label(s.node)}</span>
                <span className="tabular text-xs text-muted">{fmtMs(s.duration_ms)}</span>
              </p>
              {s.node === 'supervisor' && s.metadata?.agents && (
                <p className="text-xs text-muted">Routed to {s.metadata.agents.join(' + ')}</p>
              )}
              {s.metadata?.tool_calls?.length > 0 && (
                <p className="text-xs text-muted">Tools: {s.metadata.tool_calls.map((t) => `${t.tool} (${t.status})`).join(', ')}</p>
              )}
              {s.status === 'error' && s.detail && <p className="break-words text-xs text-bad">{s.detail}</p>}
              {s.node === 'supervisor' && s.detail && <p className="break-words text-xs text-muted">{s.detail}</p>}
            </div>
          </li>
        ))}
        {pending && (
          <li className="flex gap-3 text-sm">
            <span className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-full border border-accent">
              <Loader2 className="size-3.5 animate-spin text-accent" aria-hidden />
            </span>
            <p className="font-medium text-muted">{label(pending)}</p>
          </li>
        )}
      </ol>

      {(usage?.total_tokens > 0 || totalMs) && (
        <div className="tabular border-t border-line px-4 py-2.5 text-xs text-muted">
          {[totalMs ? `${fmtMs(totalMs)} total` : null, usage?.total_tokens ? `${usage.total_tokens} tokens (${usage.input_tokens} in, ${usage.output_tokens} out)` : null].filter(Boolean).join(', ')}
        </div>
      )}
    </aside>
  )
}
