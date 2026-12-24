import { useEffect, useState } from 'react'
import { AlertCircle, BookmarkPlus, Check, Copy, Download, FileText, RefreshCw, Sparkles } from 'lucide-react'
import Markdown from './Markdown'
import ApprovalCard from './ApprovalCard'
import { api } from '../services/api'

export function CopyButton({ text, label = 'Copy response' }) {
  const [done, setDone] = useState(false)
  const copy = async () => {
    try { await navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500) } catch { /* clipboard unavailable */ }
  }
  return (
    <button type="button" onClick={copy} aria-label={label} className="flex items-center gap-1 rounded-md px-1.5 py-1 text-xs text-muted hover:bg-raised hover:text-ink">
      {done ? <Check className="size-3.5 text-ok" /> : <Copy className="size-3.5" />}{done ? 'Copied' : 'Copy'}
    </button>
  )
}

function Audio({ id }) {
  const [src, setSrc] = useState(null)
  const [err, setErr] = useState(false)
  useEffect(() => {
    let url
    api.fileUrl(id).then((u) => { url = u; setSrc(u) }).catch(() => setErr(true))
    return () => url && URL.revokeObjectURL(url)
  }, [id])
  if (err) return <p className="text-xs text-muted">Audio is unavailable.</p>
  return src ? <audio controls src={src} className="mt-2 h-9 w-full max-w-sm" /> : <p className="text-xs text-muted">Loading audio…</p>
}

export function GeneratedAsset({ item }) {
  const [src, setSrc] = useState(null)
  const [err, setErr] = useState(false)
  const id = item.upload_id
  useEffect(() => {
    if (!id) return
    let url
    api.fileUrl(id).then((u) => { url = u; setSrc(u) }).catch(() => setErr(true))
    return () => url && URL.revokeObjectURL(url)
  }, [id])

  const kind = item.generated_kind
  if (err) return <p className="mt-2 text-xs text-muted">Generated file unavailable.</p>
  if (!src) return <p className="mt-2 text-xs text-muted">Loading generated {kind}…</p>

  return (
    <div className="mt-3 overflow-hidden rounded-2xl border border-line bg-surface p-3">
      {kind === 'image' && (
        <img src={src} alt={item.prompt || 'Generated image'} className="max-h-96 w-full rounded-xl object-contain bg-bg" />
      )}
      {kind === 'audio' && <audio controls src={src} className="h-10 w-full" />}
      {kind === 'video' && <video controls src={src} className="max-h-96 w-full rounded-xl bg-black" />}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <p className="truncate font-medium">{item.filename || `generated_${kind}`}</p>
            {kind === 'image' && item.quality && (
              <span className="rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-semibold uppercase text-accent">
                {item.quality}{item.width ? ` · ${item.width}×${item.height}` : ''}
              </span>
            )}
            {kind === 'image' && item.accuracy_score != null && (
              <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                item.accuracy_score >= 8
                  ? 'bg-ok-soft text-ok'
                  : item.accuracy_score >= 6
                    ? 'bg-warn-soft text-warn'
                    : 'bg-bad-soft text-bad'
              }`}>
                {item.accuracy_score}/10 match{item.attempts > 1 ? ` · ${item.attempts} tries` : ''}
              </span>
            )}
          </div>
          {item.accuracy_feedback && <p className="text-[11px] text-muted">{item.accuracy_feedback}</p>}
          {item.note && <p className="text-[11px] text-warn">{item.note}</p>}
          {kind === 'document' && item.title && <p className="text-[11px] text-muted">{item.title} (indexed in ChromaDB)</p>}
        </div>
        <a
          href={src}
          download={item.filename || `omniai_${kind}`}
          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-line bg-bg px-2.5 py-1 font-medium hover:border-accent hover:text-accent"
        >
          <Download className="size-3.5" /> Download
        </a>
      </div>
    </div>
  )
}

export default function Message({ m, isLast, canRegenerate, onRegenerate, onDecide, onSaveFaq }) {
  const [saved, setSaved] = useState(false)
  if (m.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-accent-soft px-4 py-2.5 text-[15px] text-ink">
          {m.attachments?.length > 0 && (
            <div className="mb-1.5 flex flex-wrap gap-1.5">
              {m.attachments.map((a, i) => (
                <span key={i} className="flex items-center gap-1 rounded-md border border-line bg-surface px-1.5 py-0.5 text-xs text-muted">
                  <FileText className="size-3" />{a.filename}
                </span>
              ))}
            </div>
          )}
          <p className="whitespace-pre-wrap break-words">{m.content}</p>
        </div>
      </div>
    )
  }

  const saveFaq = async () => {
    if (!onSaveFaq) return
    await onSaveFaq(m)
    setSaved(true)
    setTimeout(() => setSaved(false), 2000)
  }

  return (
    <div className="group flex gap-3">
      <div className="brand-gradient mt-0.5 hidden size-7 shrink-0 place-items-center rounded-xl text-white sm:grid" aria-hidden>
        <Sparkles className="size-3.5" />
      </div>
      <div className="min-w-0 flex-1">
        {m.error ? (
          <p role="alert" className="flex items-start gap-2 rounded-xl border border-bad/30 bg-bad-soft p-3 text-sm text-bad">
            <AlertCircle className="mt-0.5 size-4 shrink-0" />{m.error}
          </p>
        ) : m.streaming && !m.content ? (
          <p className="flex items-center gap-2 py-1 text-sm text-muted" role="status" aria-label="Working">
            <span className="dot-pulse size-2 rounded-full bg-accent" /> Thinking…
          </p>
        ) : (
          <Markdown>{m.content}</Markdown>
        )}
        {m.generatedFiles?.map((g, i) => <GeneratedAsset key={`${g.upload_id}-${i}`} item={g} />)}
        {m.audioFileId && <Audio id={m.audioFileId} />}
        {m.citations?.length > 0 && (
          <details className="mt-2.5 rounded-xl border border-line bg-surface text-sm">
            <summary className="cursor-pointer px-3 py-2 text-xs font-medium text-muted hover:text-ink">
              Sources ({m.citations.length}) · ChromaDB vector matches
            </summary>
            <ul className="space-y-2 border-t border-line p-3">
              {m.citations.map((c) => {
                const pct = c.score != null ? Math.max(0, Math.min(100, Math.round(c.score * 100))) : null
                return (
                  <li key={c.ref} className="rounded-lg bg-bg/60 p-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <p className="font-medium">[{c.ref}] {c.filename}, p.{c.page}</p>
                      {pct != null && <span className="tabular rounded-full bg-accent-soft px-2 py-0.5 text-[10px] font-medium text-accent">{pct}% match</span>}
                    </div>
                    <p className="mt-1 text-muted">{c.snippet}…</p>
                  </li>
                )
              })}
            </ul>
          </details>
        )}
        {m.approvals?.map((a) => <ApprovalCard key={a.id} approval={a} onDecide={onDecide} />)}
        {!m.streaming && !m.error && m.content && (
          <div className="mt-2 flex flex-wrap items-center gap-1 opacity-100 sm:opacity-0 sm:transition-opacity sm:group-hover:opacity-100 sm:group-focus-within:opacity-100">
            <CopyButton text={m.content} />
            {isLast && canRegenerate && (
              <button type="button" onClick={onRegenerate} aria-label="Regenerate response" className="flex items-center gap-1 rounded-md px-1.5 py-1 text-xs text-muted hover:bg-raised hover:text-ink">
                <RefreshCw className="size-3.5" />Regenerate
              </button>
            )}
            {onSaveFaq && (
              <button type="button" onClick={saveFaq} aria-label="Save answer to Topic FAQ" className="flex items-center gap-1 rounded-md px-1.5 py-1 text-xs text-muted hover:bg-raised hover:text-accent">
                {saved ? <Check className="size-3.5 text-ok" /> : <BookmarkPlus className="size-3.5" />}
                {saved ? 'Saved FAQ' : 'Save FAQ'}
              </button>
            )}
            {m.agents?.length > 0 && <span className="ml-2 text-xs text-muted">via {m.agents.join(', ')}</span>}
          </div>
        )}
      </div>
    </div>
  )
}
