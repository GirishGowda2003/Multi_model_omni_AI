import { useEffect, useRef, useState } from 'react'
import { ArrowUp, Brain, Database, FileText, Film, Image as ImageIcon, Music, Paperclip, Square, Volume2, X } from 'lucide-react'
import { ACCEPT, checkFile, kindOf } from '../services/format'

const ICON = { image: ImageIcon, audio: Music, video: Film, document: FileText }
const MAX_FILES = 6
const MODES = [
  { id: 'concise', label: 'Fast' },
  { id: 'balanced', label: 'Balanced' },
  { id: 'deep', label: 'Deep' },
]

export default function Composer({ onSend, onStop, busy, status, files, setFiles, disabled }) {
  const [text, setText] = useState('')
  const [speak, setSpeak] = useState(false)
  const [reasoningMode, setReasoningMode] = useState('balanced')
  const [useMemory, setUseMemory] = useState(true)
  const [problem, setProblem] = useState(null)
  const ta = useRef(null)
  const fileInput = useRef(null)

  useEffect(() => {
    const el = ta.current
    if (el) { el.style.height = 'auto'; el.style.height = `${Math.min(el.scrollHeight, 220)}px` }
  }, [text])

  const addFiles = (list) => {
    const next = [...files]
    for (const f of Array.from(list)) {
      const err = checkFile(f)
      if (err) { setProblem(err); continue }
      if (next.length >= MAX_FILES) { setProblem(`You can attach up to ${MAX_FILES} files per message.`); break }
      next.push(f); setProblem(null)
    }
    setFiles(next)
  }

  const submit = () => {
    const t = text.trim()
    if (!t || busy || disabled) return
    onSend({ text: t, files, speak, reasoningMode, useMemory })
    setText(''); setFiles([]); setProblem(null)
  }

  const onPaste = (e) => {
    const imgs = Array.from(e.clipboardData?.files || []).filter((f) => f.type.startsWith('image/'))
    if (imgs.length) { e.preventDefault(); addFiles(imgs) }
  }

  return (
    <div className="px-3 pb-3 sm:px-6 sm:pb-5">
      <div className="card-elev mx-auto max-w-3xl rounded-2xl p-2 transition-colors focus-within:border-accent">
        {files.length > 0 && (
          <ul className="flex flex-wrap gap-2 p-1" aria-label="Attachments">
            {files.map((f, i) => {
              const Icon = ICON[kindOf(f.name)] || FileText
              return (
                <li key={i} className="flex items-center gap-1.5 rounded-lg bg-raised py-1 pl-2 pr-1 text-xs">
                  <Icon className="size-3.5 text-muted" aria-hidden />
                  <span className="max-w-40 truncate">{f.name}</span>
                  <button type="button" aria-label={`Remove ${f.name}`} onClick={() => setFiles(files.filter((_, j) => j !== i))} className="rounded p-0.5 hover:bg-line">
                    <X className="size-3" />
                  </button>
                </li>
              )
            })}
          </ul>
        )}
        <textarea
          ref={ta}
          rows={1}
          value={text}
          placeholder="Message OmniAI, or attach an image, audio, video or document…"
          aria-label="Message"
          onChange={(e) => setText(e.target.value)}
          onPaste={onPaste}
          onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit() } }}
          className="block w-full resize-none bg-transparent px-2.5 py-2 text-[15px] leading-relaxed outline-none placeholder:text-muted"
          maxLength={32000}
        />
        <div className="flex flex-wrap items-center gap-1 px-1 pt-0.5">
          <button type="button" aria-label="Attach files" onClick={() => fileInput.current?.click()} className="rounded-lg p-2 text-muted hover:bg-raised hover:text-ink">
            <Paperclip className="size-4" />
          </button>
          <input ref={fileInput} data-testid="composer-file-input" type="file" hidden multiple accept={ACCEPT} onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} />
          <button
            type="button"
            aria-pressed={speak}
            aria-label="Read the answer aloud"
            onClick={() => setSpeak(!speak)}
            className={`rounded-lg p-2 hover:bg-raised ${speak ? 'bg-accent-soft text-accent' : 'text-muted hover:text-ink'}`}
          >
            <Volume2 className="size-4" />
          </button>
          <button
            type="button"
            aria-pressed={useMemory}
            aria-label="Toggle ChromaDB memory recall"
            title="Recall relevant context from ChromaDB"
            onClick={() => setUseMemory(!useMemory)}
            className={`flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium transition-colors ${useMemory ? 'bg-accent-soft text-accent' : 'text-muted hover:bg-raised hover:text-ink'}`}
          >
            <Database className="size-3.5" aria-hidden />
            <span className="hidden sm:inline">Memory</span>
          </button>
          <div className="ml-1 inline-flex items-center rounded-lg border border-line bg-bg p-0.5" role="group" aria-label="Reasoning mode">
            <Brain className="mx-1 size-3 text-muted" aria-hidden />
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-pressed={reasoningMode === m.id}
                onClick={() => setReasoningMode(m.id)}
                className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${reasoningMode === m.id ? 'bg-surface text-ink shadow-xs' : 'text-muted hover:text-ink'}`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <span className="ml-2 text-xs text-muted" role="status">{status === 'uploading' ? 'Uploading files…' : ''}</span>
          <div className="ml-auto flex items-center gap-2">
            {text.length > 4000 && <span className="tabular text-[11px] text-muted">{text.length.toLocaleString()}/32k</span>}
            {busy ? (
              <button type="button" aria-label="Stop" onClick={onStop} className="rounded-xl bg-ink p-2 text-bg">
                <Square className="size-4 fill-current" />
              </button>
            ) : (
              <button type="button" aria-label="Send message" onClick={submit} disabled={!text.trim() || disabled} className="brand-gradient rounded-xl p-2 text-white shadow-sm disabled:opacity-40">
                <ArrowUp className="size-4" />
              </button>
            )}
          </div>
        </div>
      </div>
      {problem && <p role="alert" className="mx-auto mt-2 max-w-3xl text-sm text-bad">{problem}</p>}
    </div>
  )
}
