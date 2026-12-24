import { useCallback, useEffect, useState } from 'react'
import {
  Activity, ArrowUpRight, BookOpen, Brain, Cpu, Database, FileText, Film,
  Image as ImageIcon, Layers, MessageSquare, MessageSquarePlus, Mic, Pin,
  RefreshCw, Search, Sparkles, Zap,
} from 'lucide-react'
import { useApp } from '../context/AppContext'
import { api } from '../services/api'
import { fmtMs } from '../services/format'

function SectionHeader({ index, title, subtitle, action }) {
  return (
    <div className="mb-3 flex flex-wrap items-end justify-between gap-2 border-b border-line pb-2">
      <div>
        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] font-semibold text-accent">{index}</span>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-ink">{title}</h2>
        </div>
        {subtitle && <p className="mt-0.5 text-xs text-muted">{subtitle}</p>}
      </div>
      {action}
    </div>
  )
}

function KpiCard({ icon: Icon, label, value, sub, badge }) {
  return (
    <div className="card-elev flex flex-col justify-between rounded-2xl p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-muted">{label}</span>
        <div className="grid size-8 place-items-center rounded-lg bg-accent-soft text-accent">
          <Icon className="size-4" aria-hidden />
        </div>
      </div>
      <div className="mt-3">
        <p className="tabular text-2xl font-semibold tracking-tight">{value}</p>
        <div className="mt-1 flex items-center justify-between gap-2">
          <span className="truncate text-xs text-muted">{sub}</span>
          {badge && <span className="shrink-0 rounded-md bg-raised px-2 py-0.5 text-[10px] font-medium text-muted">{badge}</span>}
        </div>
      </div>
    </div>
  )
}

function ScoreBar({ score }) {
  const pct = Math.max(4, Math.min(100, Math.round((score || 0) * 100)))
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-raised">
        <div className="brand-gradient h-full rounded-full" style={{ width: `${pct}%` }} />
      </div>
      <span className="tabular text-[11px] font-medium text-muted">{pct}%</span>
    </div>
  )
}

const STUDIOS = [
  { page: 'image', title: 'Image Studio', desc: 'Analyze visuals + generate images from instructions.', tags: ['Vision', 'GenAI'], Icon: ImageIcon },
  { page: 'audio', title: 'Audio Studio', desc: 'Transcribe recordings + generate spoken MP3 scripts.', tags: ['Whisper', 'Edge TTS'], Icon: Mic },
  { page: 'video', title: 'Video Studio', desc: 'Analyze keyframes + render storyboard MP4 clips.', tags: ['OpenCV', 'Storyboard'], Icon: Film },
  { page: 'documents', title: 'Document Studio', desc: 'Cited RAG Q&A + generate & index DOCX reports.', tags: ['ChromaDB', 'DOCX Gen'], Icon: FileText },
]

export default function DashboardPage() {
  const { navigate, sendPromptToChat } = useApp()
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [query, setQuery] = useState('')
  const [searching, setSearching] = useState(false)
  const [results, setResults] = useState(null)

  const load = useCallback(async () => {
    setLoading(true); setError(null)
    try { setData(await api.dashboard()) } catch (e) { setError(e.message) } finally { setLoading(false) }
  }, [])
  useEffect(() => { load() }, [load])

  const runSearch = async (e) => {
    e?.preventDefault()
    if (!query.trim()) return
    setSearching(true)
    try { setResults(await api.searchMemory(query.trim(), 6)) } catch (err) { setError(err.message) } finally { setSearching(false) }
  }

  const counts = data?.counts || {}
  const usage = data?.usage || {}
  const chroma = data?.chromadb || {}
  const runtime = data?.runtime || {}
  const metrics = data?.metrics || []
  const recent = data?.recent_conversations || []
  const topics = data?.topics || []
  const maxLatency = Math.max(100, ...metrics.map((m) => m.avg_latency_ms || 0))

  return (
    <div className="h-full overflow-y-auto px-4 py-6 sm:px-8 sm:py-8">
      <div className="mx-auto max-w-6xl space-y-8">
        {/* Top Command Header */}
        <header className="hero-mesh card-elev flex flex-col justify-between gap-4 rounded-2xl p-6 lg:flex-row lg:items-center">
          <div>
            <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-ok-soft px-2.5 py-0.5 text-ok">
                <span className="dot-pulse size-1.5 rounded-full bg-ok" /> Online
              </span>
              {runtime.llm_model && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface/80 px-2.5 py-0.5 text-muted">
                  <Cpu className="size-3 text-accent" /> {runtime.llm_model}
                </span>
              )}
              <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface/80 px-2.5 py-0.5 text-muted">
                <Database className="size-3 text-accent-2" /> ChromaDB ({chroma.embedding_backend || 'auto'})
              </span>
            </div>
            <h1 className="mt-3 text-2xl font-semibold tracking-tight">OmniAI Intelligence Command Center</h1>
            <p className="mt-1 text-sm text-muted">
              Unified workspace for multi-agent chat, GenAI media creation, ChromaDB vector memory, and analytics.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button onClick={() => navigate('chat')} className="brand-gradient inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-medium text-white shadow-sm hover:opacity-95">
              <MessageSquarePlus className="size-4" /> Open Chat
            </button>
            <button onClick={() => navigate('faqs')} className="inline-flex items-center gap-2 rounded-xl border border-line bg-surface px-4 py-2 text-sm font-medium hover:border-accent">
              <BookOpen className="size-4" /> Knowledge & FAQs
            </button>
            <button onClick={load} aria-label="Refresh dashboard" className="grid size-9 place-items-center rounded-xl border border-line bg-surface text-muted hover:border-accent hover:text-ink">
              <RefreshCw className={`size-4 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </header>

        {error && <p role="alert" className="rounded-xl border border-bad/30 bg-bad-soft px-4 py-3 text-sm text-bad">{error}</p>}

        {/* 01 — Overview KPIs */}
        <section aria-label="Key metrics">
          <SectionHeader index="01" title="System Overview" subtitle="Live usage and capacity metrics across your workspace." />
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard icon={MessageSquare} label="Conversations" value={(counts.conversations ?? 0).toLocaleString()}
              sub={`${counts.messages ?? 0} total messages`} badge={`${counts.pinned_conversations ?? 0} pinned`} />
            <KpiCard icon={Zap} label="Tokens Processed" value={(usage.total_tokens ?? 0).toLocaleString()}
              sub={`${(usage.input_tokens ?? 0).toLocaleString()} in · ${(usage.output_tokens ?? 0).toLocaleString()} out`} badge={`${usage.responses ?? 0} replies`} />
            <KpiCard icon={Database} label="ChromaDB Vectors" value={(chroma.total_vectors ?? 0).toLocaleString()}
              sub={`${counts.documents ?? 0} docs · ${counts.topic_faqs ?? 0} FAQs`} badge={chroma.distance_metric || 'cosine'} />
            <KpiCard icon={Brain} label="Context Window" value={`${Math.round((runtime.context_token_budget || 24000) / 1000)}K`}
              sub={`${runtime.history_window || 50} msgs · top_k=${runtime.rag_top_k || 8}`} badge={runtime.reasoning_mode || 'balanced'} />
          </div>
        </section>

        {/* 02 — GenAI Creation Studios */}
        <section aria-label="GenAI Studios">
          <SectionHeader index="02" title="GenAI Creation Studios" subtitle="Every modality supports both AI analysis and prompt-based generation." />
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {STUDIOS.map(({ page, title, desc, tags, Icon }) => (
              <button
                key={page}
                onClick={() => navigate(page)}
                className="card-elev group flex flex-col justify-between rounded-2xl p-4 text-left transition-colors hover:border-accent"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="grid size-9 place-items-center rounded-xl bg-accent-soft text-accent">
                      <Icon className="size-4" aria-hidden />
                    </span>
                    <ArrowUpRight className="size-4 text-muted transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-accent" />
                  </div>
                  <h3 className="mt-3 text-sm font-semibold">{title}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-muted">{desc}</p>
                </div>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {tags.map((t) => <span key={t} className="rounded-md bg-raised px-2 py-0.5 text-[10px] font-medium text-muted">{t}</span>)}
                </div>
              </button>
            ))}
          </div>
        </section>

        {/* 03 — ChromaDB Vector Store & Search */}
        <section aria-label="ChromaDB Vector Database">
          <SectionHeader
            index="03"
            title="ChromaDB Vector Store"
            subtitle={`Metric: ${chroma.distance_metric || 'cosine'} · Chunking: ${chroma.chunk_size || 1200}/${chroma.chunk_overlap || 200} · Embedder: ${chroma.embedding_model || 'hash'}`}
          />
          <div className="grid gap-4 lg:grid-cols-12">
            <div className="card-elev overflow-hidden rounded-2xl lg:col-span-6">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-line bg-bg/60 text-[11px] uppercase tracking-wider text-muted">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Collection</th>
                    <th className="px-4 py-2.5 font-medium">Store ID</th>
                    <th className="px-4 py-2.5 text-right font-medium">Vectors</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {(chroma.collections || []).map((col) => (
                    <tr key={col.id}>
                      <td className="px-4 py-3">
                        <p className="font-medium">{col.label}</p>
                        <p className="text-[11px] text-muted">{col.description}</p>
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] text-muted">{col.name}</td>
                      <td className="tabular px-4 py-3 text-right font-semibold">{col.vectors}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="card-elev rounded-2xl p-4 lg:col-span-6">
              <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-muted">
                <Layers className="size-3.5 text-accent" /> Live Semantic Search
              </div>
              <form onSubmit={runSearch} className="flex gap-2">
                <div className="relative flex-1">
                  <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted" />
                  <input
                    aria-label="Search ChromaDB vectors"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Search docs, chat memory & FAQs…"
                    className="w-full rounded-xl border border-line bg-bg py-2 pl-9 pr-3 text-sm outline-none focus:border-accent"
                  />
                </div>
                <button disabled={!query.trim() || searching} className="rounded-xl bg-accent px-4 py-2 text-sm font-medium text-accent-ink disabled:opacity-40">
                  {searching ? 'Searching…' : 'Search'}
                </button>
              </form>
              {results ? (
                <div className="mt-3 max-h-56 space-y-2 overflow-y-auto pr-1">
                  {[
                    ...(results.document_hits || []).map((h) => ({ tag: 'Doc', title: `${h.filename} · p.${h.page}`, text: h.text, score: h.score })),
                    ...(results.memory_hits || []).map((h) => ({ tag: 'Memory', title: h.topic, text: h.text, score: h.score })),
                    ...(results.faq_hits || []).map((h) => ({ tag: 'FAQ', title: h.question || h.topic, text: h.text, score: h.score })),
                  ].map((item, idx) => (
                    <div key={idx} className="rounded-xl border border-line bg-bg/60 p-2.5 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-medium">
                          <span className="mr-1.5 rounded bg-accent-soft px-1.5 py-0.5 text-[10px] text-accent">{item.tag}</span>
                          {item.title}
                        </span>
                        <ScoreBar score={item.score} />
                      </div>
                      <p className="mt-1 line-clamp-2 text-muted">{item.text}</p>
                    </div>
                  ))}
                  {!results.document_hits?.length && !results.memory_hits?.length && !results.faq_hits?.length && (
                    <p className="rounded-xl border border-dashed border-line p-4 text-center text-xs text-muted">No matching vectors found.</p>
                  )}
                </div>
              ) : (
                <p className="mt-3 text-xs text-muted">Query across all three ChromaDB collections using cosine similarity.</p>
              )}
            </div>
          </div>
        </section>

        {/* 04 — Analytics & Recent Activity */}
        <section aria-label="Analytics and Recent Activity">
          <SectionHeader index="04" title="Analytics & Recent Activity" subtitle="Per-agent latency breakdown and quick-resume conversations." />
          <div className="grid gap-4 lg:grid-cols-12">
            <div className="card-elev overflow-hidden rounded-2xl lg:col-span-6">
              <div className="flex items-center justify-between border-b border-line px-4 py-3">
                <span className="flex items-center gap-2 text-sm font-semibold"><Activity className="size-4 text-accent" /> Agent Performance</span>
                <button onClick={() => navigate('settings')} className="text-xs font-medium text-accent hover:underline">Settings</button>
              </div>
              {metrics.length === 0 ? (
                <div className="p-8 text-center">
                  <Sparkles className="mx-auto size-6 text-muted" />
                  <p className="mt-2 text-sm font-medium">No runs recorded yet</p>
                  <p className="mt-1 text-xs text-muted">Send a message in Chat to populate agent metrics.</p>
                </div>
              ) : (
                <table className="w-full text-left text-sm">
                  <thead className="bg-bg/60 text-[11px] uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-4 py-2 font-medium">Agent</th>
                      <th className="px-3 py-2 text-right font-medium">Runs</th>
                      <th className="px-3 py-2 text-right font-medium">Avg Latency</th>
                      <th className="px-4 py-2 text-right font-medium">Tokens</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {metrics.map((m) => {
                      const width = Math.max(8, Math.round(((m.avg_latency_ms || 0) / maxLatency) * 100))
                      return (
                        <tr key={m.agent}>
                          <td className="px-4 py-2.5">
                            <p className="font-medium capitalize">{m.agent}</p>
                            <div className="mt-1 h-1.5 w-24 overflow-hidden rounded-full bg-raised">
                              <div className="brand-gradient h-full rounded-full" style={{ width: `${width}%` }} />
                            </div>
                          </td>
                          <td className="tabular px-3 py-2.5 text-right">{m.runs}</td>
                          <td className="tabular px-3 py-2.5 text-right text-muted">{fmtMs(m.avg_latency_ms)}</td>
                          <td className="tabular px-4 py-2.5 text-right font-medium">{(m.tokens || 0).toLocaleString()}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              )}
            </div>

            <div className="card-elev flex flex-col rounded-2xl lg:col-span-6">
              <div className="flex items-center justify-between border-b border-line px-4 py-3">
                <span className="flex items-center gap-2 text-sm font-semibold"><MessageSquare className="size-4 text-accent" /> Recent Conversations</span>
                <button onClick={() => navigate('chat')} className="text-xs font-medium text-accent hover:underline">View chat</button>
              </div>
              {recent.length === 0 ? (
                <p className="p-6 text-sm text-muted">No conversations yet. Start a chat to build searchable history.</p>
              ) : (
                <ul className="divide-y divide-line">
                  {recent.slice(0, 5).map((c) => (
                    <li key={c.id}>
                      <button onClick={() => navigate('chat', c.id)} className="flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left hover:bg-bg/70">
                        <div className="min-w-0 flex-1">
                          <p className="flex items-center gap-1.5 truncate text-sm font-medium">
                            {c.pinned && <Pin className="size-3 shrink-0 text-accent" />}
                            <span className="truncate">{c.title}</span>
                          </p>
                          {c.preview && <p className="truncate text-xs text-muted">{c.preview}</p>}
                        </div>
                        <span className="tabular shrink-0 text-xs text-muted">{c.message_count || 0} msgs</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {topics.length > 0 && (
                <div className="mt-auto flex flex-wrap items-center gap-1.5 border-t border-line bg-bg/40 px-4 py-2.5">
                  <span className="mr-1 text-[10px] font-semibold uppercase tracking-wider text-muted">Topics:</span>
                  {topics.slice(0, 5).map((t) => (
                    <button key={t.topic} onClick={() => sendPromptToChat(`Give me key insights about ${t.topic}.`)}
                      className="rounded-full border border-line bg-surface px-2.5 py-0.5 text-[11px] font-medium hover:border-accent hover:text-accent">
                      {t.topic}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}
