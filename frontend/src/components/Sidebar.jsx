import { useMemo, useState } from 'react'
import {
  BookOpen, FileText, Film, Image as ImageIcon, LayoutDashboard,
  MessageSquarePlus, Mic, Pin, PinOff, Search, Settings, Sparkles, Trash2,
} from 'lucide-react'
import { useApp } from '../context/AppContext'
import { api } from '../services/api'

const NAV = [
  { page: 'dashboard', label: 'Dashboard', Icon: LayoutDashboard },
  { page: 'faqs', label: 'Knowledge & FAQs', Icon: BookOpen },
]

const TOOLS = [
  { page: 'image', label: 'Image Studio', Icon: ImageIcon },
  { page: 'audio', label: 'Audio Studio', Icon: Mic },
  { page: 'video', label: 'Video Studio', Icon: Film },
  { page: 'documents', label: 'Document Studio', Icon: FileText },
]

function groupConversations(items) {
  const pinned = []
  const today = []
  const earlier = []
  const startOfToday = new Date(); startOfToday.setHours(0, 0, 0, 0)
  for (const c of items) {
    if (c.pinned) { pinned.push(c); continue }
    const d = c.updated_at ? new Date(c.updated_at) : null
    if (d && d >= startOfToday) today.push(c)
    else earlier.push(c)
  }
  return [
    { key: 'pinned', label: 'Pinned', items: pinned },
    { key: 'today', label: 'Today', items: today },
    { key: 'earlier', label: 'Earlier', items: earlier },
  ].filter((g) => g.items.length > 0)
}

export default function Sidebar({ onNavigate }) {
  const { route, navigate, conversations, convError, refreshConversations } = useApp()
  const [search, setSearch] = useState('')
  const go = (page, id) => { navigate(page, id); onNavigate?.() }

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    if (!q) return conversations
    return conversations.filter((c) =>
      (c.title || '').toLowerCase().includes(q)
      || (c.topic || '').toLowerCase().includes(q)
      || (c.preview || '').toLowerCase().includes(q)
    )
  }, [conversations, search])

  const groups = useMemo(() => groupConversations(filtered), [filtered])

  const togglePin = async (e, c) => {
    e.stopPropagation()
    try { await api.updateConversation(c.id, { pinned: !c.pinned }); await refreshConversations() } catch { /* noop */ }
  }

  const remove = async (e, id) => {
    e.stopPropagation()
    if (!window.confirm('Delete this conversation? This can’t be undone.')) return
    try {
      await api.deleteConversation(id)
      await refreshConversations()
      if (route.page === 'chat' && route.id === id) go('chat')
    } catch { /* surfaced by list refresh */ }
  }

  const item = (active) =>
    `flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-sm transition-colors ${
      active ? 'bg-accent-soft font-medium text-accent' : 'text-ink hover:bg-raised'
    }`

  return (
    <nav aria-label="Main" className="flex h-full flex-col bg-surface">
      {/* Brand + New chat */}
      <div className="px-3 pb-2 pt-4">
        <button onClick={() => go('dashboard')} className="flex w-full items-center gap-2.5 px-2 pb-3 text-left">
          <span className="brand-gradient grid size-8 shrink-0 place-items-center rounded-xl text-white shadow-sm">
            <Sparkles className="size-4" aria-hidden />
          </span>
          <div>
            <p className="text-base font-semibold leading-none tracking-tight">OmniAI</p>
            <p className="mt-0.5 text-[10px] font-medium uppercase tracking-wider text-muted">GPT + ChromaDB</p>
          </div>
        </button>
        <button
          onClick={() => go('chat')}
          className="brand-gradient flex w-full items-center justify-center gap-2 rounded-xl px-3 py-2 text-sm font-medium text-white shadow-sm transition-opacity hover:opacity-95"
        >
          <MessageSquarePlus className="size-4" aria-hidden />New chat
        </button>
      </div>

      {/* Primary Workspace Views */}
      <div className="space-y-0.5 px-3 py-1.5">
        {NAV.map(({ page, label, Icon }) => (
          <button key={page} onClick={() => go(page)} className={item(route.page === page || (page === 'faqs' && route.page === 'topic-bot'))} aria-current={route.page === page ? 'page' : undefined}>
            <Icon className="size-4" aria-hidden />{label}
          </button>
        ))}
      </div>

      {/* Multimodal Tools */}
      <div className="space-y-0.5 px-3 py-1.5">
        <p className="px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-muted">Tools</p>
        {TOOLS.map(({ page, label, Icon }) => (
          <button key={page} onClick={() => go(page)} className={item(route.page === page || (page === 'faqs' && route.page === 'topic-bot'))} aria-current={route.page === page ? 'page' : undefined}>
            <Icon className="size-4" aria-hidden />{label}
          </button>
        ))}
      </div>

      {/* Chat History with Search + Pin */}
      <div className="mt-2 flex min-h-0 flex-1 flex-col px-3">
        <div className="flex items-center justify-between px-2.5 pb-1.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted">Chat history</p>
          {conversations.length > 0 && <span className="tabular text-[10px] text-muted">{conversations.length}</span>}
        </div>
        <div className="relative mb-2 px-0.5">
          <Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted" aria-hidden />
          <input
            aria-label="Search chat history"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search chats…"
            className="w-full rounded-lg border border-line bg-bg py-1.5 pl-8 pr-2.5 text-xs outline-none focus:border-accent"
          />
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto pb-2">
          {convError && <p role="alert" className="px-2.5 py-1 text-xs text-bad">{convError.message}</p>}
          {!convError && filtered.length === 0 && (
            <p className="px-2.5 py-1 text-xs text-muted">
              {search ? 'No matching chats.' : 'No conversations yet. Send a message to start one.'}
            </p>
          )}
          {groups.map((g) => (
            <div key={g.key} className="mb-2.5">
              {groups.length > 1 && <p className="px-2.5 pb-1 text-[10px] font-medium text-muted">{g.label}</p>}
              <ul className="space-y-0.5">
                {g.items.map((c) => (
                  <li key={c.id} className="group relative">
                    <button
                      onClick={() => go('chat', c.id)}
                      className={item(route.page === 'chat' && route.id === c.id)}
                      title={c.title}
                    >
                      {c.pinned && <Pin className="size-3 shrink-0 text-accent" aria-hidden />}
                      <span className="truncate pr-12">{c.title}</span>
                    </button>
                    <div className="absolute right-1.5 top-1/2 flex -translate-y-1/2 items-center gap-0.5 opacity-0 transition-opacity focus-within:opacity-100 group-hover:opacity-100">
                      <button
                        aria-label={c.pinned ? `Unpin ${c.title}` : `Pin ${c.title}`}
                        onClick={(e) => togglePin(e, c)}
                        className="rounded p-1 text-muted hover:bg-line hover:text-accent"
                      >
                        {c.pinned ? <PinOff className="size-3" /> : <Pin className="size-3" />}
                      </button>
                      <button
                        aria-label={`Delete ${c.title}`}
                        onClick={(e) => remove(e, c.id)}
                        className="rounded p-1 text-muted hover:bg-line hover:text-bad"
                      >
                        <Trash2 className="size-3" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>

      {/* Settings footer */}
      <div className="border-t border-line p-3">
        <button onClick={() => go('settings')} className={item(route.page === 'settings')}>
          <Settings className="size-4" aria-hidden />Settings
        </button>
      </div>
    </nav>
  )
}
