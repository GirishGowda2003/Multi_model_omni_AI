import { useEffect, useRef, useState } from 'react'
import { Activity, BookOpen, Brain, Database, FileText, Film, Image as ImageIcon, Mic, Sparkles } from 'lucide-react'
import { useApp } from '../context/AppContext'
import { useChat } from '../hooks/useChat'
import { api } from '../services/api'
import Composer from '../components/Composer'
import Message from '../components/Message'
import ActivityPanel from '../components/ActivityPanel'
import { checkFile } from '../services/format'

const STARTERS = [
  { Icon: ImageIcon, text: 'Create an image of a futuristic city at sunset', prompt: 'Create an image of a futuristic city at sunset' },
  { Icon: Mic, text: 'Generate a spoken audio intro or transcribe a clip', prompt: 'Generate a short welcoming audio intro for OmniAI.' },
  { Icon: Film, text: 'Create a storyboard video or analyze a recording', prompt: 'Create a 4-scene video storyboard explaining how RAG works.' },
  { Icon: FileText, text: 'Generate a DOCX report or ask about your PDFs', prompt: 'Generate a concise report on vector databases and ChromaDB.' },
]

export default function ChatPage({ showActivity, setShowActivity }) {
  const { route, navigate, refreshConversations, activeTopic, pendingPrompt, setPendingPrompt } = useApp()
  const chat = useChat({ onConversationChanged: refreshConversations })
  const [files, setFiles] = useState([])
  const [drag, setDrag] = useState(false)
  const [dropProblem, setDropProblem] = useState(null)
  const [showFaqs, setShowFaqs] = useState(false)
  const [faqs, setFaqs] = useState([])
  const end = useRef(null)

  useEffect(() => {
    if (route.id && route.id !== chat.conversationId) chat.load(route.id)
    if (!route.id && chat.conversationId) chat.reset()
  }, [route.id]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (chat.conversationId && route.id !== chat.conversationId) navigate('chat', chat.conversationId)
  }, [chat.conversationId]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [chat.messages])

  // Load saved FAQs when user opens the inline FAQ strip
  useEffect(() => {
    if (!showFaqs) return
    const topic = chat.topic || activeTopic
    api.listFaqs(topic === 'General' ? '' : topic).then(setFaqs).catch(() => setFaqs([]))
  }, [showFaqs, chat.topic, activeTopic])

  // Hand off prompts clicked from Knowledge & FAQs or Dashboard straight into this single chat
  useEffect(() => {
    if (!pendingPrompt || chat.status !== 'idle') return
    const text = pendingPrompt
    setPendingPrompt(null)
    chat.run({ text })
  }, [pendingPrompt, chat.status]) // eslint-disable-line react-hooks/exhaustive-deps

  const busy = chat.status !== 'idle'
  const lastAssistant = [...chat.messages].reverse().find((m) => m.role === 'assistant')
  const steps = busy || !lastAssistant ? chat.liveSteps : (lastAssistant.trace?.length ? lastAssistant.trace : chat.liveSteps)

  const onDrop = (e) => {
    e.preventDefault(); setDrag(false)
    const ok = []; let problem = null
    for (const f of Array.from(e.dataTransfer.files)) { const err = checkFile(f); err ? (problem = err) : ok.push(f) }
    setDropProblem(problem); setFiles((cur) => [...cur, ...ok].slice(0, 6))
  }

  const handleSaveFaq = async (assistantMsg) => {
    const idx = chat.messages.findIndex((x) => x.id === assistantMsg.id)
    const prevUser = idx > 0 ? chat.messages[idx - 1] : null
    try {
      await api.createFaq({
        topic: chat.topic || 'General',
        question: prevUser?.role === 'user' ? prevUser.content : 'Saved chat insight',
        answer: assistantMsg.content,
        conversation_id: chat.conversationId,
      })
    } catch { /* silent best-effort */ }
  }

  return (
    <div className="flex h-full min-w-0">
      <section
        className="relative flex min-w-0 flex-1 flex-col"
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={(e) => { if (e.currentTarget === e.target) setDrag(false) }}
        onDrop={onDrop}
        aria-label="Conversation"
      >
        {drag && (
          <div className="pointer-events-none absolute inset-3 z-20 grid place-items-center rounded-2xl border-2 border-dashed border-accent bg-accent-soft/80 text-sm font-medium text-accent">
            Drop files to attach
          </div>
        )}

        {/* Slim top context bar */}
        <div className="flex items-center justify-between gap-2 border-b border-line/70 bg-surface/60 px-4 py-2 backdrop-blur-sm">
          <div className="flex min-w-0 items-center gap-2 text-xs text-muted">
            <span className="inline-flex items-center gap-1 rounded-full bg-accent-soft px-2 py-0.5 font-medium text-accent">
              <Brain className="size-3" /> 24K context
            </span>
            <span className="hidden items-center gap-1 rounded-full bg-raised px-2 py-0.5 sm:inline-flex">
              <Database className="size-3 text-accent-2" /> ChromaDB memory
            </span>
            {chat.topic && <span className="truncate font-medium text-ink">{chat.topic}</span>}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-expanded={showFaqs}
              onClick={() => setShowFaqs((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${showFaqs ? 'border-accent bg-accent-soft text-accent' : 'border-line bg-surface hover:border-accent hover:text-accent'}`}
            >
              <BookOpen className="size-3.5" /> Frequent questions
            </button>
            <button onClick={() => setShowActivity(true)} className="flex items-center gap-1.5 rounded-lg border border-line px-2.5 py-1 text-xs lg:hidden">
              <Activity className="size-3.5" />Activity
            </button>
          </div>
        </div>

        {/* Collapsible inline Frequent Questions bar (single unified chatbot!) */}
        {showFaqs && (
          <div className="border-b border-line bg-bg/70 px-4 py-2.5">
            <div className="mx-auto flex max-w-3xl flex-wrap items-center gap-1.5">
              {faqs.length > 0 ? faqs.slice(0, 8).map((f) => (
                <button
                  key={f.id}
                  type="button"
                  disabled={busy}
                  onClick={() => { setShowFaqs(false); chat.run({ text: f.question }) }}
                  className="rounded-full border border-line bg-surface px-3 py-1 text-xs transition-colors hover:border-accent hover:text-accent disabled:opacity-50"
                >
                  {f.question}
                </button>
              )) : (
                <p className="text-xs text-muted">
                  No saved FAQs yet. Click <span className="font-medium text-ink">Save FAQ</span> under any answer or visit{' '}
                  <button type="button" onClick={() => navigate('faqs')} className="text-accent underline">Knowledge & FAQs</button> to generate a topic pack.
                </p>
              )}
            </div>
          </div>
        )}

        <div className="flex-1 overflow-y-auto" role="log" aria-live="polite" aria-label="Messages">
          {chat.messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col justify-center px-6 py-10">
              <div className="brand-gradient mb-5 grid size-12 place-items-center rounded-2xl text-white shadow-md">
                <Sparkles className="size-6" aria-hidden />
              </div>
              <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">What would you like to work on?</h1>
              <p className="mt-2 max-w-lg text-sm leading-relaxed text-muted">
                One unified AI chat: ask questions, recall ChromaDB memory, analyze attachments, or say{' '}
                <span className="font-medium text-ink">“create an image of…”</span> to generate media right here.
              </p>
              <ul className="mt-6 grid gap-2.5 sm:grid-cols-2">
                {STARTERS.map(({ Icon, text, prompt }) => (
                  <li key={text}>
                    <button
                      type="button"
                      onClick={() => chat.run({ text: prompt })}
                      className="card-elev flex w-full items-start gap-3 rounded-2xl p-3.5 text-left text-sm transition-colors hover:border-accent"
                    >
                      <span className="grid size-8 shrink-0 place-items-center rounded-xl bg-accent-soft text-accent">
                        <Icon className="size-4" aria-hidden />
                      </span>
                      <span className="leading-snug">{text}</span>
                    </button>
                  </li>
                ))}
              </ul>
              {chat.error && <p role="alert" className="mt-4 text-sm text-bad">{chat.error.message}</p>}
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6 px-4 py-6 sm:px-6">
              {chat.messages.map((m, i) => (
                <Message
                  key={m.id}
                  m={m}
                  isLast={i === chat.messages.length - 1}
                  canRegenerate={!busy}
                  onRegenerate={chat.regenerate}
                  onDecide={chat.decide}
                  onSaveFaq={handleSaveFaq}
                />
              ))}
              <div ref={end} />
            </div>
          )}
        </div>
        {dropProblem && <p role="alert" className="mx-auto max-w-3xl px-6 pb-1 text-sm text-bad">{dropProblem}</p>}
        <Composer
          busy={busy}
          status={chat.status}
          files={files}
          setFiles={setFiles}
          onStop={chat.stop}
          onSend={(p) => { setDropProblem(null); chat.run(p) }}
        />
      </section>

      <div className="hidden w-80 shrink-0 border-l border-line lg:block">
        <ActivityPanel
          steps={steps}
          running={busy}
          usage={lastAssistant?.usage}
          totalMs={lastAssistant?.totalMs}
          contextStats={chat.contextStats}
        />
      </div>
      {showActivity && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Agent activity">
          <button className="absolute inset-0 bg-black/40" aria-label="Close activity" onClick={() => setShowActivity(false)} />
          <div className="absolute inset-x-0 bottom-0 max-h-[75%] overflow-hidden rounded-t-2xl border-t border-line">
            <ActivityPanel
              steps={steps}
              running={busy}
              usage={lastAssistant?.usage}
              totalMs={lastAssistant?.totalMs}
              contextStats={chat.contextStats}
            />
          </div>
        </div>
      )}
    </div>
  )
}
