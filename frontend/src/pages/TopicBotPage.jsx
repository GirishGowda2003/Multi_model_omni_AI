import { useCallback, useEffect, useState } from 'react'
import { BookOpen, Database, Loader2, MessageSquare, Plus, Sparkles, Trash2 } from 'lucide-react'
import Markdown from '../components/Markdown'
import { useApp } from '../context/AppContext'
import { api } from '../services/api'

export default function TopicBotPage() {
  const { sendPromptToChat } = useApp()
  const [topics, setTopics] = useState([])
  const [recentTopics, setRecentTopics] = useState([])
  const [selected, setSelected] = useState('')
  const [faqs, setFaqs] = useState([])
  const [newTopic, setNewTopic] = useState('General')
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState('')
  const [genTopic, setGenTopic] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const load = useCallback(async (topicFilter) => {
    try {
      const [tRes, fRes] = await Promise.all([api.listTopics(), api.listFaqs(topicFilter)])
      setTopics(tRes.topics || [])
      setRecentTopics(tRes.recent_chat_topics || [])
      setFaqs(fRes || [])
    } catch (e) { setError(e.message) }
  }, [])

  useEffect(() => { load(selected) }, [load, selected])

  const addFaq = async (e) => {
    e.preventDefault()
    if (!question.trim() || !answer.trim()) return
    setBusy(true); setError(null)
    try {
      await api.createFaq({ topic: newTopic.trim() || 'General', question: question.trim(), answer: answer.trim() })
      setQuestion(''); setAnswer('')
      await load(selected)
    } catch (err) { setError(err.message) } finally { setBusy(false) }
  }

  const generatePack = async (e) => {
    e.preventDefault()
    if (!genTopic.trim()) return
    setBusy(true); setError(null)
    try {
      await api.generateFaqs({ topic: genTopic.trim(), count: 4 })
      setSelected(genTopic.trim())
      setGenTopic('')
      await load(selected)
    } catch (err) { setError(err.message) } finally { setBusy(false) }
  }

  const remove = async (id) => {
    try { await api.deleteFaq(id); await load(selected) } catch (err) { setError(err.message) }
  }

  return (
    <div className="h-full overflow-y-auto px-4 py-6 sm:px-8 sm:py-8">
      <div className="mx-auto max-w-5xl space-y-6">
        <div className="hero-mesh card-elev flex flex-col justify-between gap-4 rounded-3xl p-6 sm:flex-row sm:items-center">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-accent-soft px-2.5 py-1 text-xs font-medium text-accent">
              <Database className="size-3.5" /> ChromaDB FAQ Knowledge Bank
            </div>
            <h1 className="mt-3 text-2xl font-semibold tracking-tight">Knowledge & Frequent Questions</h1>
            <p className="mt-1 text-sm text-muted">
              Manage reusable Q&A packs indexed in ChromaDB. Click any question to ask it directly in your main OmniAI chat.
            </p>
          </div>
          <button
            onClick={() => sendPromptToChat(selected ? `Summarize everything we know about ${selected}.` : 'Summarize my saved Knowledge & FAQs.')}
            className="brand-gradient inline-flex shrink-0 items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium text-white shadow-sm"
          >
            <MessageSquare className="size-4" /> Ask in Main Chat
          </button>
        </div>

        {error && <p role="alert" className="rounded-xl bg-bad-soft px-4 py-3 text-sm text-bad">{error}</p>}

        {/* Auto-generate FAQ Pack */}
        <form onSubmit={generatePack} className="card-elev flex flex-col gap-3 rounded-2xl p-5 sm:flex-row sm:items-center">
          <div className="flex-1">
            <label htmlFor="gen-topic" className="block text-sm font-medium">Auto-generate FAQ pack with GenAI</label>
            <input
              id="gen-topic"
              value={genTopic}
              onChange={(e) => setGenTopic(e.target.value)}
              placeholder="Enter any topic (e.g. Kubernetes, Refund Policy, Transformers)…"
              className="mt-1.5 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent"
            />
          </div>
          <button
            type="submit"
            disabled={!genTopic.trim() || busy}
            className="brand-gradient mt-2 inline-flex shrink-0 items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium text-white disabled:opacity-40 sm:mt-6"
          >
            {busy ? <Loader2 className="size-4 animate-spin" /> : <Sparkles className="size-4" />}
            Generate 4 FAQs
          </button>
        </form>

        {/* Topics filter bar */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setSelected('')}
            className={`rounded-full px-3 py-1.5 text-xs font-medium ${!selected ? 'bg-accent text-accent-ink' : 'border border-line bg-surface text-muted hover:text-ink'}`}
          >
            All topics
          </button>
          {topics.map((t) => (
            <button
              key={t.topic}
              onClick={() => setSelected(t.topic)}
              className={`rounded-full px-3 py-1.5 text-xs font-medium ${selected === t.topic ? 'bg-accent text-accent-ink' : 'border border-line bg-surface text-muted hover:border-accent hover:text-ink'}`}
            >
              {t.topic} ({t.count})
            </button>
          ))}
          {recentTopics.map((t) => (
            <button
              key={`r-${t.topic}`}
              onClick={() => setGenTopic(t.topic)}
              className="rounded-full border border-dashed border-line bg-surface px-3 py-1.5 text-xs text-muted hover:border-accent hover:text-accent"
              title="Generate FAQs for this recent chat topic"
            >
              + {t.topic}
            </button>
          ))}
        </div>

        <div className="grid gap-6 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-7">
            <h2 className="text-sm font-semibold text-muted">Indexed FAQ entries ({faqs.length})</h2>
            {faqs.length === 0 ? (
              <div className="card-elev rounded-2xl p-8 text-center">
                <BookOpen className="mx-auto size-7 text-muted" />
                <p className="mt-2 text-sm font-medium">No FAQs saved yet</p>
                <p className="mt-1 text-xs text-muted">Generate a topic pack above or save answers directly from Chat.</p>
              </div>
            ) : (
              faqs.map((f) => (
                <article key={f.id} className="card-elev rounded-2xl p-4">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent">
                        {f.topic}
                      </span>
                      <h3 className="mt-1.5 text-sm font-semibold">{f.question}</h3>
                    </div>
                    <button
                      aria-label={`Delete FAQ ${f.question}`}
                      onClick={() => remove(f.id)}
                      className="rounded-lg p-1.5 text-muted hover:bg-bad-soft hover:text-bad"
                    >
                      <Trash2 className="size-4" />
                    </button>
                  </div>
                  <div className="mt-2 text-xs text-muted">
                    <Markdown>{f.answer}</Markdown>
                  </div>
                  <div className="mt-2 flex items-center justify-between text-[11px] text-muted">
                    <span>{f.hits || 0} recall hits</span>
                    <button onClick={() => sendPromptToChat(f.question)} className="font-medium text-accent hover:underline">
                      Ask in Chat →
                    </button>
                  </div>
                </article>
              ))
            )}
          </div>

          <form onSubmit={addFaq} className="card-elev h-fit space-y-3 rounded-2xl p-5 lg:col-span-5">
            <h2 className="flex items-center gap-2 text-sm font-semibold">
              <Plus className="size-4 text-accent" /> Add custom Q&A
            </h2>
            <div>
              <label htmlFor="faq-topic" className="text-xs font-medium text-muted">Topic</label>
              <input id="faq-topic" value={newTopic} onChange={(e) => setNewTopic(e.target.value)}
                className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent" />
            </div>
            <div>
              <label htmlFor="faq-q" className="text-xs font-medium text-muted">Question</label>
              <input id="faq-q" value={question} onChange={(e) => setQuestion(e.target.value)}
                placeholder="What question is asked frequently?"
                className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent" />
            </div>
            <div>
              <label htmlFor="faq-a" className="text-xs font-medium text-muted">Verified Answer</label>
              <textarea id="faq-a" rows={4} value={answer} onChange={(e) => setAnswer(e.target.value)}
                placeholder="Write the crisp, accurate answer…"
                className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent" />
            </div>
            <button type="submit" disabled={!question.trim() || !answer.trim() || busy}
              className="w-full rounded-xl bg-accent py-2.5 text-sm font-medium text-accent-ink disabled:opacity-40">
              Save to ChromaDB FAQ Bank
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
