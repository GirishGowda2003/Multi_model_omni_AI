import { useCallback, useRef, useState } from 'react'
import { api, streamChat } from '../services/api'

let seq = 0
const uid = () => `m${Date.now()}-${seq++}`

const fromStored = (m) => ({
  id: `s${m.id}`,
  role: m.role,
  content: m.content,
  trace: m.trace || [],
  agents: m.agents_used || [],
  citations: m.meta?.citations || [],
  approvals: m.meta?.pending_approvals || [],
  audioFileId: m.meta?.audio_file_id || null,
  generatedFiles: m.meta?.generated_files || [],
  attachments: m.attachments || [],
  usage: m.usage || {},
  contextStats: m.meta?.context_stats || null,
  reasoningMode: m.meta?.reasoning_mode || null,
})

export function useChat({ onConversationChanged } = {}) {
  const [conversationId, setConversationId] = useState(null)
  const [topic, setTopic] = useState(null)
  const [messages, setMessages] = useState([])
  const [liveSteps, setLiveSteps] = useState([])
  const [contextStats, setContextStats] = useState(null)
  const [status, setStatus] = useState('idle') // idle | uploading | running
  const [error, setError] = useState(null)
  const abortRef = useRef(null)
  const idRef = useRef(null)

  const setId = (id) => { idRef.current = id; setConversationId(id) }

  const reset = useCallback(() => {
    abortRef.current?.abort()
    setId(null); setTopic(null); setMessages([]); setLiveSteps([]); setContextStats(null); setStatus('idle'); setError(null)
  }, [])

  const load = useCallback(async (id) => {
    abortRef.current?.abort()
    setError(null); setLiveSteps([]); setStatus('idle')
    try {
      const conv = await api.conversation(id)
      setId(conv.id)
      setTopic(conv.topic || null)
      const mapped = conv.messages.map(fromStored)
      setMessages(mapped)
      const lastStats = [...mapped].reverse().find((m) => m.contextStats)?.contextStats || null
      setContextStats(lastStats)
    } catch (e) { setError(e); setId(null); setMessages([]) }
  }, [])

  const run = useCallback(async ({ text, files = [], attachmentIds = [], speak = false, reasoningMode = 'balanced', useMemory = true }) => {
    setError(null); setLiveSteps([])
    const aId = uid()
    setMessages((m) => [
      ...m,
      { id: uid(), role: 'user', content: text, attachments: files.map((f) => ({ filename: f.name })) },
      { id: aId, role: 'assistant', content: '', streaming: true, trace: [], agents: [], citations: [], approvals: [] },
    ])
    const patch = (p) => setMessages((ms) => ms.map((m) => (m.id === aId ? { ...m, ...p } : m)))
    const ctrl = new AbortController()
    abortRef.current = ctrl
    try {
      let ids = [...attachmentIds]
      if (files.length) {
        setStatus('uploading')
        for (const f of files) ids.push((await api.upload(f)).id)
      }
      setStatus('running')
      const payload = {
        message: text,
        conversation_id: idRef.current,
        attachment_ids: ids,
        speak,
        reasoning_mode: reasoningMode,
        use_memory: useMemory,
      }
      for await (const ev of streamChat(payload, ctrl.signal)) {
        if (ev.type === 'start') {
          setId(ev.conversation_id)
          if (ev.context_stats) setContextStats(ev.context_stats)
        } else if (ev.type === 'step') {
          setLiveSteps((s) => [...s, ev.step])
        } else if (ev.type === 'token') {
          setMessages((ms) => ms.map((m) => (m.id === aId ? { ...m, content: m.content + ev.text } : m)))
        } else if (ev.type === 'final') {
          const r = ev.response
          if (r.context_stats) setContextStats(r.context_stats)
          patch({
            content: r.response, streaming: false, trace: r.trace, agents: r.agents_used,
            citations: r.citations, approvals: r.pending_approvals, audioFileId: r.audio_file_id,
            generatedFiles: r.generated_files || [],
            usage: r.usage, totalMs: r.total_ms, contextStats: r.context_stats || null,
          })
          onConversationChanged?.(r.conversation_id)
        } else if (ev.type === 'error') {
          patch({ streaming: false, error: ev.message || 'The request failed.', content: '' })
          setError({ message: ev.message, code: ev.error, details: ev.details })
        }
      }
    } catch (e) {
      if (e.name === 'AbortError') patch({ streaming: false, content: '', error: 'Stopped.' })
      else { patch({ streaming: false, content: '', error: e.message }); setError(e) }
    } finally {
      setStatus('idle'); abortRef.current = null
      setMessages((ms) => ms.map((m) => (m.id === aId ? { ...m, streaming: false } : m)))
    }
  }, [onConversationChanged])

  const stop = useCallback(() => abortRef.current?.abort(), [])

  const regenerate = useCallback(async () => {
    if (!idRef.current || status !== 'idle') return
    try {
      const prev = await api.rewind(idRef.current)
      setMessages((ms) => { let i = ms.length - 1; while (i >= 0 && ms[i].role !== 'user') i--; return ms.slice(0, Math.max(i, 0)) })
      await run({ text: prev.message, attachmentIds: prev.attachment_ids })
    } catch (e) { setError(e) }
  }, [run, status])

  const decide = useCallback(async (approvalId, approve) => {
    const res = await api.decide(approvalId, approve)
    setMessages((ms) => ms.map((m) => ({ ...m, approvals: (m.approvals || []).map((a) => (a.id === approvalId ? { ...a, status: res.status, result: res.result } : a)) })))
    if (idRef.current) load(idRef.current)
    return res
  }, [load])

  return { conversationId, topic, messages, liveSteps, contextStats, status, error, run, stop, regenerate, load, reset, decide }
}
