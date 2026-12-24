import { parseSSE } from './sse'

const BASE = import.meta.env?.VITE_API_BASE ?? ''
export const KEY_STORAGE = 'omni.apiKey'

export class ApiError extends Error {
  constructor(status, body) {
    super(body?.message || `Request failed (${status})`)
    this.status = status
    this.code = body?.error || 'error'
    this.details = body?.details || {}
    this.requestId = body?.request_id
  }
}

const headers = (extra = {}) => {
  const key = localStorage.getItem(KEY_STORAGE)
  return { ...(key ? { 'X-API-Key': key } : {}), ...extra }
}

async function request(path, { method = 'GET', json, form, signal } = {}) {
  const init = { method, signal, headers: headers(json ? { 'Content-Type': 'application/json' } : {}) }
  if (json) init.body = JSON.stringify(json)
  if (form) init.body = form
  let res
  try {
    res = await fetch(BASE + path, init)
  } catch (e) {
    if (e.name === 'AbortError') throw e
    throw new ApiError(0, { error: 'network', message: 'Cannot reach the OmniAI server. Check that the backend is running.' })
  }
  if (res.status === 204) return null
  const ctype = res.headers.get('content-type') || ''
  const body = ctype.includes('json') ? await res.json() : await res.text()
  if (!res.ok) throw new ApiError(res.status, typeof body === 'object' ? body : { message: body })
  return body
}

const formWith = (file, fields = {}) => {
  const f = new FormData()
  f.append('file', file)
  Object.entries(fields).forEach(([k, v]) => f.append(k, String(v)))
  return f
}

export const api = {
  health: () => request('/api/health'),
  dashboard: () => request('/api/dashboard'),
  agents: () => request('/api/agents/status'),
  settings: () => request('/api/settings'),
  updateSettings: (body) => request('/api/settings', { method: 'PUT', json: body }),
  usage: () => request('/api/usage'),
  agentMetrics: () => request('/api/metrics/agents'),
  conversations: (q, pinnedOnly = false) => {
    const p = new URLSearchParams()
    if (q && q.trim()) p.set('q', q.trim())
    if (pinnedOnly) p.set('pinned_only', 'true')
    const qs = p.toString()
    return request(qs ? `/api/conversations?${qs}` : '/api/conversations')
  },
  conversation: (id) => request(`/api/conversations/${id}`),
  deleteConversation: (id) => request(`/api/conversations/${id}`, { method: 'DELETE' }),
  renameConversation: (id, title) => request(`/api/conversations/${id}`, { method: 'PATCH', json: { title } }),
  updateConversation: (id, body) => request(`/api/conversations/${id}`, { method: 'PATCH', json: body }),
  exportConversation: (id, format = 'markdown') => request(`/api/conversations/${id}/export?format=${format}`),
  rewind: (id) => request(`/api/conversations/${id}/rewind`, { method: 'POST' }),
  upload: (file) => request('/api/uploads', { method: 'POST', form: formWith(file) }),
  approvals: () => request('/api/approvals'),
  decide: (id, approve) => request(`/api/approvals/${id}/decision`, { method: 'POST', json: { approve } }),
  documents: () => request('/api/documents'),
  uploadDocument: (file) => request('/api/documents/upload', { method: 'POST', form: formWith(file) }),
  deleteDocument: (id) => request(`/api/documents/${id}`, { method: 'DELETE' }),
  queryDocuments: (question, document_ids) => request('/api/documents/query', { method: 'POST', json: { question, document_ids } }),
  analyzeImage: (file, question) => request('/api/image/analyze', { method: 'POST', form: formWith(file, { question }) }),
  transcribe: (file) => request('/api/audio/transcribe', { method: 'POST', form: formWith(file) }),
  audioAsk: (file, question, speak) => request('/api/audio/ask', { method: 'POST', form: formWith(file, { question, speak }) }),
  analyzeVideo: (file, question) => request('/api/video/analyze', { method: 'POST', form: formWith(file, { question }) }),
  generateImage: (body) => request('/api/generate/image', { method: 'POST', json: body }),
  generateAudio: (body) => request('/api/generate/audio', { method: 'POST', json: body }),
  generateVideo: (body) => request('/api/generate/video', { method: 'POST', json: body }),
  generateDocument: (body) => request('/api/generate/document', { method: 'POST', json: body }),
  chat: (payload, signal) => request('/api/chat', { method: 'POST', json: payload, signal }),
  // ChromaDB vector explorer & Topic FAQ Companion Chatbot
  chromadbStats: () => request('/api/chromadb/stats'),
  searchMemory: (q, limit = 8, conversationId) => {
    const p = new URLSearchParams({ q, limit: String(limit) })
    if (conversationId) p.set('conversation_id', conversationId)
    return request(`/api/memory/search?${p.toString()}`)
  },
  clearMemory: () => request('/api/memory/clear', { method: 'POST' }),
  listTopics: () => request('/api/topic-bot/topics'),
  listFaqs: (topic) => request(topic ? `/api/topic-bot/faqs?topic=${encodeURIComponent(topic)}` : '/api/topic-bot/faqs'),
  createFaq: (body) => request('/api/topic-bot/faqs', { method: 'POST', json: body }),
  deleteFaq: (id) => request(`/api/topic-bot/faqs/${id}`, { method: 'DELETE' }),
  generateFaqs: (body) => request('/api/topic-bot/faqs/generate', { method: 'POST', json: body }),
  askTopicBot: (body) => request('/api/topic-bot/ask', { method: 'POST', json: body }),
  // Authenticated file fetch -> object URL (an <audio src> can't send the X-API-Key header itself).
  async fileUrl(id) {
    const res = await fetch(`${BASE}/api/files/${id}`, { headers: headers() })
    if (!res.ok) throw new ApiError(res.status, { message: 'Could not load the file.' })
    return URL.createObjectURL(await res.blob())
  },
}

export async function* streamChat(payload, signal) {
  let res
  try {
    res = await fetch(`${BASE}/api/chat/stream`, {
      method: 'POST',
      signal,
      headers: headers({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
    })
  } catch (e) {
    if (e.name === 'AbortError') throw e
    throw new ApiError(0, { error: 'network', message: 'Cannot reach the OmniAI server. Check that the backend is running.' })
  }
  if (!res.ok) throw new ApiError(res.status, await res.json().catch(() => ({})))
  yield* parseSSE(res.body)
}
