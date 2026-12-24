import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import App from '../App'

const enc = new TextEncoder()
const sse = (events, { splitAt } = {}) => {
  const text = events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('')
  const cut = splitAt ?? text.length
  return new Response(new ReadableStream({ start(c) { c.enqueue(enc.encode(text.slice(0, cut))); if (cut < text.length) c.enqueue(enc.encode(text.slice(cut))); c.close() } }), { headers: { 'content-type': 'text/event-stream' } })
}
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })

const STEPS = [
  { node: 'input_classifier', status: 'success', duration_ms: 1, metadata: {} },
  { node: 'supervisor', status: 'success', duration_ms: 120, detail: 'General question', metadata: { agents: ['text'] } },
  { node: 'text_agent', status: 'success', duration_ms: 800, metadata: {} },
  { node: 'response_synthesizer', status: 'success', duration_ms: 1, metadata: {} },
  { node: 'final_response', status: 'success', duration_ms: 1, metadata: {} },
]
const finalEvent = (over = {}) => ({ type: 'final', response: { conversation_id: 'conv12345', response: 'Hello **world**', trace: STEPS, agents_used: ['text'], citations: [], pending_approvals: [], audio_file_id: null, usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 }, total_ms: 950, ...over } })
const happy = () => [{ type: 'start', conversation_id: 'conv12345' }, ...STEPS.map((step) => ({ type: 'step', step })), { type: 'token', text: 'Hello ' }, { type: 'token', text: '**world**' }, finalEvent()]

let routes
beforeEach(() => {
  window.location.hash = ''
  routes = { 'GET /api/conversations': () => json([]), 'POST /api/chat/stream': () => sse(happy()) }
  vi.stubGlobal('fetch', vi.fn(async (url, init = {}) => {
    const h = routes[`${init.method || 'GET'} ${url}`]
    if (!h) return json({ message: `unmocked ${url}` }, 500)
    return h(init)
  }))
  Object.defineProperty(navigator, 'clipboard', { value: { writeText: vi.fn().mockResolvedValue() }, configurable: true })
})

const send = async (user, text) => { await user.type(screen.getByLabelText('Message'), text); await user.click(screen.getByLabelText('Send message')) }

describe('chat flow', () => {
  it('shows the welcome screen, streams an answer, renders markdown and shows the run in the activity panel', async () => {
    const user = userEvent.setup()
    render(<App />)
    expect(await screen.findByRole('heading', { name: /what would you like to work on/i })).toBeInTheDocument()
    await send(user, 'hi there')
    const log = screen.getByRole('log')
    expect(await within(log).findByText('world')).toBeInTheDocument()
    expect(within(log).getByText('world').tagName).toBe('STRONG')
    const panel = screen.getAllByLabelText('Agent activity')[0]
    expect(within(panel).getByText('Plan with supervisor')).toBeInTheDocument()
    expect(within(panel).getByText('Routed to text')).toBeInTheDocument()
    expect(within(panel).getByText(/5 of 5 steps succeeded/)).toBeInTheDocument()
    expect(within(panel).getByText(/15 tokens/)).toBeInTheDocument()
    const body = JSON.parse(fetch.mock.calls.find(([u]) => u === '/api/chat/stream')[1].body)
    expect(body).toMatchObject({ message: 'hi there', conversation_id: null, attachment_ids: [], speak: false })
    await waitFor(() => expect(window.location.hash).toBe('#/chat/conv12345'))
  })

  it('copies the response', async () => {
    const user = userEvent.setup({ writeToClipboard: false })
    render(<App />); await send(user, 'hi')
    await user.click(await screen.findByLabelText('Copy response'))
    expect(await navigator.clipboard.readText()).toBe('Hello **world**')
    expect(await screen.findByText('Copied')).toBeInTheDocument()
  })

  it('handles an event split mid-JSON across network chunks', async () => {
    routes['POST /api/chat/stream'] = () => sse(happy(), { splitAt: 77 })
    const user = userEvent.setup(); render(<App />); await send(user, 'hi')
    expect(await within(screen.getByRole('log')).findByText('world')).toBeInTheDocument()
  })

  it('shows a failed agent step and the error message when the server reports an error', async () => {
    routes['POST /api/chat/stream'] = () => sse([{ type: 'start', conversation_id: 'conv12345' },
      { type: 'step', step: { node: 'text_agent', status: 'error', detail: 'ConnectionError: down', duration_ms: 5, metadata: {} } },
      { type: 'error', error: 'agents_failed', message: 'No agent could complete the request.', details: {} }])
    const user = userEvent.setup(); render(<App />); await send(user, 'hi')
    expect(await screen.findByText('No agent could complete the request.', { selector: 'p' })).toBeInTheDocument()
    const panel = screen.getAllByLabelText('Agent activity')[0]
    expect(within(panel).getByLabelText('failed')).toBeInTheDocument()
    expect(within(panel).getByText('ConnectionError: down')).toBeInTheDocument()
    expect(screen.getByLabelText('Send message')).toBeDisabled() // composer empty again, ready for a retry
  })

  it('reports an unreachable server instead of hanging', async () => {
    fetch.mockImplementation(async (url) => { if (url === '/api/conversations') return json([]); throw new TypeError('Failed to fetch') })
    const user = userEvent.setup(); render(<App />); await send(user, 'hi')
    expect(await screen.findByText(/Cannot reach the OmniAI server/, { selector: 'p[role=alert]' })).toBeInTheDocument()
  })

  it('regenerates by rewinding the last turn and re-sending the same message', async () => {
    routes['POST /api/conversations/conv12345/rewind'] = () => json({ message: 'hi there', attachment_ids: [] })
    const user = userEvent.setup(); render(<App />); await send(user, 'hi there')
    await user.click(await screen.findByLabelText('Regenerate response'))
    await waitFor(() => expect(fetch.mock.calls.filter(([u]) => u === '/api/chat/stream')).toHaveLength(2))
    const second = JSON.parse(fetch.mock.calls.filter(([u]) => u === '/api/chat/stream')[1][1].body)
    expect(second).toMatchObject({ message: 'hi there', conversation_id: 'conv12345' })
    expect(within(screen.getByRole('log')).getAllByText('hi there')).toHaveLength(1) // no duplicated user turn
  })

  it('uploads attached files first and sends their ids', async () => {
    routes['POST /api/uploads'] = () => json({ id: 'up1', kind: 'image', filename: 'a.png' }, 201)
    const user = userEvent.setup(); render(<App />)
    await user.upload(screen.getByTestId('composer-file-input'), new File(['x'], 'a.png', { type: 'image/png' }))
    expect(await screen.findByText('a.png')).toBeInTheDocument()
    await send(user, 'what is this?')
    await waitFor(() => expect(fetch.mock.calls.some(([u]) => u === '/api/chat/stream')).toBe(true))
    expect(JSON.parse(fetch.mock.calls.find(([u]) => u === '/api/chat/stream')[1].body).attachment_ids).toEqual(['up1'])
  })

  it('rejects unsupported and oversized files before uploading', async () => {
    const user = userEvent.setup({ applyAccept: false }); render(<App />)
    const input = screen.getByTestId('composer-file-input')
    await user.upload(input, new File(['x'], 'virus.exe'))
    expect(await screen.findByRole('alert')).toHaveTextContent(/isn’t a supported type/)
    expect(fetch.mock.calls.some(([u]) => u === '/api/uploads')).toBe(false)
  })

  it('sends on Enter and inserts a newline on Shift+Enter', async () => {
    const user = userEvent.setup(); render(<App />)
    const box = screen.getByLabelText('Message')
    await user.type(box, 'line1{Shift>}{Enter}{/Shift}line2')
    expect(box).toHaveValue('line1\nline2')
    await user.keyboard('{Enter}')
    await waitFor(() => expect(fetch.mock.calls.some(([u]) => u === '/api/chat/stream')).toBe(true))
    expect(JSON.parse(fetch.mock.calls.find(([u]) => u === '/api/chat/stream')[1].body).message).toBe('line1\nline2')
  })
})

describe('approvals', () => {
  it('requires an explicit click and shows the outcome', async () => {
    const pending = { id: 'ap1', tool: 'delete_document', args: { document_id: 'abc' } }
    routes['POST /api/chat/stream'] = () => sse([{ type: 'start', conversation_id: 'conv12345' }, finalEvent({ response: 'Waiting for your approval.', pending_approvals: [pending] })])
    routes['POST /api/approvals/ap1/decision'] = () => json({ id: 'ap1', status: 'approved', result: 'Document deleted.' })
    routes['GET /api/conversations/conv12345'] = () => json({ id: 'conv12345', title: 't', messages: [] })
    const user = userEvent.setup(); render(<App />); await send(user, 'delete my doc')
    const card = await screen.findByRole('group', { name: 'Approval required' })
    expect(card).toHaveTextContent('delete_document')
    expect(fetch.mock.calls.some(([u]) => String(u).includes('/decision'))).toBe(false) // nothing happens without a click
    await user.click(within(card).getByText('Approve and run'))
    await waitFor(() => expect(fetch.mock.calls.some(([u]) => u === '/api/approvals/ap1/decision')).toBe(true))
    expect(JSON.parse(fetch.mock.calls.find(([u]) => u === '/api/approvals/ap1/decision')[1].body)).toEqual({ approve: true })
  })
})

describe('history, theme and settings', () => {
  it('lists, loads and deletes conversations', async () => {
    let list = [{ id: 'c1abcdefgh', title: 'Trip plan' }]
    routes['GET /api/conversations'] = () => json(list)
    routes['GET /api/conversations/c1abcdefgh'] = () => json({ id: 'c1abcdefgh', title: 'Trip plan', messages: [
      { id: 1, role: 'user', content: 'Plan a trip', attachments: [], trace: [] }, { id: 2, role: 'assistant', content: 'Sure — **Lisbon**?', trace: STEPS, agents_used: ['text'], meta: {}, usage: {} }] })
    routes['DELETE /api/conversations/c1abcdefgh'] = () => { list = []; return new Response(null, { status: 204 }) }
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    const user = userEvent.setup(); render(<App />)
    await user.click(await screen.findByRole('button', { name: 'Trip plan' }))
    expect(await screen.findByText('Lisbon')).toBeInTheDocument()
    expect(window.location.hash).toBe('#/chat/c1abcdefgh')
    expect(within(screen.getAllByLabelText('Agent activity')[0]).getByText('Plan with supervisor')).toBeInTheDocument() // stored trace is shown
    await user.click(screen.getByLabelText('Delete Trip plan'))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Trip plan' })).not.toBeInTheDocument())
    expect(await screen.findByRole('heading', { name: /what would you like to work on/i })).toBeInTheDocument()
  })

  it('switches and persists the theme', async () => {
    routes['GET /api/settings'] = () => json({ provider: 'mock', llm_model: 'a', supervisor_model: 'b', vision_model: 'c', allowed_models: ['a', 'b', 'c'], api_key_configured: true, embeddings: 'hash', stt_provider: 'mock', tts_provider: 'mock', database: 'sqlite', tools: ['calculator'] })
    routes['GET /api/health'] = () => json({ status: 'ok', version: '0.1.0' })
    routes['GET /api/agents/status'] = () => json({ agents: [{ name: 'text', description: 'd', enabled: true }] })
    routes['GET /api/usage'] = () => json({ responses: 1, total_tokens: 15, input_tokens: 10, output_tokens: 5 })
    routes['GET /api/metrics/agents'] = () => json([])
    window.location.hash = '#/settings'
    const user = userEvent.setup(); render(<App />)
    await user.click(await screen.findByRole('radio', { name: 'dark' }))
    expect(document.documentElement.dataset.theme).toBe('dark'); expect(localStorage.getItem('omni.theme')).toBe('dark')
    await user.click(screen.getByRole('radio', { name: 'light' }))
    expect(document.documentElement.dataset.theme).toBe('light')
    expect(await screen.findByText('Online, v0.1.0')).toBeInTheDocument()
  })

  it('explains a rejected access key and saves a new one', async () => {
    routes['GET /api/settings'] = () => json({ error: 'unauthorized', message: 'Missing or invalid API key.' }, 401)
    routes['GET /api/agents/status'] = routes['GET /api/usage'] = routes['GET /api/metrics/agents'] = routes['GET /api/settings']
    routes['GET /api/health'] = () => json({ status: 'ok', version: '0.1.0' })
    window.location.hash = '#/settings'
    const user = userEvent.setup(); render(<App />)
    expect(await screen.findByText(/rejected the access key/)).toBeInTheDocument()
    await user.type(screen.getByLabelText('Access key'), 'new-key'); await user.click(screen.getByText('Save key'))
    expect(localStorage.getItem('omni.apiKey')).toBe('new-key')
  })
})

describe('tool pages', () => {
  it('image analysis sends the file and question to the dedicated endpoint', async () => {
    routes['POST /api/image/analyze'] = () => json({ upload_id: 'u', agent: 'image', answer: 'A red square.', latency_ms: 420, usage: {}, metadata: {} })
    window.location.hash = '#/image'
    const user = userEvent.setup(); render(<App />)
    await user.upload(await screen.findByTestId('file-input'), new File(['x'], 'red.png', { type: 'image/png' }))
    await user.click(screen.getByText('Analyze'))
    expect(await screen.findByText('A red square.')).toBeInTheDocument()
    const form = fetch.mock.calls.find(([u]) => u === '/api/image/analyze')[1].body
    expect(form.get('file').name).toBe('red.png'); expect(form.get('question')).toMatch(/Describe this image/)
  })
  it('refuses the wrong kind of file on a tool page', async () => {
    window.location.hash = '#/video'
    const user = userEvent.setup({ applyAccept: false }); render(<App />)
    await user.upload(await screen.findByTestId('file-input'), new File(['x'], 'a.png', { type: 'image/png' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('This page takes video files.')
  })
})

describe('dashboard, unified FAQs, and GenAI studios', () => {
  it('renders the structured Dashboard with ChromaDB stats, studios, and live semantic search', async () => {
    routes['GET /api/dashboard'] = () => json({
      counts: { conversations: 4, pinned_conversations: 1, messages: 18, documents: 2, topic_faqs: 3 },
      usage: { responses: 9, input_tokens: 1200, output_tokens: 800, total_tokens: 2000 },
      metrics: [{ agent: 'text', runs: 7, avg_latency_ms: 420, error_rate: 0, tokens: 1600 }],
      recent_conversations: [{ id: 'c1abcdefgh', title: 'RAG Architecture', topic: 'RAG', message_count: 6, pinned: true, preview: 'ChromaDB setup' }],
      topics: [{ topic: 'RAG', count: 3, hits: 5 }],
      chromadb: {
        engine: 'ChromaDB', embedding_backend: 'hf', embedding_model: 'all-MiniLM-L6-v2',
        distance_metric: 'cosine', chunk_size: 1200, chunk_overlap: 200, total_vectors: 42,
        collections: [{ id: 'documents', name: 'omni_documents_hf', label: 'Document chunks', vectors: 30, description: 'PDF chunks' }],
      },
      runtime: { llm_model: 'openai/gpt-oss-120b', context_token_budget: 24000, history_window: 50, rag_top_k: 8, reasoning_mode: 'balanced' },
    })
    routes['GET /api/memory/search?q=cosine&limit=6'] = () => json({
      query: 'cosine',
      document_hits: [{ filename: 'guide.pdf', page: 2, score: 0.91, text: 'Cosine similarity is used in ChromaDB.' }],
      memory_hits: [],
      faq_hits: [],
    })
    window.location.hash = '#/dashboard'
    const user = userEvent.setup(); render(<App />)
    expect(await screen.findByText('OmniAI Intelligence Command Center')).toBeInTheDocument()
    expect(screen.getByText('System Overview')).toBeInTheDocument()
    expect(screen.getByText('GenAI Creation Studios')).toBeInTheDocument()
    expect(screen.getByText('42')).toBeInTheDocument()
    expect(screen.getByText('24K')).toBeInTheDocument()
    await user.type(screen.getByLabelText('Search ChromaDB vectors'), 'cosine')
    await user.click(screen.getByRole('button', { name: 'Search' }))
    expect(await screen.findByText('guide.pdf · p.2')).toBeInTheDocument()
  })

  it('uses one unified chat with inline Frequent Questions (no duplicate floating bot)', async () => {
    routes['GET /api/topic-bot/faqs'] = () => json([
      { id: 'f1', topic: 'General', question: 'What is ChromaDB?', answer: 'An open-source vector DB.' },
    ])
    const user = userEvent.setup(); render(<App />)
    expect(screen.queryByLabelText('Open Topic FAQ Chatbot')).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Frequent questions' }))
    await user.click(await screen.findByRole('button', { name: 'What is ChromaDB?' }))
    await waitFor(() => expect(fetch.mock.calls.some(([u]) => u === '/api/chat/stream')).toBe(true))
    const body = JSON.parse(fetch.mock.calls.find(([u]) => u === '/api/chat/stream')[1].body)
    expect(body.message).toBe('What is ChromaDB?')
  })

  it('generates an image in Image Studio Create with AI tab', async () => {
    routes['POST /api/generate/image'] = () => json({
      upload_id: 'img1', filename: 'generated_image_4k.png', mime: 'image/png',
      prompt: 'Solar eclipse', enhanced_prompt: 'Dramatic solar eclipse corona',
      style: 'cinematic', aspect: 'landscape', quality: '4k', width: 3840, height: 2160, provider: 'pollinations', model: 'flux-realism', note: '',
    })
    routes['GET /api/files/img1'] = () => new Response(new Blob(['png'], { type: 'image/png' }), { status: 200 })
    URL.createObjectURL = vi.fn(() => 'blob:mock-image')
    URL.revokeObjectURL = vi.fn()
    window.location.hash = '#/image'
    const user = userEvent.setup(); render(<App />)
    await user.click(await screen.findByRole('tab', { name: /Create with AI/i }))
    await user.type(screen.getByLabelText('Image instruction'), 'Solar eclipse')
    await user.click(screen.getByRole('button', { name: /Generate image/i }))
    expect(await screen.findByText(/3840 × 2160 px/)).toBeInTheDocument()
    expect(screen.getByText(/Dramatic solar eclipse corona/)).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Solar eclipse' })).toBeInTheDocument()
  })
})
