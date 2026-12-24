import { describe, expect, it, vi, beforeEach } from 'vitest'
import { parseSSE } from '../services/sse'
import { api, ApiError, KEY_STORAGE, streamChat } from '../services/api'
import { checkFile, kindOf, fmtMs } from '../services/format'
import { parseHash } from '../context/AppContext'

const streamOf = (chunks) => new ReadableStream({ start(c) { const enc = new TextEncoder(); chunks.forEach((x) => c.enqueue(enc.encode(x))); c.close() } })
const collect = async (it) => { const out = []; for await (const x of it) out.push(x); return out }

describe('parseSSE', () => {
  it('parses events split across arbitrary chunk boundaries', async () => {
    const raw = 'data: {"type":"start","id":1}\n\ndata: {"type":"token","text":"he'
    const out = await collect(parseSSE(streamOf([raw.slice(0, 20), raw.slice(20), 'llo"}\n\n', 'data: {"type":"final"}\n\n'])))
    expect(out).toEqual([{ type: 'start', id: 1 }, { type: 'token', text: 'hello' }, { type: 'final' }])
  })
  it('skips malformed events and keeps going', async () => {
    expect(await collect(parseSSE(streamOf(['data: {oops\n\n', 'data: {"ok":true}\n\n'])))).toEqual([{ ok: true }])
  })
  it('keeps multibyte characters intact when a chunk splits them', async () => {
    const bytes = new TextEncoder().encode('data: {"t":"héllo ✓"}\n\n')
    const s = new ReadableStream({ start(c) { c.enqueue(bytes.slice(0, 14)); c.enqueue(bytes.slice(14)); c.close() } })
    expect(await collect(parseSSE(s))).toEqual([{ t: 'héllo ✓' }])
  })
})

describe('api client', () => {
  beforeEach(() => { vi.restoreAllMocks() })
  it('sends the saved access key and JSON body', async () => {
    localStorage.setItem(KEY_STORAGE, 'secret-key')
    const f = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ ok: 1 }), { headers: { 'content-type': 'application/json' } }))
    await api.chat({ message: 'hi' })
    const [url, init] = f.mock.calls[0]
    expect(url).toBe('/api/chat'); expect(init.headers['X-API-Key']).toBe('secret-key'); expect(init.headers['Content-Type']).toBe('application/json')
    expect(JSON.parse(init.body)).toEqual({ message: 'hi' })
  })
  it('does not send a key header when none is saved', async () => {
    const f = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', { headers: { 'content-type': 'application/json' } }))
    await api.health(); expect(f.mock.calls[0][1].headers['X-API-Key']).toBeUndefined()
  })
  it('maps structured backend errors to ApiError', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ error: 'file_too_large', message: 'Too big', request_id: 'r1' }), { status: 413, headers: { 'content-type': 'application/json' } }))
    await expect(api.upload(new File(['x'], 'a.png'))).rejects.toMatchObject({ status: 413, code: 'file_too_large', message: 'Too big', requestId: 'r1' })
  })
  it('turns network failure into a readable error', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new TypeError('Failed to fetch'))
    await expect(api.health()).rejects.toThrow(/Cannot reach the OmniAI server/)
  })
  it('handles 204 responses', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(null, { status: 204 }))
    expect(await api.deleteConversation('abc')).toBeNull()
  })
  it('streamChat rejects non-200 before streaming', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ message: 'nope' }), { status: 404, headers: { 'content-type': 'application/json' } }))
    await expect(collect(streamChat({ message: 'x' }))).rejects.toBeInstanceOf(ApiError)
  })
})

describe('format helpers', () => {
  it('classifies and validates files', () => {
    expect(kindOf('Photo.JPG')).toBe('image'); expect(kindOf('a.docx')).toBe('document'); expect(kindOf('a.exe')).toBeNull()
    expect(checkFile({ name: 'a.exe', size: 1 })).toMatch(/isn’t a supported type/)
    expect(checkFile({ name: 'a.png', size: 11 * 1024 * 1024 })).toMatch(/10 MB/)
    expect(checkFile({ name: 'a.png', size: 1000 })).toBeNull()
  })
  it('formats durations', () => { expect(fmtMs(250)).toBe('250 ms'); expect(fmtMs(1500)).toBe('1.5 s') })
  it('parses hash routes and falls back to chat', () => {
    expect(parseHash('#/chat/abc123')).toEqual({ page: 'chat', id: 'abc123' })
    expect(parseHash('#/settings')).toEqual({ page: 'settings', id: null })
    expect(parseHash('#/nonsense/1').page).toBe('chat'); expect(parseHash('').page).toBe('chat')
  })
})
