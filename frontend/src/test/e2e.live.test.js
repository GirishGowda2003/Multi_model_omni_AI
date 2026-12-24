// @vitest-environment node
// Runs the frontend's real API/SSE client against a LIVE backend. Skipped unless OMNI_E2E_URL is set:
//   OMNI_E2E_URL=http://localhost:8000 OMNI_E2E_KEY=... npx vitest run src/test/e2e.live.test.js
import { describe, expect, it, beforeAll } from 'vitest'

const URL_ = process.env.OMNI_E2E_URL
const store = new Map()
let api, streamChat

describe.skipIf(!URL_)('live backend', () => {
  beforeAll(async () => {
    globalThis.localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) }
    const real = globalThis.fetch
    globalThis.fetch = (u, i) => real(String(u).startsWith('/') ? URL_ + u : u, i)
    ;({ api, streamChat } = await import('../services/api'))
  })
  const collect = async (it) => { const out = []; for await (const x of it) out.push(x); return out }

  it('rejects calls without a key', async () => {
    store.delete('omni.apiKey')
    await expect(api.conversations()).rejects.toMatchObject({ status: 401, code: 'unauthorized' })
    store.set('omni.apiKey', process.env.OMNI_E2E_KEY || '')
  })

  it('streams a real run, persists it, handles attachments, TTS and regenerate', async () => {
    const ev = await collect(streamChat({ message: 'Hello from the real frontend client', conversation_id: null, attachment_ids: [], speak: false }))
    expect(ev[0].type).toBe('start'); expect(ev.at(-1).type).toBe('final')
    expect(ev.filter((e) => e.type === 'step').map((e) => e.step.node)).toEqual(['input_classifier', 'supervisor', 'text_agent', 'response_synthesizer', 'final_response'])
    expect(ev.filter((e) => e.type === 'token').map((e) => e.text).join('')).toBe(ev.at(-1).response.response)
    const cid = ev[0].conversation_id

    const conv = await api.conversation(cid)
    expect(conv.messages).toHaveLength(2); expect(conv.messages[1].trace).toHaveLength(5)
    expect((await api.conversations()).some((c) => c.id === cid)).toBe(true)

    const png = Uint8Array.from(Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==', 'base64'))
    const up = await api.upload(new File([png], 'dot.png', { type: 'image/png' }))
    expect(up.kind).toBe('image')
    const ev2 = await collect(streamChat({ message: 'what is this?', conversation_id: cid, attachment_ids: [up.id], speak: true }))
    const fin = ev2.at(-1).response
    expect(fin.agents_used).toContain('image'); expect(fin.audio_file_id).toBeTruthy()
    const res = await fetch(`/api/files/${fin.audio_file_id}`, { headers: { 'X-API-Key': process.env.OMNI_E2E_KEY || '' } })
    expect(res.status).toBe(200); expect(res.headers.get('content-type')).toBe('audio/mpeg')

    const rew = await api.rewind(cid)
    expect(rew.message).toBe('what is this?'); expect(rew.attachment_ids[0]).toBe(up.id)
    await api.deleteConversation(cid)
    expect((await api.conversations()).some((c) => c.id === cid)).toBe(false)
  })
})
