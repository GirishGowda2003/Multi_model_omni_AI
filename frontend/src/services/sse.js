// Parses a text/event-stream body (from fetch) into JSON events. Handles events split across chunks.
export async function* parseSSE(body) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buf += decoder.decode(value, { stream: true })
      let idx
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const raw = buf.slice(0, idx)
        buf = buf.slice(idx + 2)
        const data = raw.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trimStart()).join('\n')
        if (data) {
          try { yield JSON.parse(data) } catch { /* ignore malformed event */ }
        }
      }
    }
  } finally {
    reader.releaseLock?.()
  }
}
