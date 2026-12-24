import { useCallback, useEffect, useState } from 'react'
import { CheckCircle2, XCircle } from 'lucide-react'
import { useApp } from '../context/AppContext'
import { api } from '../services/api'

function Row({ label, children }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line py-3 last:border-0">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className="text-sm">{children}</dd>
    </div>
  )
}
const Status = ({ ok, text }) => (
  <span className="flex items-center gap-1.5">
    {ok ? <CheckCircle2 className="size-4 text-ok" aria-hidden /> : <XCircle className="size-4 text-bad" aria-hidden />}
    {text}
  </span>
)

export default function SettingsPage() {
  const { theme, setTheme, apiKey, setApiKey, refreshConversations } = useApp()
  const [keyDraft, setKeyDraft] = useState(apiKey)
  const [health, setHealth] = useState(null)
  const [cfg, setCfg] = useState(null)
  const [agents, setAgents] = useState([])
  const [usage, setUsage] = useState(null)
  const [metrics, setMetrics] = useState([])
  const [error, setError] = useState(null)
  const [saved, setSaved] = useState(null)

  const load = useCallback(async () => {
    setError(null)
    api.health().then(setHealth).catch(() => setHealth({ status: 'unreachable' }))
    try {
      const [c, a, u, m] = await Promise.all([api.settings(), api.agents(), api.usage(), api.agentMetrics()])
      setCfg(c); setAgents(a.agents); setUsage(u); setMetrics(m)
    } catch (e) { setCfg(null); setError(e.status === 401 ? 'The server rejected the access key. Enter a valid key below.' : e.message) }
  }, [])
  useEffect(() => { load() }, [load, apiKey])

  const updateCfg = async (patch, msg = 'Settings updated.') => {
    setSaved(null); setError(null)
    try {
      const next = await api.updateSettings(patch)
      setCfg((cur) => ({ ...cur, ...next }))
      setSaved(msg)
    } catch (e) { setError(e.message) }
  }

  const select = 'rounded-lg border border-line bg-bg px-2.5 py-1.5 text-sm outline-none focus:border-accent'

  return (
    <div className="h-full overflow-y-auto px-4 py-8 sm:px-8">
      <div className="mx-auto max-w-3xl space-y-6">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Settings</h1>
          <p className="mt-1 text-sm text-muted">Configure appearance, models, expanded context window, and ChromaDB memory.</p>
        </div>
        {error && <p role="alert" className="rounded-xl bg-bad-soft px-4 py-3 text-sm text-bad">{error}</p>}
        {saved && <p role="status" className="rounded-xl bg-ok-soft px-4 py-2.5 text-sm text-ok">{saved}</p>}

        <section className="card-elev rounded-2xl p-5">
          <h2 className="text-sm font-semibold">Appearance</h2>
          <div className="mt-3 inline-flex rounded-xl border border-line bg-bg p-1" role="radiogroup" aria-label="Theme">
            {['light', 'dark', 'system'].map((t) => (
              <button
                key={t}
                role="radio"
                aria-checked={theme === t}
                onClick={() => setTheme(t)}
                className={`rounded-lg px-4 py-1.5 text-sm capitalize transition-colors ${theme === t ? 'bg-accent-soft font-medium text-accent' : 'text-muted hover:text-ink'}`}
              >
                {t}
              </button>
            ))}
          </div>
        </section>

        <section className="card-elev rounded-2xl p-5">
          <h2 className="text-sm font-semibold">Access key</h2>
          <p className="mt-1 text-sm text-muted">
            The key your server administrator gave you (sent as <code className="font-mono">X-API-Key</code>). Kept in this browser only.
          </p>
          <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); setApiKey(keyDraft.trim()); refreshConversations() }}>
            <input
              type="password"
              autoComplete="off"
              aria-label="Access key"
              value={keyDraft}
              onChange={(e) => setKeyDraft(e.target.value)}
              placeholder="Not needed in local development"
              className="min-w-0 flex-1 rounded-xl border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent"
            />
            <button className="rounded-xl bg-accent px-4 py-2 text-sm font-medium text-accent-ink">Save key</button>
          </form>
        </section>

        {cfg && (
          <section className="card-elev rounded-2xl p-5">
            <h2 className="text-sm font-semibold">Context Window & ChromaDB Retrieval</h2>
            <p className="mt-1 text-xs text-muted">Tune how much conversation history and vector context OmniAI feeds into every answer.</p>
            <dl className="mt-2">
              <Row label="Context token budget">
                <select
                  aria-label="Context token budget"
                  className={select}
                  value={cfg.context_token_budget || 24000}
                  onChange={(e) => updateCfg({ context_token_budget: Number(e.target.value) }, 'Context window budget updated.')}
                >
                  {[8000, 16000, 24000, 32000, 64000, 100000].map((v) => <option key={v} value={v}>{(v / 1000).toFixed(0)}K tokens</option>)}
                </select>
              </Row>
              <Row label="History window size">
                <select
                  aria-label="History window size"
                  className={select}
                  value={cfg.history_window || 50}
                  onChange={(e) => updateCfg({ history_window: Number(e.target.value) }, 'History window updated.')}
                >
                  {[20, 30, 50, 80, 120].map((v) => <option key={v} value={v}>{v} messages</option>)}
                </select>
              </Row>
              <Row label="Max output tokens">
                <select
                  aria-label="Max output tokens"
                  className={select}
                  value={cfg.max_output_tokens || 4096}
                  onChange={(e) => updateCfg({ max_output_tokens: Number(e.target.value) }, 'Max output tokens updated.')}
                >
                  {[1024, 2048, 4096, 8192, 16384].map((v) => <option key={v} value={v}>{v.toLocaleString()} tokens</option>)}
                </select>
              </Row>
              <Row label="RAG passages retrieved (top_k)">
                <select
                  aria-label="RAG top k"
                  className={select}
                  value={cfg.rag_top_k || 8}
                  onChange={(e) => updateCfg({ rag_top_k: Number(e.target.value) }, 'RAG top_k updated.')}
                >
                  {[3, 5, 8, 12, 16].map((v) => <option key={v} value={v}>{v} chunks</option>)}
                </select>
              </Row>
              <Row label="ChromaDB chat memory recall">
                <label className="inline-flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={cfg.enable_chat_memory ?? true}
                    onChange={(e) => updateCfg({ enable_chat_memory: e.target.checked }, 'ChromaDB memory setting updated.')}
                  />
                  <span>{(cfg.enable_chat_memory ?? true) ? 'Enabled' : 'Disabled'}</span>
                </label>
              </Row>
            </dl>
          </section>
        )}

        {cfg && (
          <section className="card-elev rounded-2xl p-5">
            <h2 className="text-sm font-semibold">Image Generation Accuracy</h2>
            <p className="mt-1 text-xs text-muted">
              Control prompt fidelity, vision QA auto-retry, and which provider generates images.
            </p>
            <dl className="mt-2">
              <Row label="Image provider">
                <select
                  aria-label="Image provider"
                  className={select}
                  value={cfg.image_gen_provider || 'auto'}
                  onChange={(e) => updateCfg({ image_gen_provider: e.target.value }, 'Image provider updated.')}
                >
                  {['auto', 'openai', 'openai_compatible', 'huggingface', 'pollinations', 'local'].map((p) => (
                    <option key={p} value={p}>{p}</option>
                  ))}
                </select>
              </Row>
              <Row label="Configured providers">
                <span className="font-mono text-xs text-muted">
                  {(cfg.configured_image_providers || ['pollinations_public']).join(', ')}
                </span>
              </Row>
              <Row label="Default prompt fidelity">
                <select
                  aria-label="Default prompt fidelity"
                  className={select}
                  value={cfg.image_prompt_mode || 'exact'}
                  onChange={(e) => updateCfg({ image_prompt_mode: e.target.value }, 'Prompt fidelity updated.')}
                >
                  <option value="exact">Exact (strict)</option>
                  <option value="balanced">Balanced</option>
                  <option value="creative">Creative</option>
                </select>
              </Row>
              <Row label="Vision QA & auto-retry">
                <label className="inline-flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={cfg.image_verify_accuracy ?? true}
                    onChange={(e) => updateCfg({ image_verify_accuracy: e.target.checked }, 'Vision QA setting updated.')}
                  />
                  <span>{(cfg.image_verify_accuracy ?? true) ? 'Enabled' : 'Disabled'}</span>
                </label>
              </Row>
              <Row label="Max auto-retry attempts">
                <select
                  aria-label="Max auto-retry attempts"
                  className={select}
                  value={cfg.image_max_attempts || 2}
                  onChange={(e) => updateCfg({ image_max_attempts: Number(e.target.value) }, 'Max retry attempts updated.')}
                >
                  {[1, 2, 3].map((n) => <option key={n} value={n}>{n} {n === 1 ? 'attempt' : 'attempts'}</option>)}
                </select>
              </Row>
            </dl>
          </section>
        )}

        <section className="card-elev rounded-2xl p-5">
          <h2 className="text-sm font-semibold">Server status</h2>
          <dl className="mt-1">
            <Row label="API"><Status ok={health?.status === 'ok'} text={health ? (health.status === 'ok' ? `Online, v${health.version}` : 'Unreachable') : 'Checking…'} /></Row>
            {cfg && <>
              <Row label="LLM provider">{cfg.provider} <span className="ml-2 inline-flex"><Status ok={cfg.api_key_configured} text={cfg.api_key_configured ? 'Key configured' : 'No key configured'} /></span></Row>
              <Row label="Answer model">
                <select aria-label="Answer model" className={select} value={cfg.llm_model} onChange={(e) => updateCfg({ llm_model: e.target.value }, 'Model updated for all users of this server.')}>
                  {[...new Set([cfg.llm_model, ...cfg.allowed_models])].map((m) => <option key={m}>{m}</option>)}
                </select>
              </Row>
              <Row label="Routing model">
                <select aria-label="Routing model" className={select} value={cfg.supervisor_model} onChange={(e) => updateCfg({ supervisor_model: e.target.value }, 'Model updated for all users of this server.')}>
                  {[...new Set([cfg.supervisor_model, ...cfg.allowed_models])].map((m) => <option key={m}>{m}</option>)}
                </select>
              </Row>
              <Row label="Vision model">
                <select aria-label="Vision model" className={select} value={cfg.vision_model} onChange={(e) => updateCfg({ vision_model: e.target.value }, 'Model updated for all users of this server.')}>
                  {[...new Set([cfg.vision_model, ...cfg.allowed_models])].map((m) => <option key={m}>{m}</option>)}
                </select>
              </Row>
              <Row label="Embeddings">{cfg.embeddings === 'hash' ? 'Keyword matching (install ML extras for semantic search)' : 'Semantic (sentence-transformers)'}</Row>
              <Row label="Speech">{`${cfg.stt_provider} speech-to-text, ${cfg.tts_provider} text-to-speech`}</Row>
              <Row label="Database">{cfg.database}</Row>
              <Row label="Tools">{cfg.tools.join(', ')}</Row>
            </>}
          </dl>
        </section>

        <section className="card-elev rounded-2xl p-5">
          <h2 className="text-sm font-semibold">Agents</h2>
          <ul className="mt-1">
            {agents.map((a) => (
              <li key={a.name} className="flex items-center justify-between gap-3 border-b border-line py-2.5 text-sm last:border-0">
                <div><p className="font-medium capitalize">{a.name} agent</p><p className="text-xs text-muted">{a.description}</p></div>
                <Status ok={a.enabled} text={a.enabled ? 'Ready' : 'Not available'} />
              </li>
            ))}
          </ul>
        </section>

        {usage && (
          <section className="card-elev rounded-2xl p-5">
            <h2 className="text-sm font-semibold">Usage</h2>
            <p className="mt-1 text-sm text-muted">
              {usage.responses} responses, {usage.total_tokens.toLocaleString()} tokens ({usage.input_tokens.toLocaleString()} in, {usage.output_tokens.toLocaleString()} out).
            </p>
            {metrics.length > 0 && (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <caption className="sr-only">Agent performance</caption>
                  <thead className="text-xs text-muted">
                    <tr><th className="py-1 pr-4 font-medium">Agent</th><th className="pr-4 font-medium">Runs</th><th className="pr-4 font-medium">Avg latency</th><th className="pr-4 font-medium">Error rate</th><th className="font-medium">Tokens</th></tr>
                  </thead>
                  <tbody>
                    {metrics.map((m) => (
                      <tr key={m.agent} className="border-t border-line tabular">
                        <td className="py-1.5 pr-4 capitalize">{m.agent}</td>
                        <td className="pr-4">{m.runs}</td>
                        <td className="pr-4">{Math.round(m.avg_latency_ms)} ms</td>
                        <td className="pr-4">{(m.error_rate * 100).toFixed(0)}%</td>
                        <td>{m.tokens.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  )
}
