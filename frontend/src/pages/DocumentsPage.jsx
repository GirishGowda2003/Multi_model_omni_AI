import { useCallback, useEffect, useState } from 'react'
import { AlertCircle, Download, FileText, Loader2, Sparkles, Trash2, Upload } from 'lucide-react'
import Dropzone from '../components/Dropzone'
import Markdown from '../components/Markdown'
import { CopyButton } from '../components/Message'
import { api } from '../services/api'
import { checkFile, kindOf } from '../services/format'

const DOC_TYPES = ['report', 'proposal', 'guide', 'summary', 'faq', 'readme']

export default function DocumentsPage() {
  const [tab, setTab] = useState('library') // 'library' | 'create'
  const [docs, setDocs] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState(null)
  const [asking, setAsking] = useState(false)

  // GenAI document creator
  const [docTitle, setDocTitle] = useState('')
  const [docType, setDocType] = useState('report')
  const [genPrompt, setGenPrompt] = useState('')
  const [indexDoc, setIndexDoc] = useState(true)
  const [genBusy, setGenBusy] = useState(false)
  const [generated, setGenerated] = useState(null)
  const [downloadUrl, setDownloadUrl] = useState(null)

  const load = useCallback(async () => { try { setDocs(await api.documents()) } catch (e) { setError(e.message) } }, [])
  useEffect(() => { load() }, [load])
  useEffect(() => () => downloadUrl && URL.revokeObjectURL(downloadUrl), [downloadUrl])

  const upload = async (files) => {
    const f = files[0]
    const err = checkFile(f) || (kindOf(f.name) !== 'document' ? 'Only PDF and DOCX files can be added here.' : null)
    if (err) return setError(err)
    setBusy(true); setError(null)
    try { await api.uploadDocument(f); await load() } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  const remove = async (d) => {
    if (!window.confirm(`Delete “${d.filename}” and its search index?`)) return
    try { await api.deleteDocument(d.id); await load() } catch (e) { setError(e.message) }
  }

  const ask = async () => {
    setAsking(true); setError(null); setResult(null)
    try { setResult(await api.queryDocuments(question.trim())) } catch (e) { setError(e.message) } finally { setAsking(false) }
  }

  const generate = async (e) => {
    e.preventDefault()
    if (!genPrompt.trim()) return
    setGenBusy(true); setError(null); setGenerated(null); setDownloadUrl(null)
    try {
      const res = await api.generateDocument({
        prompt: genPrompt.trim(),
        doc_type: docType,
        title: docTitle.trim() || null,
        index_in_chromadb: indexDoc,
      })
      setGenerated(res)
      if (res.upload_id) setDownloadUrl(await api.fileUrl(res.upload_id).catch(() => null))
      await load()
    } catch (err) { setError(err.message) } finally { setGenBusy(false) }
  }

  return (
    <div className="h-full overflow-y-auto px-4 py-6 sm:px-8 sm:py-8">
      <div className="mx-auto max-w-3xl space-y-5">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">Document Studio</h1>
            <p className="mt-1 text-sm text-muted">Index PDF/DOCX files for cited RAG answers or generate structured DOCX documents with AI.</p>
          </div>
          <div className="inline-flex rounded-xl border border-line bg-surface p-1" role="tablist">
            <button role="tab" aria-selected={tab === 'library'} onClick={() => setTab('library')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-sm font-medium ${tab === 'library' ? 'bg-accent-soft text-accent' : 'text-muted hover:text-ink'}`}>
              <Upload className="size-3.5" /> Library & Q&A
            </button>
            <button role="tab" aria-selected={tab === 'create'} onClick={() => setTab('create')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-sm font-medium ${tab === 'create' ? 'brand-gradient text-white shadow-sm' : 'text-muted hover:text-ink'}`}>
              <Sparkles className="size-3.5" /> Create with AI
            </button>
          </div>
        </div>

        {error && <p role="alert" className="flex items-start gap-2 rounded-xl bg-bad-soft px-3.5 py-2.5 text-sm text-bad"><AlertCircle className="mt-0.5 size-4 shrink-0" />{error}</p>}

        {tab === 'library' ? (
          <div className="card-elev space-y-5 rounded-2xl p-5">
            <Dropzone onFiles={upload} accept=".pdf,.docx" disabled={busy} label={busy ? 'Reading and indexing…' : 'Drop a PDF or DOCX here or choose one'} />
            <section aria-label="Your documents">
              {docs.length === 0 ? <p className="text-sm text-muted">No documents yet.</p> : (
                <ul className="divide-y divide-line rounded-xl border border-line bg-bg">
                  {docs.map((d) => (
                    <li key={d.id} className="flex items-center gap-3 px-3 py-2.5 text-sm">
                      <FileText className="size-4 shrink-0 text-accent" aria-hidden />
                      <span className="min-w-0 flex-1 truncate">{d.filename}</span>
                      <span className="tabular text-xs text-muted">{d.pages} {d.pages === 1 ? 'page' : 'pages'}, {d.chunks} passages</span>
                      <button aria-label={`Delete ${d.filename}`} onClick={() => remove(d)} className="rounded p-1 text-muted hover:bg-raised hover:text-bad"><Trash2 className="size-4" /></button>
                    </li>
                  ))}
                </ul>
              )}
            </section>
            <div className="flex gap-2">
              <input aria-label="Question about your documents" value={question} onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && question.trim() && !asking && ask()}
                placeholder="Ask about your documents" className="min-w-0 flex-1 rounded-xl border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent" maxLength={2000} />
              <button onClick={ask} disabled={!question.trim() || asking || docs.length === 0}
                className="flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-accent-ink disabled:opacity-40">
                {asking && <Loader2 className="size-4 animate-spin" aria-hidden />}Ask
              </button>
            </div>
            {result && (
              <div className="rounded-xl border border-line bg-bg p-4" aria-live="polite">
                <Markdown>{result.answer}</Markdown>
                {result.citations?.length > 0 && (
                  <details className="mt-3 text-sm">
                    <summary className="cursor-pointer text-muted">Passages used</summary>
                    <ul className="mt-2 space-y-2">{result.citations.map((c) => <li key={c.ref}><span className="font-medium">[{c.ref}] {c.filename}, p.{c.page}</span><p className="text-muted">{c.snippet}…</p></li>)}</ul>
                  </details>
                )}
              </div>
            )}
          </div>
        ) : (
          <form onSubmit={generate} className="card-elev space-y-4 rounded-2xl p-5">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="block text-xs font-medium text-muted">
                Document title
                <input value={docTitle} onChange={(e) => setDocTitle(e.target.value)} placeholder="Optional title…"
                  className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm text-ink outline-none focus:border-accent" />
              </label>
              <label className="block text-xs font-medium text-muted">
                Document type
                <select value={docType} onChange={(e) => setDocType(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm capitalize text-ink outline-none focus:border-accent">
                  {DOC_TYPES.map((t) => <option key={t} value={t}>{t}</option>)}
                </select>
              </label>
            </div>
            <label className="block text-sm font-medium">
              Instructions
              <textarea value={genPrompt} onChange={(e) => setGenPrompt(e.target.value)} rows={4} maxLength={4000}
                placeholder="Describe what to write (e.g. 'Create a technical architecture proposal for a RAG system using ChromaDB and FastAPI')…"
                className="mt-1.5 w-full rounded-xl border border-line bg-bg px-3.5 py-2.5 text-sm font-normal outline-none focus:border-accent" />
            </label>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-muted">
              <input type="checkbox" checked={indexDoc} onChange={(e) => setIndexDoc(e.target.checked)} />
              Automatically index generated document into ChromaDB for Q&A
            </label>
            <button type="submit" disabled={!genPrompt.trim() || genBusy}
              className="brand-gradient inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-medium text-white shadow-sm disabled:opacity-40">
              {genBusy ? <Loader2 className="size-4 animate-spin" /> : <Sparkles className="size-4" />}
              {genBusy ? 'Generating document…' : 'Generate DOCX Document'}
            </button>

            {generated && (
              <div className="space-y-3 rounded-2xl border border-line bg-bg p-4" aria-live="polite">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2.5">
                  <div>
                    <p className="text-sm font-semibold">{generated.title}</p>
                    <p className="text-xs text-muted">
                      {generated.filename}{generated.document_id ? ` · Indexed (${generated.chunks} chunks in ChromaDB)` : ''}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <CopyButton text={generated.content} label="Copy document" />
                    {downloadUrl && (
                      <a href={downloadUrl} download={generated.filename}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium hover:border-accent hover:text-accent">
                        <Download className="size-3.5" /> Download DOCX
                      </a>
                    )}
                  </div>
                </div>
                <div className="max-h-96 overflow-y-auto pr-1">
                  <Markdown>{generated.content}</Markdown>
                </div>
              </div>
            )}
          </form>
        )}
      </div>
    </div>
  )
}
