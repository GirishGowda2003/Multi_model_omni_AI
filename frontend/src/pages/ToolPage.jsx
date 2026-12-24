import { useEffect, useState } from 'react'
import { AlertCircle, Download, Loader2, Sparkles, Upload } from 'lucide-react'
import Dropzone from '../components/Dropzone'
import Markdown from '../components/Markdown'
import { CopyButton } from '../components/Message'
import { api } from '../services/api'
import { checkFile, fmtMs, kindOf } from '../services/format'

const TOOLS = {
  image: {
    title: 'Image Studio',
    kind: 'image',
    accept: '.png,.jpg,.jpeg,.gif,.webp',
    hint: 'Analyze uploaded images or generate new visuals from text instructions with GenAI.',
    defaultQ: 'Describe this image in detail, list the objects you see, and transcribe any text.',
    genPlaceholder: 'Describe the image to create (e.g. "A futuristic glass library floating above clouds at sunset")…',
    run: (f, q) => api.analyzeImage(f, q),
  },
  audio: {
    title: 'Audio Studio',
    kind: 'audio',
    accept: '.wav,.mp3,.ogg,.flac,.m4a',
    hint: 'Transcribe & ask about recordings, or generate spoken audio scripts with Edge TTS.',
    defaultQ: 'Summarize this audio.',
    genPlaceholder: 'Describe what the audio should say (e.g. "A 30-second welcome intro for our AI product launch")…',
    run: (f, q, o) => (o.mode === 'transcribe' ? api.transcribe(f) : api.audioAsk(f, q, o.speak)),
    modes: true,
  },
  video: {
    title: 'Video Studio',
    kind: 'video',
    accept: '.mp4,.webm,.mkv,.avi,.mov,.m4v',
    hint: 'Analyze video keyframes or generate a multi-scene storyboard MP4 clip from a prompt.',
    defaultQ: 'Summarize this video and identify the important activities.',
    genPlaceholder: 'Describe the video storyboard (e.g. "Explain how vector databases work in 4 short scenes")…',
    run: (f, q) => api.analyzeVideo(f, q),
  },
}

const IMAGE_STYLES = ['cinematic', 'photorealistic', 'vivid', 'digital-art', '3d-render', 'anime', 'minimal']
const ASPECTS = [
  { id: 'landscape', label: '16:9 Landscape' },
  { id: 'square', label: '1:1 Square' },
  { id: 'portrait', label: '9:16 Portrait' },
]
const QUALITIES = [
  { id: '4k', label: '4K Ultra (UHD)' },
  { id: 'hd', label: 'HD (1080p)' },
  { id: 'standard', label: 'Standard' },
]
const PROMPT_MODES = [
  { id: 'exact', label: 'Exact (Strict Fidelity)' },
  { id: 'balanced', label: 'Balanced' },
  { id: 'creative', label: 'Creative' },
]

export default function ToolPage({ tool }) {
  const cfg = TOOLS[tool]
  const [tab, setTab] = useState('analyze') // 'analyze' | 'create'
  const [file, setFile] = useState(null)
  const [question, setQuestion] = useState(cfg.defaultQ)
  const [mode, setMode] = useState('ask')
  const [speak, setSpeak] = useState(false)
  const [state, setState] = useState({ status: 'idle' })
  const [audioUrl, setAudioUrl] = useState(null)

  // GenAI Creation states
  const [genPrompt, setGenPrompt] = useState('')
  const [imgStyle, setImgStyle] = useState('cinematic')
  const [imgAspect, setImgAspect] = useState('landscape')
  const [imgQuality, setImgQuality] = useState('4k')
  const [promptMode, setPromptMode] = useState('exact')
  const [verifyAccuracy, setVerifyAccuracy] = useState(true)
  const [richScene, setRichScene] = useState(false)
  const [audioMode, setAudioMode] = useState('script')
  const [sceneCount, setSceneCount] = useState(4)
  const [genState, setGenState] = useState({ status: 'idle' })
  const [genAssetUrl, setGenAssetUrl] = useState(null)

  useEffect(() => {
    setFile(null); setQuestion(cfg.defaultQ); setState({ status: 'idle' }); setAudioUrl(null)
    setGenPrompt(''); setGenState({ status: 'idle' }); setGenAssetUrl(null)
  }, [tool]) // eslint-disable-line
  useEffect(() => () => audioUrl && URL.revokeObjectURL(audioUrl), [audioUrl])
  useEffect(() => () => genAssetUrl && URL.revokeObjectURL(genAssetUrl), [genAssetUrl])

  const pick = (files) => {
    const f = files[0]
    const err = checkFile(f) || (kindOf(f.name) !== cfg.kind ? `This page takes ${cfg.kind} files.` : null)
    if (err) setState({ status: 'error', message: err }); else { setFile(f); setState({ status: 'idle' }) }
  }

  const goAnalyze = async () => {
    setState({ status: 'running' }); setAudioUrl(null)
    try {
      const res = await cfg.run(file, question, { mode, speak })
      if (res.audio_file_id) setAudioUrl(await api.fileUrl(res.audio_file_id).catch(() => null))
      setState({ status: 'done', res })
    } catch (e) { setState({ status: 'error', message: e.message }) }
  }

  const goGenerate = async (e) => {
    e?.preventDefault()
    if (!genPrompt.trim()) return
    setGenState({ status: 'running' }); setGenAssetUrl(null)
    try {
      let res
      if (tool === 'image') {
        res = await api.generateImage({
          prompt: genPrompt.trim(), style: imgStyle, aspect: imgAspect,
          quality: imgQuality, prompt_mode: promptMode,
          verify_accuracy: verifyAccuracy, rich_scene: richScene,
        })
      } else if (tool === 'audio') res = await api.generateAudio({ prompt: genPrompt.trim(), mode: audioMode })
      else res = await api.generateVideo({ prompt: genPrompt.trim(), scene_count: sceneCount })
      if (res.upload_id) setGenAssetUrl(await api.fileUrl(res.upload_id).catch(() => null))
      setGenState({ status: 'done', res })
    } catch (err) { setGenState({ status: 'error', message: err.message }) }
  }

  const text = state.res ? (state.res.answer ?? state.res.text) : ''

  return (
    <div className="h-full overflow-y-auto px-4 py-6 sm:px-8 sm:py-8">
      <div className="mx-auto max-w-3xl space-y-5">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">{cfg.title}</h1>
            <p className="mt-1 text-sm text-muted">{cfg.hint}</p>
          </div>
          <div className="inline-flex rounded-xl border border-line bg-surface p-1" role="tablist" aria-label="Studio mode">
            <button
              role="tab"
              aria-selected={tab === 'analyze'}
              onClick={() => setTab('analyze')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors ${tab === 'analyze' ? 'bg-accent-soft text-accent' : 'text-muted hover:text-ink'}`}
            >
              <Upload className="size-3.5" /> Analyze file
            </button>
            <button
              role="tab"
              aria-selected={tab === 'create'}
              onClick={() => setTab('create')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors ${tab === 'create' ? 'brand-gradient text-white shadow-sm' : 'text-muted hover:text-ink'}`}
            >
              <Sparkles className="size-3.5" /> Create with AI
            </button>
          </div>
        </div>

        {tab === 'analyze' ? (
          <div className="card-elev space-y-4 rounded-2xl p-5">
            {file ? (
              <div className="flex items-center justify-between rounded-xl border border-line bg-bg px-3 py-2 text-sm">
                <span className="truncate">{file.name} <span className="text-muted">({(file.size / 1024).toFixed(0)} KB)</span></span>
                <button onClick={() => { setFile(null); setState({ status: 'idle' }) }} className="text-muted hover:text-ink">Remove</button>
              </div>
            ) : <Dropzone onFiles={pick} accept={cfg.accept} label={`Drop ${cfg.kind} here or choose one`} />}
            {cfg.modes && (
              <fieldset className="flex flex-wrap gap-4 text-sm">
                <legend className="sr-only">Mode</legend>
                {[['ask', 'Ask about it'], ['transcribe', 'Transcript only']].map(([v, l]) => (
                  <label key={v} className="flex items-center gap-1.5"><input type="radio" name="mode" checked={mode === v} onChange={() => setMode(v)} />{l}</label>
                ))}
                <label className="ml-auto flex items-center gap-1.5"><input type="checkbox" checked={speak} disabled={mode === 'transcribe'} onChange={(e) => setSpeak(e.target.checked)} />Read answer aloud</label>
              </fieldset>
            )}
            {!(cfg.modes && mode === 'transcribe') && (
              <label className="block text-sm">
                <span className="mb-1 block font-medium">Your question</span>
                <textarea value={question} onChange={(e) => setQuestion(e.target.value)} rows={2} maxLength={4000} className="w-full rounded-xl border border-line bg-bg px-3 py-2 outline-none focus:border-accent" />
              </label>
            )}
            <button onClick={goAnalyze} disabled={!file || state.status === 'running'} className="flex items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-medium text-accent-ink disabled:opacity-40">
              {state.status === 'running' && <Loader2 className="size-4 animate-spin" aria-hidden />}{state.status === 'running' ? 'Analyzing…' : 'Analyze'}
            </button>
            {state.status === 'error' && <p role="alert" className="flex items-start gap-2 text-sm text-bad"><AlertCircle className="mt-0.5 size-4 shrink-0" />{state.message}</p>}
            {state.status === 'done' && (
              <div className="rounded-xl border border-line bg-bg p-4" aria-live="polite">
                <Markdown>{text || '*(empty result)*'}</Markdown>
                {audioUrl && <audio controls src={audioUrl} className="mt-3 w-full max-w-sm" />}
                <div className="mt-3 flex items-center gap-3 border-t border-line pt-2 text-xs text-muted">
                  <CopyButton text={text} />
                  {state.res.latency_ms != null && <span>{fmtMs(state.res.latency_ms)}</span>}
                  {state.res.metadata?.frames && <span>{state.res.metadata.frames.length} frames sampled</span>}
                  {state.res.language && <span>language: {state.res.language}</span>}
                </div>
              </div>
            )}
          </div>
        ) : (
          <form onSubmit={goGenerate} className="card-elev space-y-4 rounded-2xl p-5">
            <div>
              <label htmlFor="genai-prompt" className="mb-1.5 block text-sm font-medium">
                {tool === 'image' ? 'Image instruction' : tool === 'audio' ? 'Audio script / instruction' : 'Video storyboard prompt'}
              </label>
              <textarea
                id="genai-prompt"
                value={genPrompt}
                onChange={(e) => setGenPrompt(e.target.value)}
                rows={3}
                maxLength={2000}
                placeholder={cfg.genPlaceholder}
                className="w-full rounded-xl border border-line bg-bg px-3.5 py-2.5 text-sm outline-none focus:border-accent"
              />
            </div>

            {tool === 'image' && (
              <div className="space-y-3">
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <label className="block text-xs font-medium text-muted">
                    Style preset
                    <select aria-label="Image style" value={imgStyle} onChange={(e) => setImgStyle(e.target.value)} className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm capitalize text-ink outline-none focus:border-accent">
                      {IMAGE_STYLES.map((s) => <option key={s} value={s}>{s}</option>)}
                    </select>
                  </label>
                  <label className="block text-xs font-medium text-muted">
                    Aspect ratio
                    <select aria-label="Aspect ratio" value={imgAspect} onChange={(e) => setImgAspect(e.target.value)} className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm text-ink outline-none focus:border-accent">
                      {ASPECTS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}
                    </select>
                  </label>
                  <label className="block text-xs font-medium text-muted">
                    Quality
                    <select aria-label="Image quality" value={imgQuality} onChange={(e) => setImgQuality(e.target.value)} className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm text-ink outline-none focus:border-accent">
                      {QUALITIES.map((q) => <option key={q.id} value={q.id}>{q.label}</option>)}
                    </select>
                  </label>
                  <label className="block text-xs font-medium text-muted">
                    Prompt fidelity
                    <select aria-label="Prompt fidelity" value={promptMode} onChange={(e) => setPromptMode(e.target.value)} className="mt-1 w-full rounded-xl border border-line bg-bg px-3 py-2 text-sm text-ink outline-none focus:border-accent">
                      {PROMPT_MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                    </select>
                  </label>
                </div>
                <div className="flex flex-wrap gap-x-5 gap-y-2 text-xs text-muted">
                  <label className="flex cursor-pointer items-center gap-2">
                    <input type="checkbox" checked={verifyAccuracy} onChange={(e) => setVerifyAccuracy(e.target.checked)} />
                    <span><strong className="text-ink">Verify accuracy & auto-retry</strong> — inspect output with vision AI and regenerate if elements are missing</span>
                  </label>
                  {promptMode === 'creative' && (
                    <label className="flex cursor-pointer items-center gap-2">
                      <input type="checkbox" checked={richScene} onChange={(e) => setRichScene(e.target.checked)} />
                      <span><strong className="text-ink">Rich scene</strong> — add extra environmental storytelling layers</span>
                    </label>
                  )}
                </div>
              </div>
            )}

            {tool === 'audio' && (
              <div className="flex flex-wrap gap-4 text-sm">
                <label className="flex items-center gap-2"><input type="radio" name="amode" checked={audioMode === 'script'} onChange={() => setAudioMode('script')} />Write script with AI then speak</label>
                <label className="flex items-center gap-2"><input type="radio" name="amode" checked={audioMode === 'direct'} onChange={() => setAudioMode('direct')} />Speak exact text</label>
              </div>
            )}

            {tool === 'video' && (
              <label className="block max-w-xs text-xs font-medium text-muted">
                Scenes ({sceneCount})
                <input type="range" min={2} max={6} value={sceneCount} onChange={(e) => setSceneCount(Number(e.target.value))} className="mt-2 w-full accent-indigo-500" />
              </label>
            )}

            <button
              type="submit"
              disabled={!genPrompt.trim() || genState.status === 'running'}
              className="brand-gradient inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-medium text-white shadow-sm disabled:opacity-40"
            >
              {genState.status === 'running' ? <Loader2 className="size-4 animate-spin" /> : <Sparkles className="size-4" />}
              {genState.status === 'running' ? `Generating ${tool}…` : `Generate ${tool}`}
            </button>

            {genState.status === 'error' && (
              <p role="alert" className="flex items-start gap-2 rounded-xl bg-bad-soft px-3 py-2.5 text-sm text-bad">
                <AlertCircle className="mt-0.5 size-4 shrink-0" />{genState.message}
              </p>
            )}

            {genState.status === 'done' && (
              <div className="space-y-3 rounded-2xl border border-line bg-bg p-4" aria-live="polite">
                {tool === 'image' && genAssetUrl && (
                  <img src={genAssetUrl} alt={genState.res.prompt} className="max-h-[460px] w-full rounded-xl object-contain" />
                )}
                {tool === 'audio' && genAssetUrl && (
                  <audio controls src={genAssetUrl} className="w-full" />
                )}
                {tool === 'video' && genAssetUrl && (
                  <video controls src={genAssetUrl} className="max-h-[420px] w-full rounded-xl bg-black" />
                )}
                {tool === 'image' && (
                  <div className="space-y-2 text-xs text-muted">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-md bg-accent-soft px-2 py-0.5 font-semibold uppercase text-accent">
                        {genState.res.quality || '4k'}
                      </span>
                      {genState.res.prompt_mode && (
                        <span className="rounded-md bg-raised px-2 py-0.5 font-medium capitalize text-ink">
                          {genState.res.prompt_mode}
                        </span>
                      )}
                      {genState.res.accuracy_score != null && (
                        <span className={`rounded-md px-2 py-0.5 font-semibold ${
                          genState.res.accuracy_score >= 8
                            ? 'bg-ok-soft text-ok'
                            : genState.res.accuracy_score >= 6
                              ? 'bg-warn-soft text-warn'
                              : 'bg-bad-soft text-bad'
                        }`}>
                          {genState.res.accuracy_score}/10 match{genState.res.attempts > 1 ? ` · ${genState.res.attempts} tries` : ''}
                        </span>
                      )}
                      <span className="tabular font-medium text-ink">
                        {genState.res.native_width && (genState.res.native_width !== genState.res.width || genState.res.native_height !== genState.res.height)
                          ? `${genState.res.native_width}×${genState.res.native_height} native → ${genState.res.width}×${genState.res.height} px`
                          : `${genState.res.width} × ${genState.res.height} px`}
                      </span>
                      <span className="rounded-md bg-raised px-2 py-0.5 font-mono text-[11px]">
                        {genState.res.provider}{genState.res.model ? ` · ${genState.res.model}` : ''}
                      </span>
                    </div>
                    {(genState.res.accuracy_feedback || genState.res.missing_elements?.length > 0) && (
                      <div className="rounded-xl border border-line bg-surface p-2.5 text-ink">
                        {genState.res.accuracy_feedback && <p>{genState.res.accuracy_feedback}</p>}
                        {genState.res.missing_elements?.length > 0 && (
                          <p className="mt-1 text-muted">
                            Missing/weak: {genState.res.missing_elements.join(', ')}
                          </p>
                        )}
                      </div>
                    )}
                    <details className="rounded-xl border border-line bg-surface p-2.5">
                      <summary className="cursor-pointer font-medium text-ink">Prompt sent to model</summary>
                      <p className="mt-1.5 leading-relaxed">{genState.res.enhanced_prompt}</p>
                    </details>
                    {genState.res.note && (
                      <p className="rounded-xl border border-warn/30 bg-warn-soft/50 px-3 py-2 text-warn">
                        {genState.res.note}
                      </p>
                    )}
                  </div>
                )}
                {tool === 'audio' && genState.res.script && (
                  <div className="rounded-xl border border-line bg-surface p-3 text-xs">
                    <p className="font-medium text-ink">Generated script</p>
                    <p className="mt-1 leading-relaxed text-muted">{genState.res.script}</p>
                  </div>
                )}
                {tool === 'video' && genState.res.scenes?.length > 0 && (
                  <div className="grid gap-2 sm:grid-cols-2">
                    {genState.res.scenes.map((sc, i) => (
                      <div key={i} className="rounded-xl border border-line bg-surface p-3 text-xs">
                        <p className="text-[10px] font-semibold uppercase tracking-wider text-accent">Scene {i + 1}</p>
                        <p className="mt-0.5 font-medium text-ink">{sc.title}</p>
                        <p className="mt-1 text-muted">{sc.narration}</p>
                      </div>
                    ))}
                  </div>
                )}
                {genAssetUrl && (
                  <a
                    href={genAssetUrl}
                    download={genState.res.filename || `omniai_${tool}`}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-line bg-surface px-3.5 py-2 text-xs font-medium hover:border-accent hover:text-accent"
                  >
                    <Download className="size-3.5" /> Download {genState.res.filename}
                  </a>
                )}
              </div>
            )}
          </form>
        )}
      </div>
    </div>
  )
}
