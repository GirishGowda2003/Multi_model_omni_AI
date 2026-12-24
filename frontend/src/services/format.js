export const NODE_LABELS = {
  input_classifier: 'Classify input', supervisor: 'Plan with supervisor', text_agent: 'Text agent', image_agent: 'Image agent',
  audio_agent: 'Audio agent', video_agent: 'Video agent', rag_agent: 'Document agent',
  response_synthesizer: 'Combine results', final_response: 'Deliver answer', text_to_speech: 'Speak answer',
}
export const label = (node) => NODE_LABELS[node] || node
export const fmtMs = (ms) => (ms == null ? '' : ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`)

// Client-side pre-check only (the server validates content and is authoritative).
export const LIMITS_MB = { image: 10, audio: 25, video: 100, document: 20 }
const EXT = {
  image: ['png', 'jpg', 'jpeg', 'gif', 'webp'], document: ['pdf', 'docx'],
  audio: ['wav', 'mp3', 'ogg', 'flac', 'm4a'], video: ['mp4', 'webm', 'mkv', 'avi', 'mov', 'm4v'],
}
export const ACCEPT = Object.values(EXT).flat().map((e) => `.${e}`).join(',')
export function kindOf(name) {
  const ext = name.split('.').pop().toLowerCase()
  return Object.keys(EXT).find((k) => EXT[k].includes(ext)) || null
}
export function checkFile(file) {
  const kind = kindOf(file.name)
  if (!kind) return `“${file.name}” isn’t a supported type. Use images, audio, video, PDF or DOCX.`
  if (file.size > LIMITS_MB[kind] * 1024 * 1024) return `“${file.name}” is over the ${LIMITS_MB[kind]} MB limit for ${kind} files.`
  return null
}
