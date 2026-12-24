import { useRef, useState } from 'react'
import { Upload } from 'lucide-react'
import { ACCEPT, checkFile } from '../services/format'

export default function Dropzone({ onFiles, accept = ACCEPT, multiple = false, label = 'Drop a file here or choose one', disabled }) {
  const input = useRef(null)
  const [over, setOver] = useState(false)
  const take = (list) => { const files = Array.from(list || []); if (files.length) onFiles(multiple ? files : files.slice(0, 1)) }
  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled) take(e.dataTransfer.files) }}
      className={`flex flex-col items-center gap-2 rounded-xl border border-dashed px-6 py-8 text-center transition-colors ${over ? 'border-accent bg-accent-soft' : 'border-line bg-surface'}`}
    >
      <Upload className="size-5 text-muted" aria-hidden />
      <p className="text-sm text-muted">{label}</p>
      <button type="button" disabled={disabled} onClick={() => input.current?.click()}
        className="rounded-lg border border-line bg-raised px-3 py-1.5 text-sm font-medium hover:border-accent disabled:opacity-50">Choose file</button>
      <input ref={input} type="file" hidden accept={accept} multiple={multiple} data-testid="file-input"
        onChange={(e) => { take(e.target.files); e.target.value = '' }} />
    </div>
  )
}
export { checkFile }
