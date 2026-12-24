import { useState } from 'react'
import { ShieldAlert } from 'lucide-react'

export default function ApprovalCard({ approval, onDecide }) {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const decided = approval.status && approval.status !== 'pending'
  const act = async (ok) => { setBusy(true); setErr(null); try { await onDecide(approval.id, ok) } catch (e) { setErr(e.message) } finally { setBusy(false) } }
  return (
    <div className="mt-3 rounded-xl border border-line bg-surface p-3 text-sm" role="group" aria-label="Approval required">
      <p className="flex items-center gap-2 font-medium"><ShieldAlert className="size-4 text-warn" aria-hidden />Approval needed: <code className="font-mono text-[13px]">{approval.tool}</code></p>
      <pre className="mt-2 overflow-x-auto rounded-lg bg-raised p-2 font-mono text-xs">{JSON.stringify(approval.args, null, 2)}</pre>
      {decided ? (
        <p className="mt-2 text-muted">{approval.status === 'denied' ? 'Denied. Nothing was run.' : `Approved. ${approval.result ?? ''}`}</p>
      ) : (
        <div className="mt-2 flex gap-2">
          <button disabled={busy} onClick={() => act(true)} className="rounded-lg bg-accent px-3 py-1.5 font-medium text-accent-ink disabled:opacity-50">Approve and run</button>
          <button disabled={busy} onClick={() => act(false)} className="rounded-lg border border-line px-3 py-1.5 hover:bg-raised disabled:opacity-50">Deny</button>
        </div>
      )}
      {err && <p role="alert" className="mt-2 text-bad">{err}</p>}
    </div>
  )
}
