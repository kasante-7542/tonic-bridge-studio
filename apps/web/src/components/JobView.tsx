import { artifactUrl, type Artifact, type StageRun } from '../api/client'
import { useDeleteJob, useJob, useJobAction, useJobEvents } from '../api/hooks'
import { useState } from 'react'
import { Mixer } from '../mixer/Mixer'
import { mixerTracks } from '../mixer/tracks'

const PART_ORDER = ['lead', 'soprano', 'alto', 'tenor', 'bass', 'baritone', 'unassigned', 'backing', 'vocals', 'instrumental', 'mix']

const STAGE_STYLE: Record<string, string> = {
  queued: 'border-stone-700 text-stone-500',
  running: 'border-gold text-gold',
  done: 'border-emerald-600 text-emerald-400',
  failed: 'border-red-600 text-red-400',
  cancelled: 'border-stone-600 text-stone-400',
}

function StageRow({ stage }: { stage: StageRun }) {
  return (
    <li className={`rounded-lg border px-3 py-2 ${STAGE_STYLE[stage.status]}`}>
      <div className="flex items-center justify-between text-sm font-medium">
        <span>{stage.label}</span>
        <span className="text-xs uppercase tracking-wide">{stage.status}</span>
      </div>
      {stage.message && <p className="mt-1 text-xs text-stone-400">{stage.message}</p>}
    </li>
  )
}

function Downloads({ artifacts }: { artifacts: Artifact[] }) {
  return (
    <ul className="flex flex-wrap gap-2">
      {artifacts.map((a) => (
        <li key={a.id}>
          <a
            href={artifactUrl(a.id)}
            download
            className="inline-flex items-center gap-1.5 rounded-lg bg-stone-900 px-3 py-1.5 text-sm capitalize hover:bg-stone-800"
            title={String(a.provenance?.model ?? a.provenance?.engine ?? '')}
          >
            {a.role}
            {Boolean(a.provenance?.placeholder) && <span className="text-xs normal-case text-amber-400">placeholder</span>}
          </a>
        </li>
      ))}
    </ul>
  )
}

export function JobView({ jobId, onDeleted }: { jobId: string; onDeleted: () => void }) {
  const { data: job, error } = useJob(jobId)
  useJobEvents(jobId, job)
  const del = useDeleteJob()
  const action = useJobAction(jobId)
  // Tracks loaded into the mixer. Stems become playable as each stage finishes; new ones are added
  // when the user asks, so a stage finishing never interrupts playback.
  const [pinned, setPinned] = useState<string | null>(null)

  if (error) return <p className="text-red-400">{error.message}</p>
  if (!job) return <p className="text-stone-500">Loading…</p>

  const playable = mixerTracks(job.artifacts)
  const playableKey = playable.map((a) => a.id).join(',')
  const shownKey = pinned ?? playableKey
  const shown = job.artifacts.filter((a) => shownKey.split(',').includes(a.id))
  const newTracks = playable.filter((a) => !shownKey.split(',').includes(a.id))
  if (pinned === null && playableKey) setPinned(playableKey)

  const audio = job.artifacts
    .filter((a) => a.kind === 'audio')
    .sort((a, b) => PART_ORDER.indexOf(a.role) - PART_ORDER.indexOf(b.role))

  return (
    <div className="space-y-6">
      <header className="flex items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold">{job.filename}</h2>
          <p className="text-sm text-stone-400">
            {job.options?.arrangement === 'choir' ? 'Full choir (SATB)' : 'Lead + backing vocals'} · {job.status} · {Math.round(job.progress * 100)}%
          </p>
          {job.error && <p role="alert" className="mt-1 text-sm text-red-400">{job.error}</p>}
        </div>
        <div className="flex shrink-0 gap-2">
          {(job.status === 'queued' || job.status === 'running') && (
            <button
              onClick={() => action.mutate('cancel')}
              disabled={action.isPending}
              className="rounded-lg border border-stone-700 px-3 py-1.5 text-sm text-stone-300 hover:border-gold hover:text-gold disabled:opacity-50"
            >
              Cancel
            </button>
          )}
          {(job.status === 'cancelled' || job.status === 'failed') && (
            <button
              onClick={() => action.mutate('resume')}
              disabled={action.isPending}
              title="Continues from the last finished stage and chunk"
              className="rounded-lg bg-gold px-3 py-1.5 text-sm font-medium text-stone-950 hover:brightness-110 disabled:opacity-50"
            >
              Resume
            </button>
          )}
          <button
            onClick={() => del.mutate(jobId, { onSuccess: onDeleted })}
            className="rounded-lg border border-stone-700 px-3 py-1.5 text-sm text-stone-300 hover:border-red-500 hover:text-red-400"
          >
            Delete song & outputs
          </button>
        </div>
      </header>
      {action.error && <p role="alert" className="text-sm text-red-400">{action.error.message}</p>}

      <div className="h-1.5 overflow-hidden rounded bg-stone-800">
        <div className="h-full bg-gold transition-all" style={{ width: `${job.progress * 100}%` }} />
      </div>

      <ol className="grid gap-2 sm:auto-cols-fr sm:grid-flow-col">
        {job.stages.map((s) => <StageRow key={s.name} stage={s} />)}
      </ol>

      {newTracks.length > 0 && (
        <button
          onClick={() => setPinned(playableKey)}
          className="rounded-lg border border-gold px-3 py-1.5 text-sm text-gold hover:bg-gold/10"
        >
          New tracks ready ({newTracks.map((a) => a.role).join(', ')}) — add to mixer
        </button>
      )}
      {shown.length > 0 && (
        <>
          {job.status !== 'done' && (
            <p className="text-sm text-stone-400">You can listen to the finished stems while the rest is processed.</p>
          )}
          <Mixer jobId={job.id} artifacts={shown} />
        </>
      )}

      {audio.length > 0 && (
        <section>
          <h3 className="mb-2 text-sm font-semibold uppercase tracking-wide text-gold">Download stems & parts</h3>
          <Downloads artifacts={audio} />
        </section>
      )}
    </div>
  )
}
