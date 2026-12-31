import type { Job } from '../api/client'
import { useJobs } from '../api/hooks'

const DOT: Record<string, string> = {
  queued: 'bg-stone-500', running: 'bg-gold animate-pulse', done: 'bg-emerald-500', failed: 'bg-red-500', cancelled: 'bg-stone-600',
}

export function JobList({ selected, onSelect }: { selected: string | null; onSelect: (id: string) => void }) {
  const { data: jobs = [], isLoading } = useJobs()
  if (isLoading) return <p className="text-sm text-stone-500">Loading…</p>
  if (!jobs.length) return <p className="text-sm text-stone-500">No songs yet.</p>
  return (
    <ul className="space-y-1">
      {jobs.map((job: Job) => (
        <li key={job.id}>
          <button
            onClick={() => onSelect(job.id)}
            className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm
              ${selected === job.id ? 'bg-stone-800' : 'hover:bg-stone-900'}`}
          >
            <span className={`h-2 w-2 shrink-0 rounded-full ${DOT[job.status] ?? 'bg-stone-500'}`} />
            <span className="truncate">{job.filename}</span>
          </button>
        </li>
      ))}
    </ul>
  )
}
