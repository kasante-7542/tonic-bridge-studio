import { useState } from 'react'
import { JobList } from './components/JobList'
import { JobView } from './components/JobView'
import { UploadPanel } from './components/UploadPanel'

export default function App() {
  const [selected, setSelected] = useState<string | null>(null)

  return (
    <div className="mx-auto flex min-h-full max-w-6xl flex-col gap-6 p-6">
      <header>
        <h1 className="text-2xl font-bold">
          TonicBridge <span className="text-gold">BGV Studio</span>
        </h1>
        <p className="text-sm text-stone-400">
          Separate a recording into instrumental and vocals, then listen to each harmony part.
        </p>
      </header>
      <div className="grid flex-1 gap-6 md:grid-cols-[260px_1fr]">
        <aside className="space-y-4">
          <UploadPanel onUploaded={setSelected} />
          <h2 className="text-xs font-semibold uppercase tracking-wide text-stone-500">Songs</h2>
          <JobList selected={selected} onSelect={setSelected} />
        </aside>
        <main className="min-w-0">
          {selected ? (
            <JobView key={selected} jobId={selected} onDeleted={() => setSelected(null)} />
          ) : (
            <p className="text-stone-500">Upload a song or pick one from the list.</p>
          )}
        </main>
      </div>
    </div>
  )
}
