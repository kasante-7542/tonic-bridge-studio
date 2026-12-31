import { useState } from 'react'
import { useDropzone } from 'react-dropzone'
import type { UploadOptions } from '../api/client'
import { useUpload } from '../api/hooks'

const ACCEPT = { 'audio/*': ['.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg'] }

/** "1:30" or "90" -> 90 seconds; NaN if unreadable. */
function parseTime(text: string): number {
  const parts = text.trim().split(':').map(Number)
  if (parts.some((n) => Number.isNaN(n) || n < 0)) return NaN
  return parts.reduce((acc, n) => acc * 60 + n, 0)
}

export function UploadPanel({ onUploaded }: { onUploaded: (jobId: string) => void }) {
  const [consent, setConsent] = useState(false)
  const [arrangement, setArrangement] = useState<UploadOptions['arrangement']>('choir')
  const [quality, setQuality] = useState<UploadOptions['quality']>('fast')
  const [preview, setPreview] = useState(false)
  const [start, setStart] = useState('1:00')
  const [length, setLength] = useState(60)
  const startS = parseTime(start)
  const previewError = preview && Number.isNaN(startS) ? 'Start must look like 1:30' : null
  const upload = useUpload()
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: ACCEPT,
    multiple: false,
    disabled: upload.isPending || !!previewError,
    onDropAccepted: ([file]) =>
      upload.mutate(
        {
          file,
          opts: {
            consentTraining: consent,
            arrangement,
            quality: arrangement === 'backing' ? quality : 'fast',
            preview: preview ? { start: startS, length } : undefined,
          },
        },
        { onSuccess: (job) => onUploaded(job.id) },
      ),
  })

  return (
    <section className="space-y-3">
      <fieldset className="space-y-1 text-sm" disabled={upload.isPending}>
        <legend className="mb-1 font-medium">Which voices should we split?</legend>
        {(['choir', 'backing'] as const).map((mode) => (
          <label key={mode} className="flex cursor-pointer items-center gap-2">
            <input type="radio" name="arrangement" checked={arrangement === mode} onChange={() => setArrangement(mode)} />
            {mode === 'choir' ? 'Full choir (SATB)' : 'Lead + backing vocals'}
          </label>
        ))}
        <p className="text-xs text-stone-400">{arrangement === 'choir'
          ? 'Find soprano, alto, tenor and bass in the full vocal track. Only detected parts are returned.'
          : 'Keep the lead separate and find harmony parts in the backing vocals.'}</p>
      </fieldset>
      <div
        {...getRootProps()}
        className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition
          ${isDragActive ? 'border-gold bg-gold/10' : 'border-stone-700 hover:border-stone-500'}`}
      >
        <input {...getInputProps()} aria-label="Upload a song" />
        <p className="text-lg font-medium">{upload.isPending ? 'Uploading…' : 'Drop a song here'}</p>
        <p className="mt-1 text-sm text-stone-400">or click to choose · WAV, MP3, FLAC, M4A</p>
      </div>

      <fieldset className="space-y-2 text-sm text-stone-300">
        <legend className="sr-only">Processing options</legend>
        {arrangement === 'backing' && <div className="flex flex-wrap items-center gap-2">
          <span className="text-stone-400">Quality</span>
          {(['fast', 'best'] as const).map((q) => (
            <label
              key={q}
              className={`cursor-pointer rounded-lg border px-3 py-1 ${quality === q ? 'border-gold text-gold' : 'border-stone-700 text-stone-400'}`}
            >
              <input type="radio" name="quality" className="sr-only" checked={quality === q} onChange={() => setQuality(q)} />
              {q === 'fast' ? 'Fast' : 'Best (about 2× slower)'}
            </label>
          ))}
        </div>}
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={preview} onChange={(e) => setPreview(e.target.checked)} />
          Preview only part of the song — a 60 s preview takes a few minutes
        </label>
        {preview && (
          <div className="flex flex-wrap items-center gap-2 pl-6">
            <span className="text-stone-400">from</span>
            <input
              value={start}
              onChange={(e) => setStart(e.target.value)}
              aria-label="Preview start (m:ss)"
              className="w-20 rounded border border-stone-700 bg-stone-900 px-2 py-1"
            />
            <span className="text-stone-400">for</span>
            <select
              value={length}
              onChange={(e) => setLength(Number(e.target.value))}
              aria-label="Preview length"
              className="rounded border border-stone-700 bg-stone-900 px-2 py-1"
            >
              {[30, 60, 120, 300].map((s) => <option key={s} value={s}>{s < 120 ? `${s} s` : `${s / 60} min`}</option>)}
            </select>
            {previewError && <span className="text-red-400">{previewError}</span>}
          </div>
        )}
        <label className="flex items-center gap-2 text-stone-400">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          Allow TonicBridge to use this recording to improve its models (off by default)
        </label>
      </fieldset>
      {upload.error && <p role="alert" className="text-sm text-red-400">{upload.error.message}</p>}
    </section>
  )
}
