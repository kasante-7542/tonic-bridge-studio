import createClient from 'openapi-fetch'
import type { components, paths } from './schema'

export const API_BASE = '/api'
export const api = createClient<paths>({ baseUrl: API_BASE })

export type Job = components['schemas']['JobOut']
export type JobDetail = components['schemas']['JobDetail']
export type Artifact = components['schemas']['ArtifactOut']
export type StageRun = components['schemas']['StageRunOut']
export type ModelEntry = components['schemas']['ModelEntryOut']

export const artifactUrl = (id: string) => `${API_BASE}/artifacts/${id}/file`
/** Compressed copy for in-browser playback, and the waveform overview (see API /preview, /peaks). */
export const artifactPreviewUrl = (id: string) => `${API_BASE}/artifacts/${id}/preview`
export const artifactPeaksUrl = (id: string) => `${API_BASE}/artifacts/${id}/peaks`

/** Multipart upload; openapi-fetch handles JSON, so the file goes through FormData directly. */
export interface UploadOptions {
  consentTraining: boolean
  arrangement: 'choir' | 'backing'
  quality: 'fast' | 'best'
  /** Process only part of the song (seconds). */
  preview?: { start: number; length: number }
}

export async function uploadSong(file: File, opts: UploadOptions): Promise<Job> {
  const form = new FormData()
  form.append('file', file)
  form.append('consent_training', String(opts.consentTraining))
  form.append('arrangement', opts.arrangement)
  form.append('quality', opts.quality)
  if (opts.preview) {
    form.append('preview_start', String(opts.preview.start))
    form.append('preview_length', String(opts.preview.length))
  }
  const res = await fetch(`${API_BASE}/jobs`, { method: 'POST', body: form })
  if (!res.ok) {
    const detail = await res.json().catch(() => null)
    throw new Error(detail?.detail ?? `Upload failed (${res.status})`)
  }
  return res.json()
}
