import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect } from 'react'
import { API_BASE, api, uploadSong, type JobDetail, type UploadOptions } from './client'

const FINAL = new Set(['done', 'failed', 'cancelled'])

/** Finished, and for a cancelled job, the worker has stopped its running stage too. */
function isFinal(job: Pick<JobDetail, 'status' | 'stages'>) {
  return FINAL.has(job.status) && !job.stages.some((s) => s.status === 'running')
}

export function useJobs() {
  return useQuery({
    queryKey: ['jobs'],
    queryFn: async () => (await api.GET('/jobs')).data ?? [],
  })
}

export function useJob(jobId: string | null) {
  return useQuery({
    queryKey: ['job', jobId],
    enabled: !!jobId,
    queryFn: async () => {
      const { data, error } = await api.GET('/jobs/{job_id}', { params: { path: { job_id: jobId! } } })
      if (error) throw new Error('Job not found')
      return data
    },
  })
}

/** Streams live job state over Server-Sent Events into the query cache until the job finishes. */
export function useJobEvents(jobId: string | null, job: JobDetail | undefined) {
  const qc = useQueryClient()
  const final = job ? isFinal(job) : false
  useEffect(() => {
    if (!jobId || final) return
    const es = new EventSource(`${API_BASE}/jobs/${jobId}/events`)
    es.onmessage = (e) => {
      const job = JSON.parse(e.data) as JobDetail
      qc.setQueryData(['job', jobId], job)
      if (isFinal(job)) {
        es.close() // otherwise EventSource reconnects when the server ends the stream
        qc.invalidateQueries({ queryKey: ['jobs'] })
      }
    }
    es.addEventListener('deleted', () => es.close())
    return () => es.close()
  }, [jobId, final, qc])
}

export function useUpload() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ file, opts }: { file: File; opts: UploadOptions }) => uploadSong(file, opts),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['jobs'] }),
  })
}

export function useDeleteJob() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (jobId: string) => {
      await api.DELETE('/jobs/{job_id}', { params: { path: { job_id: jobId } } })
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ['jobs'] }),
  })
}

/** Cancel a queued/running job, or resume a cancelled/failed one from where it stopped. */
export function useJobAction(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (action: 'cancel' | 'resume') => {
      const path = action === 'cancel' ? '/jobs/{job_id}/cancel' : '/jobs/{job_id}/resume'
      const { error } = await api.POST(path, { params: { path: { job_id: jobId } } })
      if (error) throw new Error(typeof error.detail === 'string' ? error.detail : `Could not ${action}`)
    },
    onSettled: () => {
      qc.invalidateQueries({ queryKey: ['job', jobId] })
      qc.invalidateQueries({ queryKey: ['jobs'] })
    },
  })
}
