import { create } from 'zustand'

/**
 * Multitrack mixer on the Web Audio API.
 *
 * Every track is a decoded AudioBuffer. On play, one AudioBufferSourceNode per track is started at the
 * same AudioContext time, so parts stay sample-accurately aligned — separate <audio> elements drift.
 *
 * Long songs: tracks are fetched as compressed AAC previews (~10x smaller than the WAVs) with precomputed
 * waveform peaks, so waveforms appear at once and nothing scans millions of samples on the main thread.
 */

export interface Track {
  id: string // artifact id
  role: string
  buffer: AudioBuffer | null // null while still downloading / decoding
  peaks: Float32Array // max |amplitude| per bucket, for the waveform
  gain: number // 0..1.5
  muted: boolean
  solo: boolean
}

export interface MixerItem {
  id: string
  role: string
  url: string // audio to play (compressed preview)
  peaksUrl?: string // {duration, peaks[]} JSON
}

interface Loop {
  start: number
  end: number
}

interface MixerState {
  jobId: string | null
  tracks: Track[]
  loading: boolean
  loaded: number // tracks whose audio is decoded
  error: string | null
  playing: boolean
  duration: number
  loop: Loop | null
  load: (jobId: string, items: MixerItem[]) => Promise<void>
  play: () => void
  pause: () => void
  seek: (t: number) => void
  position: () => number
  setGain: (id: string, gain: number) => void
  toggleMute: (id: string) => void
  toggleSolo: (id: string) => void
  setLoop: (loop: Loop | null) => void
  reset: () => void
}

const PEAK_BUCKETS = 2000
let loadedKey = ''

let ctx: AudioContext | null = null
let master: GainNode | null = null
const gains = new Map<string, GainNode>()
let sources: AudioBufferSourceNode[] = []
let startedAt = 0 // ctx time at which offset 0 of the current play() would have been
let pausedAt = 0 // song position while paused
let loadToken = 0

function audio() {
  if (!ctx) {
    try {
      // 44.1 kHz like the stems: no resampling on decode, ~9% less memory than 48 kHz. Larger buffers
      // ("playback") use less CPU and avoid glitches while the page is busy.
      ctx = new AudioContext({ sampleRate: 44100, latencyHint: 'playback' })
    } catch {
      ctx = new AudioContext()
    }
    master = ctx.createGain()
    master.connect(ctx.destination)
  }
  return { ctx, master: master! }
}

function computePeaks(buffer: AudioBuffer): Float32Array {
  const peaks = new Float32Array(PEAK_BUCKETS)
  const size = Math.max(1, Math.floor(buffer.length / PEAK_BUCKETS))
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const data = buffer.getChannelData(c)
    for (let b = 0; b < PEAK_BUCKETS; b++) {
      let max = 0
      const end = Math.min(data.length, (b + 1) * size)
      for (let i = b * size; i < end; i++) {
        const v = Math.abs(data[i])
        if (v > max) max = v
      }
      if (max > peaks[b]) peaks[b] = max
    }
  }
  return peaks
}

function effectiveGain(t: Track, anySolo: boolean) {
  if (t.muted || (anySolo && !t.solo)) return 0
  return t.gain
}

function applyGains(tracks: Track[]) {
  if (!ctx) return
  const anySolo = tracks.some((t) => t.solo)
  for (const t of tracks) {
    gains.get(t.id)?.gain.setTargetAtTime(effectiveGain(t, anySolo), ctx.currentTime, 0.015)
  }
}

function stopSources() {
  for (const s of sources) {
    s.onended = null
    try {
      s.stop()
    } catch {
      /* already stopped */
    }
    s.disconnect()
  }
  sources = []
}

export const useMixer = create<MixerState>((set, get) => ({
  jobId: null,
  tracks: [],
  loading: false,
  loaded: 0,
  error: null,
  playing: false,
  duration: 0,
  loop: null,

  async load(jobId, items) {
    const key = `${jobId}:${items.map((i) => i.id).join(',')}`
    if (key === loadedKey) return
    get().reset()
    loadedKey = key
    const token = ++loadToken
    const { ctx, master } = audio()
    const stale = () => token !== loadToken // a newer load started meanwhile
    const update = (id: string, patch: Partial<Track>) =>
      set({ tracks: get().tracks.map((t) => (t.id === id ? { ...t, ...patch } : t)) })

    // 1. Waveforms first: a few KB each, so the rows appear at once.
    const overviews = await Promise.all(
      items.map(async (item) => {
        if (!item.peaksUrl) return null
        try {
          const res = await fetch(item.peaksUrl)
          return res.ok ? ((await res.json()) as { duration: number; peaks: number[] }) : null
        } catch {
          return null
        }
      }),
    )
    if (stale()) return
    const tracks: Track[] = items.map((item, i) => ({
      id: item.id,
      role: item.role,
      buffer: null,
      peaks: new Float32Array(overviews[i]?.peaks ?? []),
      gain: 1,
      muted: false,
      solo: false,
    }))
    for (const t of tracks) {
      const g = ctx.createGain()
      g.connect(master)
      gains.set(t.id, g)
    }
    applyGains(tracks)
    set({ jobId, tracks, loading: true, loaded: 0, error: null,
          duration: Math.max(0, ...overviews.map((o) => o?.duration ?? 0)) })

    // 2. Audio, all tracks in parallel; each row becomes playable as soon as it is decoded.
    try {
      await Promise.all(
        items.map(async (item) => {
          const res = await fetch(item.url)
          if (!res.ok) throw new Error(`Could not load ${item.role} (${res.status})`)
          const buffer = await ctx.decodeAudioData(await res.arrayBuffer())
          if (stale()) return
          const peaks = get().tracks.find((t) => t.id === item.id)?.peaks
          update(item.id, { buffer, ...(peaks?.length ? {} : { peaks: computePeaks(buffer) }) })
          set({ loaded: get().loaded + 1, duration: Math.max(get().duration, buffer.duration) })
        }),
      )
      if (!stale()) set({ loading: false })
    } catch (e) {
      if (!stale()) set({ loading: false, error: (e as Error).message })
    }
  },

  play() {
    const { tracks, playing, duration, loop } = get()
    if (playing || !tracks.length || tracks.some((t) => !t.buffer)) return
    const { ctx } = audio()
    void ctx.resume()
    let offset = pausedAt >= duration ? 0 : pausedAt
    if (loop && (offset < loop.start || offset >= loop.end)) offset = loop.start
    const when = ctx.currentTime + 0.05
    sources = tracks.map((t) => {
      const src = ctx.createBufferSource()
      src.buffer = t.buffer!
      if (loop) {
        src.loop = true
        src.loopStart = loop.start
        src.loopEnd = loop.end
      }
      src.connect(gains.get(t.id)!)
      src.start(when, offset)
      return src
    })
    // When the longest source finishes (no loop), return to a stopped state.
    const lengths = tracks.map((t) => t.buffer!.duration)
    const longest = sources[lengths.indexOf(Math.max(...lengths))]
    if (longest && !loop) {
      longest.onended = () => {
        stopSources()
        pausedAt = 0
        set({ playing: false })
      }
    }
    startedAt = when - offset
    set({ playing: true })
  },

  pause() {
    if (!get().playing) return
    pausedAt = get().position()
    stopSources()
    set({ playing: false })
  },

  seek(t) {
    const { duration, playing } = get()
    const clamped = Math.min(Math.max(0, t), duration)
    if (playing) {
      stopSources()
      set({ playing: false })
      pausedAt = clamped
      get().play()
    } else {
      pausedAt = clamped
      set({}) // notify subscribers so the playhead redraws
    }
  },

  position() {
    const { playing, loop, duration } = get()
    if (!playing || !ctx) return pausedAt
    let t = ctx.currentTime - startedAt
    if (loop && t >= loop.end) {
      const len = loop.end - loop.start
      t = loop.start + ((t - loop.start) % len)
    }
    return Math.min(Math.max(0, t), duration)
  },

  setGain(id, gain) {
    const tracks = get().tracks.map((t) => (t.id === id ? { ...t, gain } : t))
    applyGains(tracks)
    set({ tracks })
  },

  toggleMute(id) {
    const tracks = get().tracks.map((t) => (t.id === id ? { ...t, muted: !t.muted } : t))
    applyGains(tracks)
    set({ tracks })
  },

  toggleSolo(id) {
    const tracks = get().tracks.map((t) => (t.id === id ? { ...t, solo: !t.solo } : t))
    applyGains(tracks)
    set({ tracks })
  },

  setLoop(loop) {
    const wasPlaying = get().playing
    const pos = get().position()
    if (wasPlaying) get().pause()
    pausedAt = pos
    set({ loop: loop && loop.end - loop.start > 0.1 ? loop : null })
    if (wasPlaying) get().play()
  },

  reset() {
    loadToken++
    stopSources()
    for (const g of gains.values()) g.disconnect()
    gains.clear()
    pausedAt = 0
    loadedKey = ''
    set({ jobId: null, tracks: [], playing: false, duration: 0, loop: null, error: null, loading: false, loaded: 0 })
  },
}))
