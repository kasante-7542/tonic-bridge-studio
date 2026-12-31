import { memo, useEffect, useRef, useState } from 'react'
import { artifactPeaksUrl, artifactPreviewUrl, type Artifact } from '../api/client'
import { useMixer, type Track } from './store'
import { mixerTracks } from './tracks'

const ROLE_COLOR: Record<string, string> = {
  instrumental: '#78716c',
  lead: '#e0b44c',
  backing: '#a78bfa',
  soprano: '#f472b6',
  alto: '#fb923c',
  tenor: '#38bdf8',
  bass: '#34d399',
  baritone: '#34d399',
  unassigned: '#a8a29e',
  vocals: '#fbbf24',
}

const fmt = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`

/**
 * Moves the playhead without re-rendering React: one requestAnimationFrame loop while playing (and one
 * update on any other change, e.g. a seek) sets a CSS clip and position on each waveform, and the clock
 * text. The waveforms themselves are drawn once.
 */
function usePlayheadLoop(root: React.RefObject<HTMLElement | null>, clock: React.RefObject<HTMLElement | null>) {
  useEffect(() => {
    let raf = 0
    let lastClock = ''
    const paint = () => {
      const { position, duration } = useMixer.getState()
      const pos = position()
      const pct = duration ? Math.min(100, (pos / duration) * 100) : 0
      root.current?.querySelectorAll<HTMLElement>('[data-played]').forEach((el) => {
        el.style.clipPath = `inset(0 ${100 - pct}% 0 0)`
      })
      root.current?.querySelectorAll<HTMLElement>('[data-playhead]').forEach((el) => {
        el.style.left = `${pct}%`
      })
      const text = `${fmt(pos)} / ${fmt(duration)}`
      if (clock.current && text !== lastClock) clock.current.textContent = lastClock = text
    }
    const loop = () => {
      paint()
      raf = requestAnimationFrame(loop)
    }
    const sync = () => {
      cancelAnimationFrame(raf)
      if (useMixer.getState().playing) raf = requestAnimationFrame(loop)
      else paint()
    }
    sync()
    const unsubscribe = useMixer.subscribe(sync)
    return () => {
      unsubscribe()
      cancelAnimationFrame(raf)
    }
  }, [root, clock])
}

/** Draws peaks into a canvas sized to its element; redraws only when the peaks, colour, loop or width change. */
function PeaksCanvas({ peaks, color, loop, duration, className }: {
  peaks: Float32Array
  color: string
  loop: { start: number; end: number } | null
  duration: number
  className?: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [width, setWidth] = useState(0)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const ro = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)))
    ro.observe(canvas)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    const canvas = ref.current
    if (!canvas || !width) return
    const dpr = window.devicePixelRatio || 1
    const h = canvas.clientHeight
    canvas.width = width * dpr
    canvas.height = h * dpr
    const g = canvas.getContext('2d')!
    g.scale(dpr, dpr)
    g.clearRect(0, 0, width, h)
    if (loop && duration) {
      g.fillStyle = 'rgba(224,180,76,0.12)'
      g.fillRect((loop.start / duration) * width, 0, ((loop.end - loop.start) / duration) * width, h)
    }
    const n = peaks.length
    if (!n) return
    let max = 0.05
    for (let i = 0; i < n; i++) if (peaks[i] > max) max = peaks[i]
    // one path for all bars: a single fill call instead of one per pixel
    g.fillStyle = color
    g.beginPath()
    for (let x = 0; x < width; x++) {
      const from = Math.floor((x / width) * n)
      const to = Math.max(from + 1, Math.floor(((x + 1) / width) * n))
      let p = 0
      for (let i = from; i < to && i < n; i++) if (peaks[i] > p) p = peaks[i]
      const bar = Math.max(1, (p / max) * (h - 4))
      g.rect(x, (h - bar) / 2, 1, bar)
    }
    g.fill()
  }, [peaks, color, loop, duration, width])

  return <canvas ref={ref} className={className} />
}

function Waveform({ track, duration }: { track: Track; duration: number }) {
  const seek = useMixer((s) => s.seek)
  const loop = useMixer((s) => s.loop)
  const anySolo = useMixer((s) => s.tracks.some((t) => t.solo))
  const silent = track.muted || (anySolo && !track.solo)
  const color = ROLE_COLOR[track.role] ?? '#a8a29e'

  return (
    <div
      className={`relative h-14 w-full cursor-pointer overflow-hidden rounded bg-stone-900 ${silent ? 'opacity-40' : ''}`}
      role="slider"
      aria-label={`${track.role} waveform, click to seek`}
      aria-valuemin={0}
      aria-valuemax={Math.round(duration)}
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        seek(((e.clientX - r.left) / r.width) * duration)
      }}
    >
      <PeaksCanvas peaks={track.peaks} color={`${color}66`} loop={loop} duration={duration} className="absolute inset-0 h-full w-full" />
      <div data-played className="absolute inset-0" style={{ clipPath: 'inset(0 100% 0 0)' }}>
        <PeaksCanvas peaks={track.peaks} color={color} loop={null} duration={duration} className="h-full w-full" />
      </div>
      <div data-playhead className="absolute inset-y-0 w-px bg-stone-50" style={{ left: 0 }} />
      {!track.buffer && (
        <span className="absolute right-2 top-1 text-[10px] uppercase tracking-wide text-stone-400">loading…</span>
      )}
    </div>
  )
}

const TrackRow = memo(function TrackRow({ track, duration }: { track: Track; duration: number }) {
  const { toggleMute, toggleSolo, setGain } = useMixer.getState()
  return (
    <div className="grid grid-cols-[110px_1fr] items-center gap-3">
      <div className="space-y-1">
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full" style={{ background: ROLE_COLOR[track.role] }} />
          <span className="text-sm font-medium capitalize">{track.role}</span>
        </div>
        <div className="flex gap-1">
          <button
            onClick={() => toggleSolo(track.id)}
            aria-pressed={track.solo}
            className={`rounded px-2 py-0.5 text-xs font-semibold ${track.solo ? 'bg-gold text-stone-950' : 'bg-stone-800 text-stone-300'}`}
          >
            S
          </button>
          <button
            onClick={() => toggleMute(track.id)}
            aria-pressed={track.muted}
            className={`rounded px-2 py-0.5 text-xs font-semibold ${track.muted ? 'bg-red-500 text-stone-950' : 'bg-stone-800 text-stone-300'}`}
          >
            M
          </button>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.01}
            value={track.gain}
            onChange={(e) => setGain(track.id, Number(e.target.value))}
            aria-label={`${track.role} volume`}
            className="w-14 accent-[var(--color-gold)]"
          />
        </div>
      </div>
      <Waveform track={track} duration={duration} />
    </div>
  )
})

export function Mixer({ jobId, artifacts }: { jobId: string; artifacts: Artifact[] }) {
  const tracks = useMixer((s) => s.tracks)
  const loading = useMixer((s) => s.loading)
  const loaded = useMixer((s) => s.loaded)
  const error = useMixer((s) => s.error)
  const playing = useMixer((s) => s.playing)
  const duration = useMixer((s) => s.duration)
  const loop = useMixer((s) => s.loop)
  const { load, play, pause, seek, setLoop, reset, position } = useMixer.getState()
  const [loopA, setLoopA] = useState<number | null>(null)
  const root = useRef<HTMLElement>(null)
  const clock = useRef<HTMLSpanElement>(null)
  usePlayheadLoop(root, clock)

  const items = mixerTracks(artifacts)
  const key = items.map((i) => i.id).join(',')

  useEffect(() => {
    if (items.length)
      void load(jobId, items.map((a) => ({ id: a.id, role: a.role, url: artifactPreviewUrl(a.id), peaksUrl: artifactPeaksUrl(a.id) })))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, key])
  useEffect(() => () => reset(), [reset])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || (e.target as HTMLElement).tagName === 'INPUT') return
      e.preventDefault()
      if (useMixer.getState().playing) pause()
      else play()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [play, pause])

  if (!items.length) return null
  if (error) return <p role="alert" className="text-sm text-red-400">{error}</p>
  if (tracks.length === 0) return <p className="text-sm text-stone-400">Loading stems into the mixer…</p>
  const ready = !loading && tracks.every((t) => t.buffer)

  return (
    <section ref={root} className="space-y-3 rounded-xl border border-stone-800 p-4">
      <div className="flex flex-wrap items-center gap-3">
        <button
          onClick={playing ? pause : play}
          disabled={!ready}
          className="w-20 rounded-lg bg-gold px-4 py-1.5 text-sm font-semibold text-stone-950 disabled:opacity-50"
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? 'Pause' : 'Play'}
        </button>
        <button onClick={() => seek(loop?.start ?? 0)} className="rounded-lg bg-stone-800 px-3 py-1.5 text-sm">
          ⏮
        </button>
        <span ref={clock} className="font-mono text-sm tabular-nums text-stone-300">
          0:00 / {fmt(duration)}
        </span>
        {!ready && (
          <span className="text-xs text-stone-400">
            Loading audio {loaded}/{tracks.length}…
          </span>
        )}
        <div className="ml-auto flex items-center gap-1 text-sm">
          {loop ? (
            <>
              <span className="text-gold">
                Loop {fmt(loop.start)}–{fmt(loop.end)}
              </span>
              <button onClick={() => setLoop(null)} className="rounded-lg bg-stone-800 px-3 py-1.5">
                Clear
              </button>
            </>
          ) : loopA === null ? (
            <button onClick={() => setLoopA(position())} className="rounded-lg bg-stone-800 px-3 py-1.5">
              Loop: set A
            </button>
          ) : (
            <button
              onClick={() => {
                const pos = position()
                setLoop({ start: Math.min(loopA, pos), end: Math.max(loopA, pos) })
                setLoopA(null)
              }}
              className="rounded-lg bg-gold/20 px-3 py-1.5 text-gold"
            >
              A = {fmt(loopA)} · set B
            </button>
          )}
        </div>
      </div>
      <div className="space-y-2">
        {tracks.map((t) => (
          <TrackRow key={t.id} track={t} duration={duration} />
        ))}
      </div>
      <p className="text-xs text-stone-500">Space to play/pause · click a waveform to jump · S = solo, M = mute</p>
    </section>
  )
}
