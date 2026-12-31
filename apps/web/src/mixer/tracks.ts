import type { Artifact } from '../api/client'

/** Tracks shown in the mixer, in this order. Other stems stay downloadable. */
const MIXER_ROLES = ['instrumental', 'vocals', 'lead', 'backing', 'soprano', 'alto', 'tenor', 'bass', 'baritone', 'unassigned']

/** Replace each parent stem with its split so the same voices don't play twice. */
export function mixerTracks(artifacts: Artifact[]): Artifact[] {
  const usable = artifacts.filter((a) => a.kind === 'audio' && MIXER_ROLES.includes(a.role) && !a.provenance?.placeholder)
  const split = usable.some((a) => a.role === 'lead')
  const hasParts = usable.some((a) => a.stage === 'harmonies' && a.role !== 'unassigned')
  return usable
    .filter((a) => {
      if (a.role === 'vocals') return !split && !hasParts
      if (a.role === 'backing') return !hasParts
      if (a.role === 'unassigned') return hasParts
      return true
    })
    .sort((a, b) => MIXER_ROLES.indexOf(a.role) - MIXER_ROLES.indexOf(b.role))
}
