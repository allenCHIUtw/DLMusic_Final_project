import type { BeatChord, ChordAnalysis, ChordQuality, KeyEstimate, Midi } from './types';

const NO_ROOT = 12;
const N_STATES = 25; // 0..11: maj, 12..23: min, 24: N
export const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];

const LETTER_TO_PC: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

// Krumhansl-Schmuckler key profiles (major / minor)
const KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

// Diatonic triad sets relative to tonic
const MAJOR_DIATONIC_MAJ = new Set([0, 5, 7]);
const MAJOR_DIATONIC_MIN = new Set([2, 4, 9]);
const MINOR_DIATONIC_MIN = new Set([0, 5, 7]);
const MINOR_DIATONIC_MAJ = new Set([3, 7, 8, 10]);

export function formatChordLabel(root: number, quality: ChordQuality): string {
  if (quality === 0 || root === NO_ROOT || root < 0 || root > 11) return 'N';
  return quality === 2 ? `${NOTE_NAMES[root]}m` : NOTE_NAMES[root];
}

/**
 * Parse a user-entered chord label into root + maj/min/N (extensions folded).
 * Returns null if the label cannot be recognized.
 */
export function parseChordLabel(input: string): { root: number; quality: ChordQuality } | null {
  const trimmed = input.trim();
  if (!trimmed || trimmed === '-' || trimmed.toUpperCase() === 'N' || trimmed.toUpperCase() === 'NC' || trimmed.toUpperCase() === 'N.C.') {
    return { root: NO_ROOT, quality: 0 };
  }
  const withoutSlash = trimmed.split('/')[0].trim();
  const match = withoutSlash.match(/^([A-Ga-g])([#b♯♭]*):?(.*)$/);
  if (!match) return null;
  const [, rawLetter, accidentals, rawRest] = match;
  let root = LETTER_TO_PC[rawLetter.toUpperCase()];
  if (root === undefined) return null;
  for (const ch of accidentals) {
    if (ch === '#' || ch === '♯') root = (root + 1) % 12;
    else if (ch === 'b' || ch === '♭') root = (root + 11) % 12;
  }
  const rest = rawRest.trim();
  const isLowercaseRoot = rawLetter === rawLetter.toLowerCase() && rawLetter !== rawLetter.toUpperCase();

  // Check explicit major vs minor markers without case-folding "M" into "m".
  if (rest === '') return { root, quality: isLowercaseRoot ? 2 : 1 };
  if (/^(maj|major|add\d|sus\d?|aug|\+)/i.test(rest) || /^M(\d|$|\+|maj)/.test(rest) || /^[0-9]/.test(rest)) {
    return { root, quality: 1 };
  }
  if (/^(min|minor|dim|\/o|ø)/i.test(rest) || /^m(?!aj)/.test(rest) || /^(-|o)/.test(rest)) {
    return { root, quality: 2 };
  }
  return null;
}

function pearson(a: number[], b: number[]): number {
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < 12; i++) {
    sumA += a[i];
    sumB += b[i];
  }
  const meanA = sumA / 12;
  const meanB = sumB / 12;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < 12; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB);
  return den > 0 ? num / den : -Infinity;
}

function estimateKey(globalPcp: number[]): KeyEstimate {
  const total = globalPcp.reduce((acc, v) => acc + v, 0);
  if (total <= 1e-6) return { tonic: 0, mode: 0 };

  let bestScore = -Infinity;
  let best: KeyEstimate = { tonic: 0, mode: 0 };
  for (let tonic = 0; tonic < 12; tonic++) {
    const rotated = Array.from({ length: 12 }, (_, i) => globalPcp[(i + tonic) % 12]);
    const majScore = pearson(rotated, KS_MAJOR);
    if (majScore > bestScore) {
      bestScore = majScore;
      best = { tonic, mode: 0 };
    }
    const minScore = pearson(rotated, KS_MINOR);
    if (minScore > bestScore) {
      bestScore = minScore;
      best = { tonic, mode: 1 };
    }
  }
  return best;
}

function stateToChord(state: number): { root: number; quality: ChordQuality } {
  if (state === 24) return { root: NO_ROOT, quality: 0 };
  if (state < 12) return { root: state, quality: 1 };
  return { root: state - 12, quality: 2 };
}

function isDiatonic(root: number, quality: 1 | 2, key: KeyEstimate): boolean {
  const degree = (root - key.tonic + 12) % 12;
  if (key.mode === 0) {
    return quality === 1 ? MAJOR_DIATONIC_MAJ.has(degree) : MAJOR_DIATONIC_MIN.has(degree);
  }
  return quality === 1 ? MINOR_DIATONIC_MAJ.has(degree) : MINOR_DIATONIC_MIN.has(degree);
}

/**
 * Per-beat automatic chord & key analysis (major/minor triads + N only).
 * Uses weighted pitch-class profiles + Krumhansl-Schmuckler key estimation
 * + 25-state Viterbi smoothing.
 */
export function analyzeChords(midi: Midi): ChordAnalysis {
  const ppq = midi.ppq;
  const endTick = midi.bars.length ? midi.bars[midi.bars.length - 1].end : midi.maxTick;
  const totalBeats = Math.max(1, Math.round(endTick / ppq));

  const notes = midi.notes.filter(note => note.channel !== 9 && note.end > note.start);
  const pitchedTracks = new Set(notes.map(note => note.track));
  const isSingleTrack = pitchedTracks.size <= 1;

  const trackRoleWeight = new Map<number, { weight: number; isMelody: boolean }>();
  for (const track of pitchedTracks) {
    const role = midi.trackNames?.[track]?.trim().toUpperCase();
    if (role === 'BRIDGE' || role === 'PIANO') {
      trackRoleWeight.set(track, { weight: 1.6, isMelody: false });
    } else if (role === 'MELODY') {
      trackRoleWeight.set(track, { weight: isSingleTrack ? 1.0 : 0.5, isMelody: true });
    } else {
      trackRoleWeight.set(track, { weight: 1.0, isMelody: false });
    }
  }

  const globalPcp = new Array<number>(12).fill(0);
  const beatPcp = Array.from({ length: totalBeats }, () => new Array<number>(12).fill(0));
  const beatBassPitch = new Array<number>(totalBeats).fill(Infinity);
  const beatBassFallback = new Array<number>(totalBeats).fill(Infinity);

  for (const note of notes) {
    const pc = ((note.pitch % 12) + 12) % 12;
    const info = trackRoleWeight.get(note.track) ?? { weight: 1.0, isMelody: false };
    const bassFactor = note.pitch < 60 ? 1.5 : 1.0;
    const noteWeight = info.weight * bassFactor;
    const durBeats = (note.end - note.start) / ppq;
    globalPcp[pc] += durBeats * noteWeight;

    const firstBeat = Math.max(0, Math.floor(note.start / ppq));
    const lastBeat = Math.min(totalBeats - 1, Math.floor((note.end - 1e-6) / ppq));
    const noteStartBeats = note.start / ppq;

    for (let b = firstBeat; b <= lastBeat; b++) {
      const bStart = b * ppq;
      const bEnd = (b + 1) * ppq;
      const overlap = (Math.min(note.end, bEnd) - Math.max(note.start, bStart)) / ppq;
      if (overlap <= 0) continue;

      const deltaStart = noteStartBeats - b;
      const onsetBoost = deltaStart >= -0.05 && deltaStart <= 0.15 ? 1.2 : 1.0;
      beatPcp[b][pc] += overlap * noteWeight * onsetBoost;

      if (note.pitch < beatBassFallback[b]) beatBassFallback[b] = note.pitch;
      if (!info.isMelody && note.pitch < beatBassPitch[b]) beatBassPitch[b] = note.pitch;
    }
  }

  const key = estimateKey(globalPcp);

  // Build emission matrix: emissions[b][state]
  const emissions: number[][] = Array.from({ length: totalBeats }, (_, b) => {
    const pcp = beatPcp[b];
    const total = pcp.reduce((acc, v) => acc + v, 0);
    const row = new Array<number>(N_STATES).fill(-2.0);
    if (total < 1e-4) {
      row[24] = 1.0;
      return row;
    }

    const p = pcp.map(v => v / total);
    const rawBass = isSingleTrack || !Number.isFinite(beatBassPitch[b])
      ? beatBassFallback[b]
      : beatBassPitch[b];
    const bassPc = Number.isFinite(rawBass) ? ((rawBass % 12) + 12) % 12 : -1;

    for (let state = 0; state < 24; state++) {
      const root = state < 12 ? state : state - 12;
      const quality: 1 | 2 = state < 12 ? 1 : 2;
      const third = (root + (quality === 1 ? 4 : 3)) % 12;
      const fifth = (root + 7) % 12;

      const inChord = 1.0 * p[root] + 0.85 * p[third] + 0.90 * p[fifth];
      const outChord = 1.0 - (p[root] + p[third] + p[fifth]);
      const bassBonus = bassPc === root ? 0.24 : (bassPc === third || bassPc === fifth ? 0.06 : 0.0);
      const diatonicBonus = isDiatonic(root, quality, key) ? 0.08 : 0.0;
      row[state] = inChord - 0.35 * outChord + bassBonus + diatonicBonus;
    }
    row[24] = -0.6;
    return row;
  });

  // 25-state Viterbi decoding with beat-position self-transition bonuses
  const dp: number[][] = Array.from({ length: totalBeats }, () => new Array<number>(N_STATES).fill(-Infinity));
  const back: number[][] = Array.from({ length: totalBeats }, () => new Array<number>(N_STATES).fill(0));

  for (let s = 0; s < N_STATES; s++) dp[0][s] = emissions[0][s];

  for (let b = 1; b < totalBeats; b++) {
    const stayBonus = b % 4 === 0 ? 0.25 : (b % 2 === 0 ? 0.38 : 0.55);
    let bestPrev = 0;
    let bestPrevScore = -Infinity;
    for (let p = 0; p < N_STATES; p++) {
      if (dp[b - 1][p] > bestPrevScore) {
        bestPrevScore = dp[b - 1][p];
        bestPrev = p;
      }
    }
    for (let curr = 0; curr < N_STATES; curr++) {
      const stayScore = dp[b - 1][curr] + stayBonus;
      if (stayScore >= bestPrevScore) {
        dp[b][curr] = stayScore + emissions[b][curr];
        back[b][curr] = curr;
      } else {
        dp[b][curr] = bestPrevScore + emissions[b][curr];
        back[b][curr] = bestPrev;
      }
    }
  }

  const path = new Array<number>(totalBeats).fill(24);
  let lastBest = 0;
  let lastBestScore = -Infinity;
  for (let s = 0; s < N_STATES; s++) {
    if (dp[totalBeats - 1][s] > lastBestScore) {
      lastBestScore = dp[totalBeats - 1][s];
      lastBest = s;
    }
  }
  path[totalBeats - 1] = lastBest;
  for (let b = totalBeats - 1; b > 0; b--) {
    path[b - 1] = back[b][path[b]];
  }

  const chords: BeatChord[] = path.map((state, beat) => ({
    beat,
    ...stateToChord(state),
  }));

  return { key, beatsPerChord: 1, chords };
}
