import type { Note } from './types';

/** Fit all notes with three semitones of padding, rounded outward to C ticks. */
export function pitchRange(notes: Pick<Note, 'pitch'>[]) {
  let min = Infinity, max = -Infinity;
  for (const { pitch } of notes) {
    if (!Number.isInteger(pitch) || pitch < 0 || pitch > 127) continue;
    min = Math.min(min, pitch); max = Math.max(max, pitch);
  }
  if (!Number.isFinite(min)) return { min: 48, max: 72 };
  return {
    min: Math.max(0, Math.floor((min - 3) / 12) * 12),
    max: Math.min(127, Math.ceil((max + 3) / 12) * 12),
  };
}
