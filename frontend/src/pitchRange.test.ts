import { describe, expect, it } from 'vitest';
import { pitchRange } from './pitchRange';

const notes = (...pitches: number[]) => pitches.map(pitch => ({ pitch }));

describe('dynamic piano roll pitch range', () => {
  it('follows low and high input notes beyond C2–C5', () => {
    expect(pitchRange(notes(24, 38))).toEqual({ min: 12, max: 48 });
    expect(pitchRange(notes(84, 96))).toEqual({ min: 72, max: 108 });
  });
  it('fits a single pitch and clamps to MIDI limits', () => {
    expect(pitchRange(notes(60))).toEqual({ min: 48, max: 72 });
    expect(pitchRange(notes(0, 127))).toEqual({ min: 0, max: 127 });
  });
  it('covers the union of input and output for comparison', () => {
    const range = pitchRange([...notes(36, 60), ...notes(48, 92)]);
    expect(range).toEqual({ min: 24, max: 96 });
  });
  it('keeps a usable empty range and ignores invalid pitches', () => {
    expect(pitchRange([])).toEqual({ min: 48, max: 72 });
    expect(pitchRange(notes(NaN, -1, 128))).toEqual({ min: 48, max: 72 });
  });
});
