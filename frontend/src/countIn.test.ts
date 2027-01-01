import { describe, expect, it } from 'vitest';
import { countInSamples } from './countIn';

describe('audible count-in waveform', () => {
  it.each([0.25, 0.5, 1])('contains exactly four audible pulses at %s seconds per beat', beat => {
    const rate = 48000, lead = 0.25;
    const samples = countInSamples(rate, beat, lead);
    expect(samples.length).toBe(Math.ceil((lead + 4 * beat) * rate));
    // Verify the rendered samples contain each cue and silence between cues.
    const energy = (start: number, end: number) => samples.slice(Math.round(start * rate), Math.round(end * rate)).reduce((sum, v) => sum + v * v, 0);
    expect(energy(0, lead)).toBe(0);
    for (let i = 0; i < 4; i++) {
      const at = lead + i * beat;
      expect(energy(at, at + 0.12)).toBeGreaterThan(10);
      expect(energy(at + 0.12, at + beat)).toBe(0);
    }
  });
});
