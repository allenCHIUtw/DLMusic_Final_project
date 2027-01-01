import { describe, expect, it } from 'vitest';
import { makeDemo } from './midi.js';
import { visualBeatAt } from './visualBeat';

describe('visual recording beats', () => {
  it('starts at the selected bar and integrates tempo changes within a beat', () => {
    const midi = makeDemo();
    midi.tempos = [{ tick: 0, us: 500000 }, { tick: 1920, us: 1000000 }, { tick: 2160, us: 500000 }];
    expect(visualBeatAt(midi, 1920, 0)).toMatchObject({ beat: 1, total: 4, bpm: 60, progress: 0 });
    expect(visualBeatAt(midi, 1920, 0.5)).toMatchObject({ beat: 1, bpm: 120, progress: 0.5 });
    expect(visualBeatAt(midi, 1920, 0.75)).toMatchObject({ beat: 2, progress: 0 });
  });
  it('follows meter changes, including eighth-note beats', () => {
    const midi = makeDemo();
    midi.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 1920, numerator: 3, denominator: 8 }, { tick: 2640, numerator: 2, denominator: 4 }];
    expect(visualBeatAt(midi, 1920, 0)).toMatchObject({ beat: 1, total: 3 });
    expect(visualBeatAt(midi, 1920, 0.25)).toMatchObject({ beat: 2, total: 3 });
    expect(visualBeatAt(midi, 1920, 0.5)).toMatchObject({ beat: 3, total: 3 });
    expect(visualBeatAt(midi, 1920, 0.75)).toMatchObject({ beat: 1, total: 2 });
  });
  it('catches up after delayed frames and continues beyond the original song end', () => {
    const midi = makeDemo();
    midi.maxTick = 2400;
    const result = visualBeatAt(midi, 1920, 10.125);
    expect(result).toMatchObject({ beat: 1, total: 4, progress: 0.25, pulseKey: 11520 });
    expect(visualBeatAt(midi, 1920, -1)).toMatchObject({ beat: 1, progress: 0 });
  });
});
