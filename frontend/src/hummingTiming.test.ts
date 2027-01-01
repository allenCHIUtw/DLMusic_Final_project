import { describe, expect, it } from 'vitest';
import { applySourceTempo, quantizeHummingMidi, selectionDuration, fitHummingToSelection } from './hummingTiming';
import { encodeMidi, makeBars, makeDemo, parseMidi, tickToSeconds } from './midi.js';
import type { Midi } from './types';

function humming(): Midi {
  const midi = makeDemo();
  midi.notes = [
    { pitch: 60, start: 480, end: 960, velocity: 80, track: 0, channel: 0 },
    { pitch: 64, start: 1440, end: 1920, velocity: 90, track: 0, channel: 0 },
  ];
  midi.maxTick = 2880; midi.trackCount = 1;
  midi.transcriptionModel = 'harmonic_cqt';
  midi.bars = makeBars(midi);
  return midi;
}

function expectSameTimes(before: Midi, after: Midi) {
  before.notes.forEach((note, i) => {
    expect(after.notes[i].pitch).toBe(note.pitch);
    expect(tickToSeconds(after, after.notes[i].start)).toBeCloseTo(tickToSeconds(before, note.start), 2);
    expect(tickToSeconds(after, after.notes[i].end)).toBeCloseTo(tickToSeconds(before, note.end), 2);
  });
  expect(tickToSeconds(after, after.maxTick)).toBeCloseTo(tickToSeconds(before, before.maxTick), 2);
}

describe('transcription source tempo', () => {
  it.each([250000, 666667, 1000000])('uses source tempo %i without trimming silence or changing durations', us => {
    const source = makeDemo(), input = humming();
    source.tempos = [{ tick: 0, us }];
    const original = structuredClone(input);
    const result = applySourceTempo(input, source, { start: 1, end: 2 });
    expect(result.tempos).toEqual([{ tick: 0, us }]);
    expectSameTimes(input, result);
    expect(result.notes[0].start).toBeGreaterThan(0);
    expect(result.maxTick).toBeGreaterThan(result.notes.at(-1)!.end);
    expect(result.transcriptionModel).toBe('harmonic_cqt');
    expect(input).toEqual(original);
    // The generation upload must preserve trailing silence too.
    const uploaded = parseMidi(encodeMidi(result).buffer);
    expectSameTimes(input, uploaded);
    expect(uploaded.tempos).toEqual(result.tempos);
  });

  it('uses the selected bar tempo and follows later tempo changes', () => {
    const source = makeDemo(), input = humming();
    source.tempos = [{ tick: 0, us: 500000 }, { tick: 1920, us: 1000000 }, { tick: 2400, us: 250000 }];
    source.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 1920, numerator: 3, denominator: 4 }];
    source.bars = makeBars(source);
    const result = applySourceTempo(input, source, { start: 1, end: 2 });
    expect(result.tempos).toEqual([{ tick: 0, us: 1000000 }, { tick: 480, us: 250000 }]);
    expect(result.signatures[0]).toEqual({ tick: 0, numerator: 3, denominator: 4 });
    expect(result.bars[0]).toEqual({ start: 0, end: 1440 });
    expectSameTimes(input, result);
    expectSameTimes(input, parseMidi(encodeMidi(result).buffer));
  });

  it('converts different PPQs, input tempo changes, and timed MIDI events together', () => {
    const source = makeDemo(), input = humming();
    source.ppq = 960; source.tempos = [{ tick: 0, us: 1000000 }]; source.bars = makeBars(source);
    input.tempos = [{ tick: 0, us: 500000 }, { tick: 960, us: 1000000 }];
    input.programs = [{ tick: 0, channel: 0, program: 40 }];
    input.banks = [{ tick: 0, channel: 0, controller: 0, value: 1 }];
    input.controls = [{ tick: 1440, channel: 0, controller: 1, value: 20 }];
    input.bends = [{ tick: 1680, channel: 0, value: 9000 }];
    const result = applySourceTempo(input, source, { start: 0, end: 1 });
    expect(result.ppq).toBe(960);
    expectSameTimes(input, result);
    expect(result.programs).toEqual(input.programs);
    expect(result.banks).toEqual(input.banks);
    expect(result.controls?.[0].tick).toBe(1920);
    expect(result.bends?.[0].tick).toBe(2400);
    expectSameTimes(input, parseMidi(encodeMidi(result).buffer));
  });
});

describe('sixteenth-note transcription preview', () => {
  it('closes short gaps, retains grid rests and uploads the same quantized notes', () => {
    const input = humming();
    input.notes = [
      { ...input.notes[0], start: 110, end: 470 },
      { ...input.notes[1], start: 490, end: 710 },
      { ...input.notes[0], start: 850, end: 855 },
    ];
    input.maxTick = 1090;
    const original = structuredClone(input);
    const result = quantizeHummingMidi(input);
    expect(result.notes.map(n => [n.start, n.end])).toEqual([[120, 480], [480, 720], [840, 960]]);
    expect(result.maxTick).toBe(1080);
    expect(result.transcriptionModel).toBe('harmonic_cqt');
    const uploaded = parseMidi(encodeMidi(result).buffer);
    expect(uploaded.notes.map(n => [n.pitch, n.start, n.end])).toEqual(result.notes.map(n => [n.pitch, n.start, n.end]));
    expect(uploaded.maxTick).toBe(result.maxTick);
    expect(input).toEqual(original);
  });

  it('matches Python ties-to-even and resolves same-cell starts and overlapping tails', () => {
    const input = humming();
    input.notes = [
      { ...input.notes[0], pitch: 60, start: 60, end: 900 },
      { ...input.notes[0], pitch: 62, start: 180, end: 900 },
      { ...input.notes[0], pitch: 67, start: 240, end: 700 },
      { ...input.notes[0], pitch: 64, start: 300, end: 800 },
      { ...input.notes[0], pitch: 69, start: 420, end: 430 },
    ];
    const result = quantizeHummingMidi(input);
    expect(result.notes.map(n => [n.pitch, n.start, n.end])).toEqual([
      [60, 0, 240], [67, 240, 480], [69, 480, 600],
    ]);
    expect(quantizeHummingMidi(result)).toEqual(result);
  });

  it('represents exact grid positions with odd PPQ and preserves tempo-event beat positions', () => {
    const input = humming();
    input.ppq = 441;
    input.tempos = [{ tick: 0, us: 500000 }, { tick: 441, us: 1000000 }];
    const result = quantizeHummingMidi(input);
    expect(result.ppq).toBe(1764);
    expect(result.tempos[1].tick / result.ppq).toBe(1);
    for (const note of result.notes) {
      expect(Number.isInteger(note.start)).toBe(true);
      expect(Number.isInteger(note.end)).toBe(true);
      expect(note.start % (result.ppq / 4)).toBe(0);
      expect(note.end % (result.ppq / 4)).toBe(0);
    }
    const uploaded = parseMidi(encodeMidi(result).buffer);
    expect(uploaded.ppq).toBe(result.ppq);
    expect(uploaded.notes.map(n => [n.start, n.end])).toEqual(result.notes.map(n => [n.start, n.end]));
  });
});

describe('fixed selection timing', () => {
  it('calculates the exact duration across tempo and signature changes', () => {
    const source = makeDemo();
    source.tempos = [{ tick: 0, us: 500000 }, { tick: 2400, us: 1000000 }];
    source.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 3840, numerator: 3, denominator: 4 }];
    source.bars = makeBars(source);
    expect(selectionDuration(source, { start: 1, end: 3 })).toBe(6.5);
  });
  it('pads rests, clips boundary notes and preserves selected metadata through MIDI encoding', () => {
    const source = makeDemo(), input = humming();
    source.tempos = [{ tick: 0, us: 1000000 }, { tick: 2400, us: 500000 }];
    source.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 3840, numerator: 3, denominator: 4 }];
    source.bars = makeBars(source);
    input.notes = [{ ...input.notes[0], start: 3200, end: 4000 }, { ...input.notes[0], start: 3400, end: 4500 }];
    const original = structuredClone(input);
    const result = fitHummingToSelection(input, source, { start: 1, end: 3 });
    expect(result.maxTick).toBe(3360);
    expect(result.notes.map(n => [n.start, n.end])).toEqual([[3200, 3360]]);
    expect(result.tempos).toEqual([{ tick: 0, us: 1000000 }, { tick: 480, us: 500000 }]);
    const uploaded = parseMidi(encodeMidi(result).buffer);
    expect(uploaded.maxTick).toBe(3360); expect(uploaded.bars).toHaveLength(2);
    const silentTail = fitHummingToSelection(humming(), source, { start: 1, end: 3 });
    expect(silentTail.maxTick).toBe(3360); expect(silentTail.notes.at(-1)!.end).toBe(1920);
    expect(input).toEqual(original);
  });
});
