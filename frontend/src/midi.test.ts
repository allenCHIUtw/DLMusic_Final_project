import { threeRoleMidi } from './test/midiFixture';
import { describe, expect, it } from 'vitest';
import { encodeMidi, makeBars, makeDemo, mockEdit, parseMidi, secondsToTick, tickToSeconds } from './midi.js';

describe('MIDI timing and editing', () => {
  it('preserves the entire original file and owns its input/output byte buffers', () => {
    const bytes = threeRoleMidi();
    const expected = bytes.slice();
    const midi = parseMidi(bytes.buffer);
    expect(midi.trackCount).toBe(3);
    expect(midi.notes.map(n => n.track)).toEqual([0, 1, 2]);
    bytes.fill(0);
    expect(encodeMidi(midi)).toEqual(expected);
    const exported = encodeMidi(midi);
    exported.fill(0);
    expect(encodeMidi(midi)).toEqual(expected);
    midi.transcriptionModel = 'harmonic_cqt';
    expect(encodeMidi(midi)).toEqual(expected);
  });

  it('does not export stale original notes after an in-place or mock edit', () => {
    const midi = parseMidi(threeRoleMidi().buffer);
    midi.notes[0].pitch = 75;
    expect(parseMidi(encodeMidi(midi).buffer).notes.some(n => n.pitch === 75)).toBe(true);
    const edited = mockEdit(parseMidi(threeRoleMidi().buffer), { start: 0, end: 1 });
    expect(parseMidi(encodeMidi(edited).buffer).notes.map(n => n.pitch).sort()).toEqual([62, 63, 64]);
  });
  it('round-trips notes, tempo and time signature', () => {
    const original = makeDemo();
    const encoded = encodeMidi(original);
    const parsed = parseMidi(encoded.buffer);
    expect(parsed.notes).toHaveLength(original.notes.length);
    expect(parsed.bars).toEqual(original.bars);
    expect(parsed.tempos).toEqual(original.tempos);
    expect(parsed.signatures).toEqual(original.signatures);
    expect(parsed.notes.map(n => [n.pitch, n.start, n.end]).sort()).toEqual(original.notes.map(n => [n.pitch, n.start, n.end]).sort());
  });

  it('preserves program changes on each channel through export and import', () => {
    const midi = makeDemo();
    midi.programs = [{ tick: 0, channel: 0, program: 40 }, { tick: 960, channel: 0, program: 73 }, { tick: 0, channel: 1, program: 24 }];
    midi.banks = [{ tick: 0, channel: 0, controller: 0, value: 2 }, { tick: 960, channel: 0, controller: 32, value: 3 }];
    midi.controls = [{ tick: 240, channel: 0, controller: 64, value: 127 }];
    midi.bends = [{ tick: 480, channel: 0, value: 9000 }];
    const parsed = parseMidi(encodeMidi(midi).buffer);
    expect(parsed.controls).toEqual(midi.controls);
    expect(parsed.bends).toEqual(midi.bends);
    expect(parsed.banks).toEqual(midi.banks);
    expect(parsed.programs).toEqual([{ tick: 0, channel: 0, program: 40 }, { tick: 0, channel: 1, program: 24 }, { tick: 960, channel: 0, program: 73 }]);
  });

  it('converts between ticks and seconds across tempo changes', () => {
    const midi = makeDemo();
    midi.tempos = [{ tick: 0, us: 500000 }, { tick: 1920, us: 1000000 }];
    expect(tickToSeconds(midi, 1920)).toBe(2);
    expect(tickToSeconds(midi, 3840)).toBe(6);
    for (const tick of [0, 480, 1920, 2500, 8000]) expect(secondsToTick(midi, tickToSeconds(midi, tick))).toBeCloseTo(tick);
  });

  it('splits bars at time-signature changes', () => {
    const midi = makeDemo(); midi.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 1920, numerator: 3, denominator: 4 }];
    expect(makeBars(midi).slice(0, 3)).toEqual([{ start: 0, end: 1920 }, { start: 1920, end: 3360 }, { start: 3360, end: 4800 }]);
  });

  it('only edits notes starting inside the selected half-open bar range', () => {
    const midi = makeDemo(), result = mockEdit(midi, { start: 1, end: 3 });
    midi.notes.forEach((note, i) => {
      const selected = note.start >= midi.bars[1].start && note.start < midi.bars[2].end && note.channel !== 9;
      expect(result.notes[i].pitch).toBe(selected ? Math.min(127, note.pitch + 2) : note.pitch);
      expect(note.pitch).toBe(midi.notes[i].pitch);
    });
  });

  it('rejects malformed files', () => expect(() => parseMidi(new ArrayBuffer(8))).toThrow());
});
