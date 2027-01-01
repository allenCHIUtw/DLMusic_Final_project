import { describe, expect, it } from 'vitest';
import { encodeMidi, makeBars, makeDemo, parseMidi, spliceMidiTime } from './midi.js';
import { resizeSelection } from './resizeSelection';
import { threeRoleMidi } from './test/midiFixture';

function melody(bars: number) {
  const midi = makeDemo();
  midi.notes = [{ ...midi.notes[0], start: 120, end: 480 }];
  midi.maxTick = bars * 1920;
  midi.bars = makeBars(midi);
  return midi;
}

describe('resize the selected B segment to humming bar count', () => {
  it('inserts multiple blank bars after B, moves all C tracks, and preserves A and B', () => {
    const source = makeDemo(), original = structuredClone(source);
    const { source: result, range } = resizeSelection(source, { start: 1, end: 3 }, melody(4));
    expect(range).toEqual({ start: 1, end: 5 });
    expect(result.bars).toHaveLength(10);
    expect(result.maxTick).toBe(source.maxTick + 3840);
    for (const note of source.notes) {
      const shift = note.start >= 5760 ? 3840 : 0;
      expect(result.notes).toContainEqual({ ...note, start: note.start + shift, end: note.end + shift });
    }
    expect(result.notes.filter(n => n.start < 9600 && n.end > 5760)).toEqual([]);
    expect(source).toEqual(original);
  });

  it('removes multiple bars from the tail of B and brings all of C forward', () => {
    const source = makeDemo(), original = structuredClone(source);
    const { source: result, range } = resizeSelection(source, { start: 1, end: 4 }, melody(1));
    expect(range).toEqual({ start: 1, end: 2 });
    expect(result.bars).toHaveLength(6);
    expect(result.maxTick).toBe(source.maxTick - 3840);
    expect(result.notes).toHaveLength(source.notes.filter(n => n.start < 3840 || n.start >= 7680).length);
    for (const note of source.notes.filter(n => n.start >= 7680)) {
      expect(result.notes).toContainEqual({ ...note, start: note.start - 3840, end: note.end - 3840 });
    }
    expect(source).toEqual(original);
  });

  it('leaves equal-length selections intact, including original upload bytes', () => {
    const source = parseMidi(threeRoleMidi().buffer), range = { start: 0, end: 1 };
    const prepared = resizeSelection(source, range, melody(1));
    expect(prepared.source).toBe(source);
    expect(prepared.range).toBe(range);
  });

  it('preserves separate tracks, role names and unmodeled metadata when extending the final bar', () => {
    const source = parseMidi(threeRoleMidi().buffer);
    const { source: result, range } = resizeSelection(source, { start: 0, end: 1 }, melody(3));
    expect(result.trackCount).toBe(3);
    expect(result.notes).toEqual(source.notes);
    expect(result.maxTick).toBe(5760);
    expect(result.bars).toHaveLength(3);
    expect(range).toEqual({ start: 0, end: 3 });
    const encoded = encodeMidi(result), text = new TextDecoder().decode(encoded);
    for (const name of ['MELODY', 'BRIDGE', 'PIANO', 'test']) expect(text).toContain(name);
    expect([...encoded].filter(n => n === 17)).toHaveLength(3); // Original note-off velocities.
    expect(parseMidi(encoded.buffer).notes).toEqual(source.notes);
  });

  it('splits boundary-crossing notes so inserted bars are blank', () => {
    const source = makeDemo();
    source.notes = [{ ...source.notes[0], start: 5000, end: 6000 }];
    const result = spliceMidiTime(source, 5760, 5760, 1920);
    expect(result.notes.map(n => [n.start, n.end])).toEqual([[5000, 5760], [7680, 7920]]);
    const shortened = spliceMidiTime(source, 5280, 5760, 0);
    expect(shortened.notes.map(n => [n.start, n.end])).toEqual([[5000, 5280], [5280, 5520]]);
  });

  it('moves C tempo, meter and controller changes with C and retains deleted state at the join', () => {
    const source = makeDemo();
    source.tempos = [{ tick: 0, us: 500000 }, { tick: 4200, us: 750000 }, { tick: 5760, us: 1000000 }];
    source.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 5760, numerator: 3, denominator: 4 }];
    source.controls = [{ tick: 6000, channel: 1, controller: 1, value: 55 }];
    source.bars = makeBars(source);
    const longer = resizeSelection(source, { start: 1, end: 3 }, melody(3)).source;
    expect(longer.tempos.at(-1)).toEqual({ tick: 7680, us: 1000000 });
    expect(longer.signatures.at(-1)?.tick).toBe(7680);
    expect(longer.controls?.[0].tick).toBe(7920);
    const shorter = resizeSelection(source, { start: 1, end: 3 }, melody(1)).source;
    expect(shorter.tempos.at(-1)).toEqual({ tick: 3840, us: 1000000 });
    expect(shorter.signatures.at(-1)?.tick).toBe(3840);
    expect(shorter.controls?.[0].tick).toBe(4080);
  });

  it('retains a partial B bar boundary when C changes meter mid-bar', () => {
    const source = makeDemo();
    source.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 2880, numerator: 3, denominator: 4 }];
    source.bars = makeBars(source);
    const humming = melody(3);
    // Three bars at this boundary: one short B bar, then two full 4/4 bars.
    humming.maxTick = 4800; humming.bars = makeBars(humming);
    const result = resizeSelection(source, { start: 1, end: 2 }, humming);
    expect(result.range).toEqual({ start: 1, end: 4 });
    expect(result.source.bars.slice(1, 4)).toEqual([
      { start: 1920, end: 2880 }, { start: 2880, end: 4800 }, { start: 4800, end: 6720 },
    ]);
    expect(result.source.signatures.at(-1)?.tick).toBe(6720);
  });

  it('allows a shortened source to become silent when all notes were in the removed bars', () => {
    const source = melody(3);
    source.notes = [{ ...source.notes[0], start: 4000, end: 4480 }];
    const result = resizeSelection(source, { start: 0, end: 3 }, melody(1));
    expect(result.source.notes).toEqual([]);
    expect(result.source.bars).toHaveLength(1);
    expect(result.source.maxTick).toBe(1920);
    expect(encodeMidi(result.source).length).toBeGreaterThan(0);
  });

  it('counts the complete MIDI extent including trailing silent bars', () => {
    const humming = melody(4);
    const result = resizeSelection(makeDemo(), { start: 1, end: 2 }, humming);
    expect(result.range).toEqual({ start: 1, end: 5 });
    expect(humming.maxTick).toBe(7680);
  });
});
