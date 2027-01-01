import { describe, expect, it } from 'vitest';
import { assignMidiRoles } from './midiRoles';
import { encodeMidi, makeBars, makeDemo, parseMidi, spliceMidiTime } from './midi.js';
import { threeRoleMidi } from './test/midiFixture';

function source(pitches: number[][], names?: string[]) {
  const midi = makeDemo();
  midi.notes = pitches.flatMap((notes, track) => notes.map((pitch, i) => ({
    pitch, track, channel: track, start: i * 480, end: i * 480 + 240, velocity: 90,
  })));
  midi.trackCount = pitches.length;
  midi.trackNames = names;
  midi.maxTick = 1920;
  midi.bars = makeBars(midi);
  return parseMidi(encodeMidi(midi).buffer);
}

describe('automatic MIDI roles', () => {
  it.each([
    [[[60]], ['MELODY']],
    [[[48], [72]], ['PIANO', 'MELODY']],
    [[[60], [48], [72]], ['BRIDGE', 'PIANO', 'MELODY']],
    // Rank by mean rather than the highest note or first note.
    [[[90, 40, 40], [65, 65]], ['PIANO', 'MELODY']],
    [[[60], [60]], ['MELODY', 'PIANO']],
  ] as [number[][], string[]][])('assigns %j to %j', (pitches, expected) => {
    const midi = source(pitches);
    const result = assignMidiRoles(midi);
    expect(result.trackNames).toEqual(expected);
    expect(result.notes).toEqual(midi.notes);
    expect(parseMidi(encodeMidi(result).buffer).trackNames).toEqual(expected);
    expect(midi.trackNames?.filter(Boolean) ?? []).toEqual([]);
  });

  it('ignores conductor and empty tracks when counting musical tracks', () => {
    const result = assignMidiRoles(source([[], [48], [], [72]]));
    expect(result.trackNames?.[1]).toBe('PIANO');
    expect(result.trackNames?.[3]).toBe('MELODY');
    expect(result.trackCount).toBe(4);
  });

  it('preserves explicit roles even when pitch order differs and keeps other metadata', () => {
    const bytes = threeRoleMidi();
    const midi = parseMidi(bytes.buffer);
    expect(encodeMidi(assignMidiRoles(midi, true))).toEqual(bytes);
    const result = assignMidiRoles(midi);
    expect(result.trackNames).toEqual(['MELODY', 'BRIDGE', 'PIANO']);
    expect(result.notes).toEqual(midi.notes);
    expect(result.controls).toEqual(midi.controls);
    const output = encodeMidi(result);
    expect(new TextDecoder().decode(output)).toContain('test');
    expect([...output].filter(byte => byte === 17)).toHaveLength(3);
  });

  it('fills missing roles while honoring an explicit melody', () => {
    const result = assignMidiRoles(source([[48], [72]], ['MELODY', 'Strings']));
    expect(result.trackNames).toEqual(['MELODY', 'PIANO']);
  });

  it.each([[[60]], [[48], [72]], [[60], [48], [72]]])('prepares a backend-compatible source %j', (...pitches) => {
    const midi = source(pitches);
    const result = assignMidiRoles(assignMidiRoles(midi), true);
    expect(result.trackNames?.filter(Boolean).sort()).toEqual(['BRIDGE', 'MELODY', 'PIANO']);
    expect(result.notes).toEqual(midi.notes);
    expect(result.bars).toEqual(midi.bars);
    expect(new DataView(encodeMidi(result).buffer).getUint16(8)).toBe(1);
    expect(encodeMidi(assignMidiRoles(result, true))).toEqual(encodeMidi(result));
  });

  it('keeps role names when resizing removes all notes', () => {
    const midi = assignMidiRoles(source([[60]]));
    const silent = spliceMidiTime(midi, 0, 480, 0);
    expect(silent.notes).toEqual([]);
    expect(assignMidiRoles(silent, true).trackNames?.sort()).toEqual(['BRIDGE', 'MELODY', 'PIANO']);
  });

  it('rejects more than three note-bearing tracks and duplicate role names', () => {
    expect(() => assignMidiRoles(source([[40], [50], [60], [70]]))).toThrow('1–3');
    expect(() => assignMidiRoles(source([[48], [72]], ['MELODY', 'MELODY']))).toThrow('重複');
  });
});
