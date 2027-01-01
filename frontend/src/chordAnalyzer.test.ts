import { describe, expect, it } from 'vitest';
import { analyzeChords, formatChordLabel, parseChordLabel } from './chordAnalyzer';
import { makeBars } from './midi.js';
import type { Midi, Note } from './types';

function buildMidi(notes: Note[], totalBeats: number, trackNames?: string[]): Midi {
  const ppq = 480;
  const maxTick = totalBeats * ppq;
  const midi: Midi = {
    ppq,
    notes,
    tempos: [{ tick: 0, us: 500000 }],
    signatures: [{ tick: 0, numerator: 4, denominator: 4 }],
    maxTick,
    trackCount: trackNames ? trackNames.length : 1,
    trackNames,
    bars: [],
  };
  midi.bars = makeBars(midi);
  return midi;
}

function blockChord(pitches: number[], startBeat: number, durationBeats: number, track = 0, channel = 0, velocity = 80): Note[] {
  const ppq = 480;
  return pitches.map(pitch => ({
    pitch,
    start: startBeat * ppq,
    end: (startBeat + durationBeats) * ppq,
    velocity,
    track,
    channel,
  }));
}

describe('analyzeChords', () => {
  it('detects C - Am - F - G progression and C major key', () => {
    const notes = [
      ...blockChord([48, 52, 55, 60], 0, 4), // C
      ...blockChord([45, 48, 52, 57], 4, 4), // Am
      ...blockChord([41, 45, 48, 53], 8, 4), // F
      ...blockChord([43, 47, 50, 55], 12, 4), // G
    ];
    const result = analyzeChords(buildMidi(notes, 16, ['PIANO']));
    expect(result.key).toEqual({ tonic: 0, mode: 0 });
    expect(result.beatsPerChord).toBe(1);
    expect(result.chords).toHaveLength(16);
    expect(formatChordLabel(result.chords[0].root, result.chords[0].quality)).toBe('C');
    expect(formatChordLabel(result.chords[4].root, result.chords[4].quality)).toBe('Am');
    expect(formatChordLabel(result.chords[8].root, result.chords[8].quality)).toBe('F');
    expect(formatChordLabel(result.chords[12].root, result.chords[12].quality)).toBe('G');
  });

  it('detects transposed G major key', () => {
    const notes = [
      ...blockChord([55, 59, 62], 0, 4), // G
      ...blockChord([52, 55, 59], 4, 4), // Em
      ...blockChord([48, 52, 55], 8, 4), // C
      ...blockChord([50, 54, 57], 12, 4), // D
    ];
    const result = analyzeChords(buildMidi(notes, 16, ['PIANO']));
    expect(result.key).toEqual({ tonic: 7, mode: 0 });
    expect(formatChordLabel(result.chords[0].root, result.chords[0].quality)).toBe('G');
    expect(formatChordLabel(result.chords[12].root, result.chords[12].quality)).toBe('D');
  });

  it('folds 7th and 9th chords into major/minor triads', () => {
    const notes = [
      ...blockChord([48, 52, 55, 59, 62], 0, 4), // Cmaj9 -> C
      ...blockChord([45, 48, 52, 55], 4, 4),     // Am7 -> Am
      ...blockChord([43, 47, 50, 53], 8, 4),     // G7 -> G
      ...blockChord([48, 52, 55, 60], 12, 4),    // C
    ];
    const result = analyzeChords(buildMidi(notes, 16, ['PIANO']));
    expect(formatChordLabel(result.chords[0].root, result.chords[0].quality)).toBe('C');
    expect(formatChordLabel(result.chords[4].root, result.chords[4].quality)).toBe('Am');
    expect(formatChordLabel(result.chords[8].root, result.chords[8].quality)).toBe('G');
  });

  it('tracks rapid chord changes at per-beat resolution', () => {
    const notes = [
      ...blockChord([48, 52, 55, 60], 0, 4), // Bar 1: C
      ...blockChord([41, 45, 48, 53], 4, 1), // Beat 4: F
      ...blockChord([43, 47, 50, 55], 5, 1), // Beat 5: G
      ...blockChord([45, 48, 52, 57], 6, 1), // Beat 6: Am
      ...blockChord([43, 47, 50, 55], 7, 1), // Beat 7: G
      ...blockChord([48, 52, 55, 60], 8, 4), // Bar 3: C
    ];
    const result = analyzeChords(buildMidi(notes, 12, ['PIANO']));
    const bar2 = result.chords.slice(4, 8).map(c => formatChordLabel(c.root, c.quality));
    expect(bar2).toEqual(['F', 'G', 'Am', 'G']);
  });

  it('outputs N (root=12, quality=0) for silent beats', () => {
    const notes = [
      ...blockChord([48, 52, 55], 0, 4),
    ];
    const result = analyzeChords(buildMidi(notes, 8, ['PIANO']));
    expect(result.chords[0]).toEqual({ beat: 0, root: 0, quality: 1 });
    expect(result.chords[6]).toEqual({ beat: 6, root: 12, quality: 0 });
    expect(formatChordLabel(12, 0)).toBe('N');
  });
});

describe('parseChordLabel', () => {
  it('parses major, minor, enharmonic, slash, and folded extension labels', () => {
    expect(parseChordLabel('C')).toEqual({ root: 0, quality: 1 });
    expect(parseChordLabel('Cmaj')).toEqual({ root: 0, quality: 1 });
    expect(parseChordLabel('C:maj')).toEqual({ root: 0, quality: 1 });
    expect(parseChordLabel('Am')).toEqual({ root: 9, quality: 2 });
    expect(parseChordLabel('a')).toEqual({ root: 9, quality: 2 });
    expect(parseChordLabel('A:min')).toEqual({ root: 9, quality: 2 });
    expect(parseChordLabel('F#m')).toEqual({ root: 6, quality: 2 });
    expect(parseChordLabel('Bb')).toEqual({ root: 10, quality: 1 });
    expect(parseChordLabel('Bbm')).toEqual({ root: 10, quality: 2 });
    expect(parseChordLabel('G7')).toEqual({ root: 7, quality: 1 });
    expect(parseChordLabel('Cmaj7')).toEqual({ root: 0, quality: 1 });
    expect(parseChordLabel('CM7')).toEqual({ root: 0, quality: 1 });
    expect(parseChordLabel('Am7')).toEqual({ root: 9, quality: 2 });
    expect(parseChordLabel('Dsus4')).toEqual({ root: 2, quality: 1 });
    expect(parseChordLabel('C/E')).toEqual({ root: 0, quality: 1 });
    expect(parseChordLabel('N')).toEqual({ root: 12, quality: 0 });
    expect(parseChordLabel('-')).toEqual({ root: 12, quality: 0 });
    expect(parseChordLabel('   ')).toEqual({ root: 12, quality: 0 });
  });

  it('returns null for unrecognized labels', () => {
    expect(parseChordLabel('XYZ')).toBeNull();
    expect(parseChordLabel('H')).toBeNull();
    expect(parseChordLabel('Cfoo')).toBeNull();
  });
});
