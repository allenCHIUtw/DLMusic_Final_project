import { makeBars, secondsToTick, tickToSeconds } from './midi.js';
import type { BarRange, Midi } from './types';

/** Express the transcription on the source's beat timeline, preserving elapsed time. */
export function applySourceTempo(humming: Midi, source: Midi, range: BarRange): Midi {
  if (!Number.isInteger(range.start) || !Number.isInteger(range.end)
      || range.start < 0 || range.end <= range.start || range.end > source.bars.length) {
    throw new Error('請選擇有效的小節範圍。');
  }
  const origin = source.bars[range.start].start;
  const originSeconds = tickToSeconds(source, origin);
  const convert = (tick: number) => Math.max(0, Math.round(
    secondsToTick(source, originSeconds + tickToSeconds(humming, tick)) - origin,
  ));
  const notes = humming.notes.map(note => {
    const start = convert(note.start);
    return { ...note, start, end: Math.max(start + 1, convert(note.end)) };
  });
  const maxTick = notes.reduce((end, note) => Math.max(end, note.end), convert(humming.maxTick));
  const tempo = source.tempos.filter(event => event.tick <= origin).at(-1) ?? { us: 500000 };
  const signature = source.signatures.filter(event => event.tick <= origin).at(-1)
    ?? { numerator: 4, denominator: 4 };
  const remap = <T extends { tick: number }>(events?: T[]) =>
    events?.map(event => ({ ...event, tick: convert(event.tick) }));
  const result: Midi = {
    ...humming,
    ppq: source.ppq,
    notes,
    maxTick,
    programs: remap(humming.programs),
    banks: remap(humming.banks),
    controls: remap(humming.controls),
    bends: remap(humming.bends),
    tempos: [
      { tick: 0, us: tempo.us },
      ...source.tempos.filter(event => event.tick > origin && event.tick < origin + maxTick)
        .map(event => ({ ...event, tick: event.tick - origin })),
    ],
    signatures: [
      { tick: 0, numerator: signature.numerator, denominator: signature.denominator },
      ...source.signatures.filter(event => event.tick > origin && event.tick < origin + maxTick)
        .map(event => ({ ...event, tick: event.tick - origin })),
    ],
  };
  result.bars = makeBars(result);
  return result;
}

// Python's round() uses ties-to-even; match the backend grid quantizer.
function roundGrid(value: number): number {
  const lower = Math.floor(value);
  return value - lower === 0.5 ? lower + lower % 2 : Math.round(value);
}

/** Match clean_melody_tokens: highest pitch per onset cell, no resumed tails. */
export function quantizeHummingMidi(midi: Midi): Midi {
  // Ensure each sixteenth is an integer number of MIDI ticks, even for odd PPQ.
  const factor = midi.ppq % 4 === 0 ? 1 : midi.ppq % 2 === 0 ? 2 : 4;
  const ppq = midi.ppq * factor <= 32767 ? midi.ppq * factor : 32764;
  const scale = ppq / midi.ppq;
  const cell = midi.ppq / 4;
  const step = ppq / 4;
  const winners = new Map<number, { note: Midi['notes'][number]; end: number }>();
  for (const note of [...midi.notes].sort((a, b) => a.start - b.start || a.pitch - b.pitch)) {
    const start = roundGrid(note.start / cell);
    const end = Math.max(start + 1, roundGrid(note.end / cell));
    const prior = winners.get(start);
    if (!prior || note.pitch > prior.note.pitch) winners.set(start, { note, end });
  }
  const ordered = [...winners.entries()].sort(([a], [b]) => a - b);
  const notes = ordered.map(([start, { note, end }], index) => ({
    ...note,
    start: start * step,
    end: Math.min(end, ordered[index + 1]?.[0] ?? end) * step,
  }));
  const remap = <T extends { tick: number }>(events: T[]): T[] =>
    events.map(event => ({ ...event, tick: Math.round(event.tick * scale) }));
  const result: Midi = {
    ...midi, ppq, notes,
    maxTick: Math.max(roundGrid(midi.maxTick / cell) * step, ...notes.map(note => note.end)),
    programs: midi.programs && remap(midi.programs),
    banks: midi.banks && remap(midi.banks),
    controls: midi.controls && remap(midi.controls),
    bends: midi.bends && remap(midi.bends),
    tempos: remap(midi.tempos),
    signatures: remap(midi.signatures),
  };
  result.bars = makeBars(result);
  return result;
}

/** Exact selected duration, integrating source tempo and time-signature changes. */
export function selectionDuration(source: Midi, range: BarRange): number {
  return tickToSeconds(source, source.bars[range.end - 1].end)
    - tickToSeconds(source, source.bars[range.start].start);
}

/** Keep rests and clip boundary notes without changing the selected source timeline. */
export function fitHummingToSelection(humming: Midi, source: Midi, range: BarRange): Midi {
  const origin = source.bars[range.start].start;
  const end = source.bars[range.end - 1].end;
  const scale = humming.ppq / source.ppq;
  const maxTick = Math.round((end - origin) * scale);
  const events = <T extends { tick: number }>(values?: T[]) => values?.filter(e => e.tick < maxTick);
  const tempo = source.tempos.filter(e => e.tick <= origin).at(-1)!;
  const signature = source.signatures.filter(e => e.tick <= origin).at(-1)!;
  return {
    ...humming, maxTick,
    notes: humming.notes.filter(n => n.start < maxTick)
      .map(n => ({ ...n, end: Math.min(n.end, maxTick) })),
    programs: events(humming.programs), banks: events(humming.banks),
    controls: events(humming.controls), bends: events(humming.bends),
    tempos: [{ tick: 0, us: tempo.us }, ...source.tempos.filter(e => e.tick > origin && e.tick < end)
      .map(e => ({ ...e, tick: Math.round((e.tick - origin) * scale) }))],
    signatures: [{ tick: 0, numerator: signature.numerator, denominator: signature.denominator },
      ...source.signatures.filter(e => e.tick > origin && e.tick < end)
        .map(e => ({ ...e, tick: Math.round((e.tick - origin) * scale) }))],
    bars: source.bars.slice(range.start, range.end).map(b => ({
      start: Math.round((b.start - origin) * scale), end: Math.round((b.end - origin) * scale),
    })),
  };
}
