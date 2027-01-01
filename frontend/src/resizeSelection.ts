import { spliceMidiTime } from './midi.js';
import type { BarRange, Midi } from './types';

/** Resize B at its tail; keep A in place and move C as a whole. */
export function resizeSelection(source: Midi, range: BarRange, humming: Midi): { source: Midi; range: BarRange } {
  if (!Number.isInteger(range.start) || !Number.isInteger(range.end)
      || range.start < 0 || range.end <= range.start || range.end > source.bars.length) {
    throw new Error('請選擇有效的小節範圍。');
  }
  const count = humming.bars.length;
  if (!count) throw new Error('哼唱 MIDI 沒有有效的小節。');
  const selectedCount = range.end - range.start;
  const start = source.bars[range.start].start;
  const end = source.bars[range.end - 1].end;
  const lastBar = source.bars[range.end - 1];
  const meter = source.signatures.filter(event => event.tick <= lastBar.start).at(-1)!;
  const barTicks = source.ppq * meter.numerator * 4 / meter.denominator;
  const nextEnd = count < selectedCount
    ? source.bars[range.start + count - 1].end
    : end + (count - selectedCount) * barTicks;
  // The backend aligns in beats. A different uploaded meter must not silently lose notes.
  if (humming.maxTick / humming.ppq > (nextEnd - start) / source.ppq + 1e-8) {
    throw new Error('哼唱與原曲的拍號不一致，調整小節數後仍超出片段長度，請使用相同拍號的旋律。');
  }
  if (nextEnd === end) return { source, range };
  return {
    source: spliceMidiTime(source, Math.min(nextEnd, end), end, Math.max(0, nextEnd - end)),
    range: { start: range.start, end: range.start + count },
  };
}
