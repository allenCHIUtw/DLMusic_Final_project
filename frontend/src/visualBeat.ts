import { secondsToTick, tickToSeconds } from './midi.js';
import type { Midi } from './types';

export interface VisualBeat { beat: number; total: number; bpm: number; pulseKey: number | string; progress: number }

/** Derive the current beat from elapsed time, so delayed frames never accumulate drift. */
export function visualBeatAt(midi: Midi, originTick: number, elapsed: number): VisualBeat {
  const tick = secondsToTick(midi, tickToSeconds(midi, originTick) + Math.max(0, elapsed));
  const signature = midi.signatures.filter(event => event.tick <= tick).at(-1) ?? { tick: 0, numerator: 4, denominator: 4 };
  const tempo = midi.tempos.filter(event => event.tick <= tick).at(-1) ?? { us: 500000 };
  const beatTicks = midi.ppq * 4 / signature.denominator;
  const position = Math.max(0, (tick - signature.tick) / beatTicks);
  const whole = Math.floor(position + 1e-8);
  return {
    beat: whole % signature.numerator + 1,
    total: signature.numerator,
    bpm: Math.round(60000000 / tempo.us),
    pulseKey: signature.tick + whole * beatTicks,
    progress: Math.max(0, Math.min(1, position - whole)),
  };
}
