import type { Midi } from './types';
export class Player {
  constructor(onUpdate: (player: Player) => void);
  midi: Midi | null; tick: number; playing: boolean; loading: boolean; error?: string | null; volume: number;
  setMidi(midi: Midi, preserve?: boolean): void;
  play(): Promise<void>; pause(): void; seek(tick: number): void; setVolume(volume: number): void;
}
