import type { BarRange, ChordAnalysis, Midi } from '../types';

export interface PipelineStatus {
  configured: boolean;
  missing_modules: string[];
  checkpoint_configured: boolean;
  representation: string;
  decoding: string;
}

export interface MusicService {
  transcribe(audio: Blob): Promise<Midi>;
  generate(source: Midi, range: BarRange, humming: Midi, chords?: ChordAnalysis): Promise<Midi>;
}
