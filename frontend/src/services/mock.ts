import { mockEdit, mockHum } from '../midi.js';
import type { MusicService } from './contracts';

const delay = () => new Promise<void>(resolve => setTimeout(resolve, 450));

export const mockService: MusicService = {
  async transcribe(_audio) { await delay(); return mockHum(); },
  async generate(source, range, _humming, _chords) { await delay(); return mockEdit(source, range); },
};
