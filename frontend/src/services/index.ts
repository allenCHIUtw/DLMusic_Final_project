import type { MusicService } from './contracts';
import { mockService } from './mock';
import { remoteService } from './remote';

export { mockService } from './mock';
export const transcriptionMode = import.meta.env.VITE_HUMTRANS_MODE === 'remote' ? 'remote' : 'mock';
export const generationMode = import.meta.env.VITE_GENERATION_MODE === 'remote' ? 'remote' : 'mock';

export const musicService: MusicService = {
  transcribe: transcriptionMode === 'remote' ? remoteService.transcribe : mockService.transcribe,
  generate: generationMode === 'remote' ? remoteService.generate : mockService.generate,
};
