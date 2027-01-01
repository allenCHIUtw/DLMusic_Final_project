// Public facade: UI components depend on this file, not a concrete transport.
export { musicService, mockService, transcriptionMode, generationMode } from './services/index';
export type { MusicService, PipelineStatus } from './services/contracts';
