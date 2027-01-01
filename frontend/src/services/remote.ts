import { assignMidiRoles } from '../midiRoles';
import { encodeMidi, parseMidi } from '../midi.js';
import type { MusicService, PipelineStatus } from './contracts';
import { requireSuccess } from './http';

export const remoteService: MusicService = {
  async transcribe(audio) {
    const data = new FormData();
    data.append('audio', audio, 'humming');
    const response = await requireSuccess(await fetch('/api/humming/transcribe', { method: 'POST', body: data }));
    const midi = parseMidi(await response.arrayBuffer());
    midi.transcriptionModel = response.headers.get('X-Humtrans-Model') ?? undefined;
    return midi;
  },
  async generate(source, range, humming, chords) {
    if (!Number.isInteger(range.start) || !Number.isInteger(range.end)
        || range.start < 0 || range.end <= range.start || range.end > source.bars.length) {
      throw new Error('請選擇有效的小節範圍。');
    }
    const data = new FormData();
    data.append('source_midi', new Blob([encodeMidi(assignMidiRoles(source, true))], { type: 'audio/midi' }), 'source.mid');
    data.append('humming_midi', new Blob([encodeMidi(humming)], { type: 'audio/midi' }), 'humming.mid');
    data.append('start_bar', String(range.start));
    data.append('end_bar', String(range.end));
    if (chords) data.append('chords', JSON.stringify(chords));
    const response = await requireSuccess(await fetch('/api/generate', { method: 'POST', body: data }));
    return parseMidi(await response.arrayBuffer());
  },
};

export async function getPipelineStatus(): Promise<PipelineStatus> {
  const response = await requireSuccess(await fetch('/api/pipeline/status'));
  return response.json();
}
