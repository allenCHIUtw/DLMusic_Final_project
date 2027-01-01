export interface DecodedAudio {
  sampleRate: number;
  length: number;
  numberOfChannels: number;
  duration: number;
  getChannelData(channel: number): Float32Array;
}

/** Decode without opening a speaker or microphone audio session. */
export async function decodeForTrim(blob: Blob): Promise<DecodedAudio> {
  const context = new OfflineAudioContext(1, 1, 44100);
  return context.decodeAudioData(await blob.arrayBuffer());
}

/** Encode a PCM WAV crop, optionally filling an overhanging tail with silence. */
export function trimToWav(audio: DecodedAudio, start: number, end: number, { padEnd = false }: { padEnd?: boolean } = {}): Blob {
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= audio.duration || (!padEnd && end > audio.duration) || end <= start) {
    throw new Error('請選擇有效的音訊起點與終點。');
  }
  const first = Math.round(start * audio.sampleRate);
  const last = Math.min(audio.length, Math.round(end * audio.sampleRate));
  const frames = padEnd ? Math.round((end - start) * audio.sampleRate) : last - first, channels = audio.numberOfChannels;
  if (frames < 1) throw new Error('裁切範圍太短，請保留至少一個音訊樣本。');
  const bytes = new ArrayBuffer(44 + frames * channels * 2), view = new DataView(bytes);
  const writeText = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeText(0, 'RIFF'); view.setUint32(4, bytes.byteLength - 8, true); writeText(8, 'WAVE');
  writeText(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, channels, true); view.setUint32(24, audio.sampleRate, true);
  view.setUint32(28, audio.sampleRate * channels * 2, true); view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true); writeText(36, 'data'); view.setUint32(40, frames * channels * 2, true);
  const data = Array.from({ length: channels }, (_, channel) => audio.getChannelData(channel));
  let offset = 44;
  for (let frame = first; frame < first + frames; frame++) {
    for (const channel of data) {
      const value = Math.max(-1, Math.min(1, frame < audio.length ? channel[frame] : 0));
      view.setInt16(offset, Math.round(value * (value < 0 ? 32768 : 32767)), true);
      offset += 2;
    }
  }
  return new Blob([bytes], { type: 'audio/wav' });
}

export function waveformPeaks(audio: DecodedAudio, count = 180): number[] {
  const channels = Array.from({ length: audio.numberOfChannels }, (_, channel) => audio.getChannelData(channel));
  return Array.from({ length: count }, (_, bucket) => {
    const first = Math.floor(bucket * audio.length / count), last = Math.floor((bucket + 1) * audio.length / count);
    let peak = 0;
    for (const channel of channels) {
      for (let frame = first; frame < last; frame++) peak = Math.max(peak, Math.abs(channel[frame]));
    }
    return Math.min(1, peak);
  });
}
