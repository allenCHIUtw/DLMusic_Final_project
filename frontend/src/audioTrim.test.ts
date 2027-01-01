import { describe, expect, it } from 'vitest';
import { trimToWav, waveformPeaks, type DecodedAudio } from './audioTrim';

function fixture(): DecodedAudio {
  const channels = [new Float32Array([-1, -0.5, 0, 0.5, 1, 0.25]), new Float32Array([1, 0.5, 0, -0.5, -1, -0.25])];
  return { sampleRate: 4, length: 6, duration: 1.5, numberOfChannels: 2, getChannelData: channel => channels[channel] };
}

describe('audio head and tail trimming', () => {
  it('writes a standard stereo WAV containing only the selected frames in channel order', async () => {
    const source = fixture();
    const wav = trimToWav(source, 0.25, 1.25), data = await wav.arrayBuffer(), view = new DataView(data);
    expect(wav.type).toBe('audio/wav');
    expect(new TextDecoder().decode(data.slice(0, 4))).toBe('RIFF');
    expect(new TextDecoder().decode(data.slice(8, 12))).toBe('WAVE');
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(2);
    expect(view.getUint32(24, true)).toBe(4);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getUint32(40, true)).toBe(16);
    expect(data.byteLength).toBe(60);
    expect(Array.from({ length: 8 }, (_, i) => view.getInt16(44 + i * 2, true))).toEqual([-16384, 16384, 0, 0, 16384, -16384, 32767, -32768]);
    expect(source.getChannelData(0)[0]).toBe(-1);
    expect(source.length).toBe(6);
  });
  it.each([[0, 0], [1, 0], [-1, 1], [0, 2], [NaN, 1], [0, Infinity], [0, 0.01]])('rejects invalid or empty sample ranges %s–%s', (start, end) => {
    expect(() => trimToWav(fixture(), start, end)).toThrow();
  });
  it.each([2.5, 4])('pads just the crop overhang up to %s seconds with stereo silence', async end => {
    const source = fixture();
    const view = new DataView(await trimToWav(source, 1, end, { padEnd: true }).arrayBuffer());
    expect(view.byteLength).toBe(44 + (end - 1) * 4 * 2 * 2);
    expect(view.getInt16(44, true)).toBe(32767);
    expect(view.getInt16(46, true)).toBe(-32768);
    expect(view.getInt16(48, true)).toBe(8192);
    expect(view.getInt16(50, true)).toBe(-8192);
    for (let offset = 52; offset < view.byteLength; offset += 2) {
      expect(view.getInt16(offset, true)).toBe(0);
    }
    expect(source.length).toBe(6); expect(source.duration).toBe(1.5);
  });
  it('does not append silence when the crop fits, even with padding enabled', async () => {
    const source = fixture();
    expect(new Uint8Array(await trimToWav(source, 0.25, 1.5, { padEnd: true }).arrayBuffer()))
      .toEqual(new Uint8Array(await trimToWav(source, 0.25, 1.5).arrayBuffer()));
  });
  it('requires the crop start to fall within the original recording', () => {
    expect(() => trimToWav(fixture(), 1.5, 3, { padEnd: true })).toThrow();
  });
  it('uses peaks from every channel for the displayed waveform', () => {
    const source = fixture();
    source.getChannelData = channel => channel === 0 ? new Float32Array(6) : new Float32Array([0, 0.5, 0, 1, 0, 0.25]);
    expect(waveformPeaks(source, 3)).toEqual([0.5, 1, 0.25]);
  });
});
