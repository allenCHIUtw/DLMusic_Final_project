/** A single audio buffer keeps all four cues on the same playback timeline. */
export function countInSamples(sampleRate: number, beatSeconds: number, leadSeconds = 0.25) {
  const samples = new Float32Array(Math.ceil((leadSeconds + 4 * beatSeconds) * sampleRate));
  const duration = Math.min(0.12, beatSeconds * 0.5);
  for (let beat = 0; beat < 4; beat++) {
    const offset = Math.round((leadSeconds + beat * beatSeconds) * sampleRate);
    const frequency = beat === 0 ? 1000 : 800;
    for (let i = 0; i < Math.floor(duration * sampleRate); i++) {
      const t = i / sampleRate;
      const envelope = Math.min(1, t / 0.004) * Math.pow(1 - t / duration, 2);
      samples[offset + i] = 0.35 * envelope * Math.sin(2 * Math.PI * frequency * t);
    }
  }
  return samples;
}
