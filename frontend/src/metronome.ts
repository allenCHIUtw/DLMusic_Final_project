import { tickToSeconds } from './midi.js';
import type { Midi } from './types';

/** Plays a Sound-generated click; never mixes guide audio into the microphone stream. */
export class RecordingMetronome {
  private context = new AudioContext();
  private buffer: AudioBuffer | null = null;
  private nodes = new Set<AudioBufferSourceNode>();
  private timer: ReturnType<typeof setInterval> | null = null;
  private disposed = false;

  async prepare() {
    // Resume during the record button's user gesture, before fetching or requesting the mic.
    const resume = this.context.resume();
    const decoded = fetch(`${import.meta.env.BASE_URL}audio/metronome.wav`)
      .then(response => {
        if (!response.ok) throw new Error('無法載入節拍音效');
        return response.arrayBuffer();
      }).then(bytes => this.context.decodeAudioData(bytes));
    const [, buffer] = await Promise.all([resume, decoded]);
    if (this.disposed) return;
    if (this.context.state !== 'running') throw new Error('請允許瀏覽器播放音訊');
    this.buffer = buffer;
  }

  private click(at: number) {
    if (this.disposed || !this.buffer) return;
    const node = this.context.createBufferSource();
    node.buffer = this.buffer;
    node.connect(this.context.destination);
    this.nodes.add(node);
    node.onended = () => { node.disconnect(); this.nodes.delete(node); };
    node.start(at);
  }

  countIn(beatSeconds: number) {
    const origin = this.context.currentTime;
    for (let beat = 0; beat < 4; beat++) this.click(origin + beat * beatSeconds);
  }

  startRecording(midi: Midi, originTick: number) {
    const origin = this.context.currentTime;
    const sourceSeconds = tickToSeconds(midi, originTick);
    let nextTick = originTick;
    const schedule = () => {
      if (this.disposed) return;
      const now = this.context.currentTime;
      let at = origin + tickToSeconds(midi, nextTick) - sourceSeconds;
      while (at <= now + 0.1) {
        // Skip stale beats after a suspended tab instead of playing a burst of clicks.
        if (at >= now - 0.025) this.click(Math.max(now, at));
        const signature = midi.signatures.filter(event => event.tick <= nextTick).at(-1)
          ?? { tick: 0, numerator: 4, denominator: 4 };
        const beatTicks = midi.ppq * 4 / signature.denominator;
        const boundary = signature.tick + (Math.floor((nextTick - signature.tick) / beatTicks + 1e-8) + 1) * beatTicks;
        const change = midi.signatures.find(event => event.tick > nextTick)?.tick ?? Infinity;
        nextTick = Math.min(boundary, change);
        at = origin + tickToSeconds(midi, nextTick) - sourceSeconds;
      }
    };
    schedule();
    this.timer = setInterval(schedule, 25);
  }

  stop() {
    if (this.disposed) return;
    this.disposed = true;
    if (this.timer !== null) clearInterval(this.timer);
    for (const node of this.nodes) { node.stop(); node.disconnect(); }
    this.nodes.clear();
    void this.context.close().catch(() => {});
  }
}
