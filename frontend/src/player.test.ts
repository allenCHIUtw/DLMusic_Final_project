import { afterEach, describe, expect, it, vi } from 'vitest';
import { Player } from './player.js';
import { makeDemo } from './midi.js';

const calls = vi.hoisted(() => ({ send: [] as unknown[][] }));
vi.mock('js-synthesizer', () => ({ AudioWorkletNodeSynthesizer: class {
  init() {} createAudioNode() { return { connect() {}, disconnect() {} }; }
  async loadSFont() {} setGain() {} midiSystemReset() { calls.send.push(['reset']); }
  midiAllSoundsOff() {} midiControl(...a: number[]) { calls.send.push(['control', ...a]); }
  midiProgramChange(...a: number[]) { calls.send.push(['program', ...a]); }
  midiPitchBend(...a: number[]) { calls.send.push(['bend', ...a]); }
  midiNoteOn(...a: number[]) { calls.send.push(['on', ...a]); }
  midiNoteOff(...a: number[]) { calls.send.push(['off', ...a]); }
} }));

describe('SoundFont player', () => {
  afterEach(() => { vi.unstubAllGlobals(); calls.send.length = 0; });
  it('restores channel settings and sounding notes when starting in the middle', async () => {
    vi.stubGlobal('AudioContext', class { currentTime = 0; sampleRate = 44100; audioWorklet = { addModule: async () => {} }; destination = {}; async resume() {} });
    vi.stubGlobal('fetch', async () => ({ ok: true, arrayBuffer: async () => new ArrayBuffer(1) }));
    const midi = makeDemo();
    midi.programs = [{ tick: 0, channel: 0, program: 40 }, { tick: 960, channel: 0, program: 73 }];
    midi.controls = [{ tick: 100, channel: 0, controller: 64, value: 127 }];
    midi.bends = [{ tick: 200, channel: 0, value: 9000 }];
    const player = new Player(() => {}); player.setMidi(midi); player.seek(250);
    await player.play();
    expect(calls.send).toContainEqual(['program', 0, 40]);
    expect(calls.send).not.toContainEqual(['program', 0, 73]);
    expect(calls.send).toContainEqual(['control', 0, 64, 127]);
    expect(calls.send).toContainEqual(['bend', 0, 9000]);
    expect(calls.send).toContainEqual(['on', 0, 60, 95]);
    player.pause();
  });
});
