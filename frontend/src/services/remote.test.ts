import { threeRoleMidi } from '../test/midiFixture';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { encodeMidi, makeDemo, mockHum, parseMidi } from '../midi.js';
import { remoteService } from './remote';

afterEach(() => vi.unstubAllGlobals());

describe('remote generation adapter', () => {
  it('uploads inferred role names and empty missing roles for a two-track source', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(threeRoleMidi()));
    vi.stubGlobal('fetch', fetcher);
    const source = makeDemo();
    await remoteService.generate(source, { start: 0, end: 1 }, mockHum());
    const form = fetcher.mock.calls[0][1].body as FormData;
    const uploaded = parseMidi(await (form.get('source_midi') as Blob).arrayBuffer());
    expect(uploaded.trackNames).toEqual(['MELODY', 'PIANO', 'BRIDGE']);
    expect(uploaded.notes.map(note => [note.track, note.pitch, note.start, note.end]).sort())
      .toEqual(source.notes.map(note => [note.track, note.pitch, note.start, note.end]).sort());
    expect(uploaded.notes.some(note => note.track === 2)).toBe(false);
    expect(source.trackCount).toBe(2);
  });

  it('uploads source and humming bytes intact and preserves results for download and another edit', async () => {
    const source = threeRoleMidi();
    const humming = encodeMidi(mockHum());
    const responseBytes = threeRoleMidi();
    const fetcher = vi.fn().mockImplementation(() => Promise.resolve(new Response(responseBytes.slice(), {
      headers: { 'Content-Type': 'audio/midi' },
    })));
    vi.stubGlobal('fetch', fetcher);
    const result = await remoteService.generate(parseMidi(source.buffer), { start: 0, end: 1 }, parseMidi(humming.buffer));
    const form = fetcher.mock.calls[0][1].body as FormData;
    const read = (blob: Blob) => blob.arrayBuffer();
    expect(new Uint8Array(await read(form.get('source_midi') as File))).toEqual(source);
    expect(new Uint8Array(await read(form.get('humming_midi') as File))).toEqual(humming);
    expect(encodeMidi(result)).toEqual(responseBytes);
    await remoteService.generate(result, { start: 0, end: 1 }, parseMidi(humming.buffer));
    const next = fetcher.mock.calls[1][1].body as FormData;
    expect(new Uint8Array(await read(next.get('source_midi') as File))).toEqual(responseBytes);
  });
  it('sends both MIDI inputs and a zero-based half-open bar range', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(encodeMidi(makeDemo()), { headers: { 'Content-Type': 'audio/midi' } }));
    vi.stubGlobal('fetch', fetcher);
    const result = await remoteService.generate(makeDemo(), { start: 1, end: 3 }, mockHum());
    const [url, options] = fetcher.mock.calls[0];
    expect(url).toBe('/api/generate');
    expect(options.body.get('start_bar')).toBe('1');
    expect(options.body.get('end_bar')).toBe('3');
    expect(options.body.get('source_midi').size).toBeGreaterThan(0);
    expect(options.body.get('humming_midi').size).toBeGreaterThan(0);
    expect(result.notes.length).toBeGreaterThan(0);
  });

  it('surfaces unavailable modules without silently producing mock music', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: {
      code: 'modules_unavailable', message: '生成管線尚未完成', missing_modules: ['model'],
    } }), { status: 503 })));
    await expect(remoteService.generate(makeDemo(), { start: 0, end: 1 }, mockHum())).rejects.toThrow('生成管線尚未完成');
  });

  it('rejects invalid selections before sending MIDI', async () => {
    const fetcher = vi.fn();
    vi.stubGlobal('fetch', fetcher);
    await expect(remoteService.generate(makeDemo(), { start: 2, end: 1 }, mockHum())).rejects.toThrow('有效的小節');
    expect(fetcher).not.toHaveBeenCalled();
  });
});
