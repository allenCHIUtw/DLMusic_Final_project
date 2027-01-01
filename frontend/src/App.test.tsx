// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from './App';
import { musicService } from './services';
import { Player } from './player.js';
import { makeDemo } from './midi.js';
import * as midiModule from './midi.js';
import * as audioTrimModule from './audioTrim';

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
  vi.stubGlobal('PointerEvent', MouseEvent);
  vi.spyOn(audioTrimModule, 'decodeForTrim').mockResolvedValue({ sampleRate: 100, length: 1000, duration: 10, numberOfChannels: 1, getChannelData: () => new Float32Array(1000) });
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:test'), revokeObjectURL: vi.fn() }));
  HTMLCanvasElement.prototype.setPointerCapture = vi.fn();
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
});
afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe('editing workflow', () => {
  it('labels uploaded tracks internally and shows only the note-bearing track count', async () => {
    const source = makeDemo();
    source.notes = [
      { pitch: 48, start: 0, end: 480, velocity: 90, track: 1, channel: 0 },
      { pitch: 72, start: 0, end: 480, velocity: 90, track: 2, channel: 1 },
    ];
    source.trackCount = 3;
    source.trackNames = ['Conductor'];
    const bytes = midiModule.encodeMidi(source);
    const file = new File([bytes], 'unlabeled.mid', { type: 'audio/midi' });
    Object.defineProperty(file, 'arrayBuffer', { value: async () => bytes.buffer });
    const { container } = render(<App />);
    const setMidi = vi.spyOn(Player.prototype, 'setMidi');
    const upload = container.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(upload, { target: { files: [file] } });
    await waitFor(() => expect(screen.getByText('unlabeled.mid')).toBeTruthy());
    expect(screen.getByText('偵測到 2 個音軌')).toBeTruthy();
    expect(screen.queryByText(/音軌標註/)).toBeNull();
    expect(setMidi.mock.calls.at(-1)?.[0]?.trackNames).toEqual(['Conductor', 'PIANO', 'MELODY']);
  });

  it.each([1, 3, 4])('preserves selected bars for a transcription reporting %i bars and supports undo', async bars => {
    const original = makeDemo(), transcription = makeDemo();
    transcription.notes = [{ ...transcription.notes[0], start: 0, end: 480 }];
    transcription.maxTick = bars * 1920;
    vi.spyOn(midiModule, 'makeDemo').mockReturnValue(original);
    vi.spyOn(musicService, 'transcribe').mockResolvedValue(transcription);
    const generate = vi.spyOn(musicService, 'generate').mockImplementation(async source => source);
    const setMidi = vi.spyOn(Player.prototype, 'setMidi');
    const { container } = render(<App />);
    fireEvent.click(screen.getByText(/試試範例樂曲/));
    const canvas = screen.getByLabelText('MIDI 鋼琴捲軸，拖曳小節標尺選取範圍');
    fireEvent.pointerDown(canvas, { clientX: 120, clientY: 10, pointerId: 1 });
    fireEvent.pointerMove(canvas, { clientX: 220, clientY: 10, pointerId: 1 });
    fireEvent.pointerUp(canvas, { pointerId: 1 });
    expect(screen.getByText('已選取第 2–3 小節 · 2 小節')).toBeTruthy();
    fireEvent.click(screen.getByText(/為這段加入哼唱/));
    const audioInput = container.querySelector('input[accept="audio/*"]') as HTMLInputElement;
    fireEvent.change(audioInput, { target: { files: [new File(['audio'], 'hum.wav', { type: 'audio/wav' })] } });
    await waitFor(() => expect((screen.getByRole('button', { name: /轉換成 MIDI/ }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole('button', { name: /轉換成 MIDI/ }));
    await waitFor(() => expect(screen.getByText('模擬轉譜')).toBeTruthy());
    fireEvent.click(screen.getByText(/使用這段旋律/));
    await waitFor(() => expect(screen.getByText('原始版本 · 8 小節')).toBeTruthy());
    const [sentSource, sentRange, sentHumming] = generate.mock.calls[0];
    expect(sentRange).toEqual({ start: 1, end: 3 });
    expect(sentSource.bars).toHaveLength(8);
    expect(sentHumming.maxTick).toBe(3840);
    expect(sentSource).toBe(original);
    expect(sentHumming.bars).toHaveLength(2);
    expect(original.bars).toHaveLength(8);
    expect(screen.getByText('編輯後版本 · 8 小節')).toBeTruthy();
    expect(setMidi).toHaveBeenLastCalledWith(original);
    fireEvent.click(screen.getByRole('button', { name: '編輯後版本' }));
    expect(setMidi).toHaveBeenLastCalledWith(sentSource, true);
    fireEvent.click(screen.getByRole('button', { name: '原始版本' }));
    expect(setMidi).toHaveBeenLastCalledWith(original, true);
    expect(screen.getByText(/8 小節 · 2 音軌/)).toBeTruthy();
    // Discard and retry preserve the source timeline.
    fireEvent.click(screen.getByText('放棄這次修改'));
    expect(screen.getByText(/8 小節 · 2 音軌/)).toBeTruthy();
    fireEvent.click(screen.getByText(/使用這段旋律/));
    await waitFor(() => expect(generate).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getByText('接受修改 ✓')).toBeTruthy());
    expect(generate.mock.calls[1][0].bars).toHaveLength(8);
    fireEvent.click(screen.getByText('接受修改 ✓'));
    expect(screen.getByText('已接受的編輯版本')).toBeTruthy();
    expect(screen.getByText(/8 小節 ·/)).toBeTruthy();
    fireEvent.click(screen.getByText('復原上次修改'));
    expect(screen.getByText(/8 小節 · 2 音軌/)).toBeTruthy();
  });

  it('rejects uploaded melody MIDI whose bar count differs from the selection', async () => {
    const bytes = midiModule.encodeMidi(makeDemo());
    const file = new File([bytes], 'wrong-length.mid');
    Object.defineProperty(file, 'arrayBuffer', { value: async () => bytes.buffer });
    const { container } = render(<App />);
    fireEvent.click(screen.getByText(/試試範例樂曲/));
    const canvas = screen.getByLabelText('MIDI 鋼琴捲軸，拖曳小節標尺選取範圍');
    fireEvent.pointerDown(canvas, { clientX: 120, clientY: 10, pointerId: 1 });
    fireEvent.pointerUp(canvas, { pointerId: 1 });
    fireEvent.click(screen.getByText(/為這段加入哼唱/));
    fireEvent.change(container.querySelectorAll('input[accept=".mid,.midi,audio/midi"]')[1], { target: { files: [file] } });
    await screen.findByText(/旋律 MIDI 必須與選取範圍相同，為 1 小節/);
    expect(screen.queryByText(/使用這段旋律/)).toBeNull();
  });

  it('previews and submits quantized transcription at source tempo while retaining silence', async () => {
    const source = makeDemo(), transcription = makeDemo();
    source.tempos = [{ tick: 0, us: 1000000 }];
    transcription.notes = [{ pitch: 60, start: 510, end: 990, velocity: 90, channel: 0, track: 0 }];
    transcription.maxTick = 1440;
    vi.spyOn(midiModule, 'makeDemo').mockReturnValue(source);
    vi.spyOn(musicService, 'transcribe').mockResolvedValue(transcription);
    const generate = vi.spyOn(musicService, 'generate').mockResolvedValue(source);
    const setMidi = vi.spyOn(Player.prototype, 'setMidi');
    const { container } = render(<App />);
    fireEvent.click(screen.getByText(/試試範例樂曲/));
    const canvas = screen.getByLabelText('MIDI 鋼琴捲軸，拖曳小節標尺選取範圍');
    fireEvent.pointerDown(canvas, { clientX: 120, clientY: 10, pointerId: 1 });
    fireEvent.pointerUp(canvas, { pointerId: 1 });
    fireEvent.click(screen.getByText(/為這段加入哼唱/));
    const audioInput = container.querySelector('input[accept="audio/*"]') as HTMLInputElement;
    fireEvent.change(audioInput, { target: { files: [new File(['audio'], 'hum.wav', { type: 'audio/wav' })] } });
    await waitFor(() => expect((screen.getByRole('button', { name: /轉換成 MIDI/ }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole('button', { name: /轉換成 MIDI/ }));
    await waitFor(() => expect(screen.getByText(/起始速度 60 BPM/)).toBeTruthy());
    fireEvent.click(screen.getByText(/使用這段旋律/));
    await waitFor(() => expect(generate).toHaveBeenCalledTimes(1));
    const processed = generate.mock.calls[0][2];
    expect(processed.tempos).toEqual([{ tick: 0, us: 1000000 }]);
    expect(processed.notes[0]).toMatchObject({ start: 240, end: 480 });
    expect(processed.maxTick).toBe(1920);
    expect(setMidi).toHaveBeenCalledWith(processed);
    expect(transcription.notes[0].start).toBe(510);
    expect(transcription.maxTick).toBe(1440);
  });
  it('sends the trimmed audio to transcription and clears stale MIDI when the trim changes', async () => {
    vi.spyOn(audioTrimModule, 'decodeForTrim').mockResolvedValue({
      sampleRate: 100, length: 400, duration: 4, numberOfChannels: 1,
      getChannelData: () => new Float32Array(400).fill(0.5),
    });
    const transcribe = vi.spyOn(musicService, 'transcribe').mockResolvedValue(makeDemo());
    const { container } = render(<App />);
    fireEvent.click(screen.getByText(/試試範例樂曲/));
    const canvas = screen.getByLabelText('MIDI 鋼琴捲軸，拖曳小節標尺選取範圍');
    fireEvent.pointerDown(canvas, { clientX: 120, clientY: 10, pointerId: 1 });
    fireEvent.pointerUp(canvas, { pointerId: 1 });
    fireEvent.click(screen.getByText(/為這段加入哼唱/));
    const file = new File(['original'], 'voice.wav', { type: 'audio/wav' });
    fireEvent.change(container.querySelector('input[accept="audio/*"]')!, { target: { files: [file] } });
    await screen.findByRole('spinbutton', { name: '裁切起點秒數' });
    fireEvent.change(screen.getByRole('spinbutton', { name: '裁切起點秒數' }), { target: { value: '1' } });
    fireEvent.click(screen.getByRole('button', { name: /轉換成 MIDI/ }));
    await screen.findByText('模擬轉譜');
    const submitted = transcribe.mock.calls[0][0];
    expect(submitted).not.toBe(file);
    expect(submitted.type).toBe('audio/wav');
    expect(submitted.size).toBe(444);
    fireEvent.change(screen.getByRole('spinbutton', { name: '裁切起點秒數' }), { target: { value: '0.5' } });
    expect(screen.queryByText('模擬轉譜')).toBeNull();
    expect(screen.queryByText(/使用這段旋律/)).toBeNull();
  });
  it('loads a demo, selects bars, previews a mock transcription and compares the result', async () => {
    const { container } = render(<App />);
    fireEvent.click(screen.getByText(/試試範例樂曲/));
    expect(screen.getByText(/Morning Sketch/)).toBeTruthy();
    const canvas = screen.getByLabelText('MIDI 鋼琴捲軸，拖曳小節標尺選取範圍');
    fireEvent.pointerDown(canvas, { clientX: 120, clientY: 10, pointerId: 1 });
    fireEvent.pointerMove(canvas, { clientX: 220, clientY: 10, pointerId: 1 });
    fireEvent.pointerUp(canvas, { pointerId: 1 });
    expect(screen.getByText(/已選取第/)).toBeTruthy();
    fireEvent.click(screen.getByText(/為這段加入哼唱/));
    const audioInput = container.querySelector('input[accept="audio/*"]') as HTMLInputElement;
    fireEvent.change(audioInput, { target: { files: [new File(['audio'], 'hum.wav', { type: 'audio/wav' })] } });
    await waitFor(() => expect((screen.getByRole('button', { name: /轉換成 MIDI/ }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole('button', { name: /轉換成 MIDI/ }));
    await waitFor(() => expect(screen.getByText('模擬轉譜')).toBeTruthy());
    fireEvent.click(screen.getByText(/使用這段旋律/));
    await waitFor(() => expect(screen.getByText('模擬編輯結果')).toBeTruthy());
    fireEvent.click(screen.getByText('接受修改 ✓'));
    expect(screen.getByText('已接受的編輯版本')).toBeTruthy();
    fireEvent.click(screen.getByText('復原上次修改'));
    expect(screen.getByText('復原後的版本')).toBeTruthy();
  });
});


describe('recording count-in', () => {
  let start: ReturnType<typeof vi.fn>, stopTrack: ReturnType<typeof vi.fn>, getUserMedia: ReturnType<typeof vi.fn>;
  let media: MediaStream;
  let clickStart: ReturnType<typeof vi.fn>, closeAudio: ReturnType<typeof vi.fn>;
  beforeEach(() => {
    vi.useFakeTimers();
    start = vi.fn(); stopTrack = vi.fn();
    clickStart = vi.fn(); closeAudio = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, arrayBuffer: async () => new ArrayBuffer(0) }));
    vi.stubGlobal('AudioContext', class {
      state = 'running'; destination = {};
      get currentTime() { return performance.now() / 1000; }
      resume = vi.fn().mockResolvedValue(undefined);
      decodeAudioData = vi.fn().mockResolvedValue({});
      close = closeAudio;
      createBufferSource() { return { connect: vi.fn(), disconnect: vi.fn(), start: clickStart, stop: vi.fn() }; }
    });
    media = { getTracks: () => [{ stop: stopTrack }] } as unknown as MediaStream;
    getUserMedia = vi.fn().mockResolvedValue(media);
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } });
    vi.stubGlobal('MediaRecorder', class {
      state = 'inactive'; mimeType = 'audio/webm';
      ondataavailable?: (event: { data: Blob }) => void;
      onstop?: () => void;
      start() { this.state = 'recording'; start(); }
      stop() { this.state = 'inactive'; this.ondataavailable?.({ data: new Blob(['voice']) }); this.onstop?.(); }
    });
  });
  function openRecorder() {
    const view = render(<App />);
    fireEvent.click(screen.getByText(/試試範例樂曲/));
    const canvas = screen.getByLabelText('MIDI 鋼琴捲軸，拖曳小節標尺選取範圍');
    fireEvent.pointerDown(canvas, { clientX: 120, clientY: 10, pointerId: 1 });
    fireEvent.pointerUp(canvas, { pointerId: 1 });
    fireEvent.click(screen.getByText(/為這段加入哼唱/));
    return view;
  }
  async function begin() {
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /開始錄音/ })); });
  }
  it.each([500000, 1000000])('waits four full beats at tempo %i before recording', async us => {
    const midi = makeDemo();
    // The tempo at the selected bar takes precedence over the initial tempo.
    midi.tempos = [{ tick: 0, us: 750000 }, { tick: 1, us }];
    vi.spyOn(midiModule, 'makeDemo').mockReturnValue(midi);
    openRecorder(); await begin();
    for (const value of [4, 3, 2, 1]) {
      expect(screen.getByText(`準備錄音：${value}`)).toBeTruthy();
      expect(start).not.toHaveBeenCalled();
      act(() => vi.advanceTimersByTime(us / 1000 - 1));
      expect(start).not.toHaveBeenCalled();
      act(() => vi.advanceTimersByTime(1));
    }
    expect(start).toHaveBeenCalledTimes(1);
    expect(screen.getByText('錄音中 0:00')).toBeTruthy();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /停止錄音/ })); });
    expect(screen.getByText('你的錄音')).toBeTruthy();
    expect(stopTrack).toHaveBeenCalled();
  });
  it('plays audible beats through countdown and recording, including source tempo changes', async () => {
    const midi = makeDemo();
    midi.tempos = [{ tick: 0, us: 500000 }, { tick: 2400, us: 1000000 }];
    vi.spyOn(midiModule, 'makeDemo').mockReturnValue(midi);
    openRecorder(); await begin();
    expect(screen.getByRole('img', { name: '倒數節拍：第 1 / 4 拍，120 BPM' })).toBeTruthy();
    act(() => vi.advanceTimersByTime(1500));
    expect(screen.getByRole('img', { name: '倒數節拍：第 4 / 4 拍，120 BPM' })).toBeTruthy();
    act(() => vi.advanceTimersByTime(500));
    expect(screen.getByRole('img', { name: '錄音節拍：第 1 / 4 拍，120 BPM' })).toBeTruthy();
    act(() => vi.advanceTimersByTime(500));
    expect(screen.getByRole('img', { name: '錄音節拍：第 2 / 4 拍，60 BPM' })).toBeTruthy();
    act(() => vi.advanceTimersByTime(1000));
    expect(screen.getByRole('img', { name: '錄音節拍：第 3 / 4 拍，60 BPM' })).toBeTruthy();
    expect(clickStart.mock.calls.map(call => call[0])).toEqual([0, 0.5, 1, 1.5, 2, 2.5, 3.5]);
    expect(start).toHaveBeenCalledTimes(1);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /停止錄音/ })); });
    expect(screen.queryByRole('img', { name: /錄音節拍/ })).toBeNull();
    expect(screen.getByText('你的錄音')).toBeTruthy();
    expect(closeAudio).toHaveBeenCalledTimes(1);
    const clicks = clickStart.mock.calls.length;
    act(() => vi.advanceTimersByTime(5000));
    expect(clickStart).toHaveBeenCalledTimes(clicks);
    expect(vi.getTimerCount()).toBe(0);
  });
  it('cleans up visual beats and microphone when unmounted during recording', async () => {
    const view = openRecorder(); await begin();
    act(() => vi.advanceTimersByTime(2000));
    expect(screen.getByRole('img', { name: /錄音節拍/ })).toBeTruthy();
    view.unmount();
    expect(stopTrack).toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });
  it('cancels without starting and allows a fresh countdown', async () => {
    openRecorder(); await begin();
    act(() => vi.advanceTimersByTime(500));
    fireEvent.click(screen.getByRole('button', { name: '取消倒數' }));
    act(() => vi.advanceTimersByTime(5000));
    expect(start).not.toHaveBeenCalled();
    expect(stopTrack).toHaveBeenCalled();
    await begin();
    expect(screen.getByText('準備錄音：4')).toBeTruthy();
  });
  it('releases a microphone granted after cancellation', async () => {
    let grant!: (stream: MediaStream) => void;
    getUserMedia.mockReturnValue(new Promise<MediaStream>(resolve => { grant = resolve; }));
    openRecorder(); await begin();
    expect(screen.getByText('準備麥克風…')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '取消倒數' }));
    await act(async () => { grant(media); });
    act(() => vi.advanceTimersByTime(5000));
    expect(start).not.toHaveBeenCalled();
    expect(stopTrack).toHaveBeenCalled();
  });
  it('cleans up a countdown when unmounted', async () => {
    const view = openRecorder(); await begin(); view.unmount();
    act(() => vi.advanceTimersByTime(5000));
    expect(start).not.toHaveBeenCalled();
    expect(stopTrack).toHaveBeenCalled();
  });
  it('follows a time-signature change while scheduling recording clicks', async () => {
    const midi = makeDemo();
    midi.signatures = [{ tick: 0, numerator: 4, denominator: 4 }, { tick: 2400, numerator: 6, denominator: 8 }];
    vi.spyOn(midiModule, 'makeDemo').mockReturnValue(midi);
    openRecorder(); await begin();
    act(() => vi.advanceTimersByTime(3000));
    expect(clickStart.mock.calls.map(call => call[0])).toEqual([0, 0.5, 1, 1.5, 2, 2.5, 2.75, 3]);
    expect(screen.getByRole('img', { name: '錄音節拍：第 3 / 6 拍，120 BPM' })).toBeTruthy();
  });
  it('releases audio when cancelled while loading the click', async () => {
    let finish!: (response: Response) => void;
    vi.mocked(fetch).mockReturnValue(new Promise(resolve => { finish = resolve; }));
    openRecorder(); await begin();
    fireEvent.click(screen.getByRole('button', { name: '取消倒數' }));
    await act(async () => { finish({ ok: true, arrayBuffer: async () => new ArrayBuffer(0) } as Response); });
    expect(closeAudio).toHaveBeenCalledTimes(1);
    expect(getUserMedia).not.toHaveBeenCalled();
    expect(clickStart).not.toHaveBeenCalled();
    expect(start).not.toHaveBeenCalled();
  });
  it('releases audio and shows an error if the click cannot load', async () => {
    vi.mocked(fetch).mockResolvedValue({ ok: false } as Response);
    openRecorder(); await begin();
    expect(screen.getByText(/無法啟動錄音或節拍聲/)).toBeTruthy();
    expect(screen.getByRole('button', { name: /開始錄音/ })).toBeTruthy();
    expect(closeAudio).toHaveBeenCalledTimes(1);
    expect(getUserMedia).not.toHaveBeenCalled();
    expect(start).not.toHaveBeenCalled();
  });
  it('resets preparation when microphone permission is denied', async () => {
    getUserMedia.mockRejectedValue(new Error('denied'));
    openRecorder(); await begin();
    expect(screen.getByText(/無法啟動錄音或節拍聲/)).toBeTruthy();
    expect(screen.getByRole('button', { name: /開始錄音/ })).toBeTruthy();
    expect(start).not.toHaveBeenCalled();
  });
});
