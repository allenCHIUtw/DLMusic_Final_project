// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import AudioTrim from './AudioTrim.tsx';
import * as audioTrim from './audioTrim';

const buffer = (duration = 4): audioTrim.DecodedAudio => ({ sampleRate: 100, length: duration * 100, numberOfChannels: 1, duration, getChannelData: () => new Float32Array(duration * 100).fill(0.5) });
beforeEach(() => {
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:preview'), revokeObjectURL: vi.fn() }));
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });
function setup(targetDuration = 2) {
  const props = { audio: new Blob(['original']), targetDuration, name: 'voice.webm', disabled: false, transcribing: false, onChange: vi.fn(), onTranscribe: vi.fn() };
  return { ...render(<AudioTrim {...props}/>), ...props };
}
const ready = () => screen.findByRole('spinbutton', { name: '裁切起點秒數' });
const submit = () => screen.getByRole('button', { name: /轉換成 MIDI/ }) as HTMLButtonElement;

describe('fixed-duration audio trimming', () => {
  it('locks the end to the target duration and previews the exact WAV submitted', async () => {
    vi.spyOn(audioTrim, 'decodeForTrim').mockResolvedValue(buffer());
    const { onChange, onTranscribe } = setup(); await ready();
    expect((screen.getByLabelText('裁切終點秒數') as HTMLInputElement).disabled).toBe(true);
    fireEvent.change(screen.getByLabelText('裁切起點秒數'), { target: { value: '1' } });
    expect(screen.getByText(/保留 1.00–3.00 秒，共 2.00 秒/)).toBeTruthy();
    const preview = vi.mocked(URL.createObjectURL).mock.calls.at(-1)?.[0] as Blob;
    expect(preview.type).toBe('audio/wav'); expect(preview.size).toBe(444);
    fireEvent.click(submit()); expect(onTranscribe).toHaveBeenLastCalledWith(preview);
    expect(onChange).toHaveBeenCalledOnce();
    fireEvent.change(screen.getByLabelText('裁切起點秒數'), { target: { value: '3.5' } });
    expect(screen.getByText(/保留 3.50–5.50 秒，共 2.00 秒/)).toBeTruthy();
    fireEvent.click(screen.getByText('重設裁切起點'));
    expect(screen.getByText(/保留 0.00–2.00 秒，共 2.00 秒/)).toBeTruthy();
  });
  it('downloads the complete recording and the fixed crop', async () => {
    vi.spyOn(audioTrim, 'decodeForTrim').mockResolvedValue(buffer());
    const filenames: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) { filenames.push(this.download); });
    setup(); await ready();
    fireEvent.click(screen.getByRole('button', { name: /下載完整 WAV/ }));
    expect((vi.mocked(URL.createObjectURL).mock.calls.at(-1)?.[0] as Blob).size).toBe(844);
    fireEvent.click(screen.getByRole('button', { name: /下載裁切 WAV/ }));
    expect((vi.mocked(URL.createObjectURL).mock.calls.at(-1)?.[0] as Blob).size).toBe(444);
    expect(filenames).toEqual(['voice.wav', 'voice-trimmed.wav']);
  });
  it('pads short audio and blocks decode failures, busy controls and targets above the API limit', async () => {
    vi.spyOn(audioTrim, 'decodeForTrim').mockResolvedValueOnce(buffer(0.5)).mockRejectedValueOnce(new Error()).mockResolvedValue(buffer(70));
    const { rerender, ...props } = setup(); await ready();
    expect(submit().disabled).toBe(false); expect(screen.getByText(/將自動補上 1.50 秒靜音/)).toBeTruthy();
    rerender(<AudioTrim {...props} audio={new Blob(['invalid'])}/>);
    await screen.findByText(/無法在瀏覽器讀取/); expect(submit().disabled).toBe(true);
    rerender(<AudioTrim {...props} audio={new Blob(['long'])} targetDuration={61}/>);
    await ready(); expect(submit().disabled).toBe(true); expect(screen.getByText(/超過轉譜上限/)).toBeTruthy();
    rerender(<AudioTrim {...props} audio={new Blob(['busy'])} disabled/>);
    await ready(); expect(submit().disabled).toBe(true);
  });
  it('allows audio exactly as long as the target', async () => {
    vi.spyOn(audioTrim, 'decodeForTrim').mockResolvedValue(buffer(2));
    const { onTranscribe } = setup(); await ready();
    expect(submit().disabled).toBe(false); fireEvent.click(submit());
    expect(onTranscribe.mock.calls[0][0].size).toBe(444);
  });
  it('keeps the original waveform duration and pads only the crop overhang', async () => {
    vi.spyOn(audioTrim, 'decodeForTrim').mockResolvedValue(buffer(2));
    const { onTranscribe } = setup(); await ready();
    expect((screen.getByLabelText('裁切起點秒數') as HTMLInputElement).max).toBe('1.99');
    fireEvent.change(screen.getByLabelText('裁切起點秒數'), { target: { value: '1.5' } });
    expect(screen.getByText(/保留 1.50–3.50 秒，共 2.00 秒/)).toBeTruthy();
    expect(screen.getByText(/將自動補上 1.50 秒靜音/)).toBeTruthy();
    const preview = vi.mocked(URL.createObjectURL).mock.calls.at(-1)?.[0];
    fireEvent.click(submit());
    expect(onTranscribe).toHaveBeenLastCalledWith(preview);
    expect(onTranscribe.mock.calls[0][0].size).toBe(444);
  });
  it('discards stale decodes when replacing files', async () => {
    let finish!: (value: audioTrim.DecodedAudio) => void;
    vi.spyOn(audioTrim, 'decodeForTrim').mockReturnValueOnce(new Promise(resolve => { finish = resolve; })).mockResolvedValueOnce(buffer(0.5));
    const { rerender, ...props } = setup();
    rerender(<AudioTrim {...props} audio={new Blob(['replacement'])}/>); await ready();
    await act(async () => finish(buffer(20)));
    expect(submit().disabled).toBe(false);
    expect((screen.getByLabelText('裁切起點秒數') as HTMLInputElement).max).toBe('0.49');
    expect(screen.getByText(/將自動補上 1.50 秒靜音/)).toBeTruthy();
  });
});
