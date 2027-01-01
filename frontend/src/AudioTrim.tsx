import { useEffect, useMemo, useRef, useState } from 'react';
import { decodeForTrim, trimToWav, waveformPeaks, type DecodedAudio } from './audioTrim';

interface Props {
  audio: Blob;
  targetDuration: number;
  name: string;
  disabled: boolean;
  transcribing: boolean;
  onChange: () => void;
  onTranscribe: (audio: Blob) => void;
}

export default function AudioTrim({ audio, targetDuration, name, disabled, transcribing, onChange, onTranscribe }: Props) {
  const [decoded, setDecoded] = useState<{ source: Blob; buffer: DecodedAudio } | null>(null);
  const [failed, setFailed] = useState<Blob | null>(null);
  const [start, setStart] = useState(0);
  const [error, setError] = useState('');
  const [previewUrl, setPreviewUrl] = useState('');
  const player = useRef<HTMLAudioElement>(null);
  useEffect(() => {
    let cancelled = false;
    setDecoded(null); setFailed(null); setError(''); setStart(0);
    void decodeForTrim(audio).then(buffer => {
      if (cancelled) return;
      if (!buffer.length || !Number.isFinite(buffer.duration) || buffer.duration <= 0) throw new Error('empty audio');
      setStart(0); setDecoded({ source: audio, buffer });
    }).catch(() => { if (!cancelled) setFailed(audio); });
    return () => { cancelled = true; };
  }, [audio, targetDuration]);
  const buffer = decoded?.source === audio ? decoded.buffer : null;
  const end = start + targetDuration;
  const padding = buffer ? Math.max(0, end - buffer.duration) : 0;
  const maxStart = buffer ? Math.max(0, (buffer.length - 1) / buffer.sampleRate) : 0;
  const peaks = useMemo(() => buffer ? waveformPeaks(buffer) : [], [buffer]);
  const trimmed = !!buffer && (start > 0 || end !== buffer.duration);
  const selection = useMemo(() => buffer && targetDuration > 0 && targetDuration <= 60 ? trimToWav(buffer, start, end, { padEnd: true }) : audio, [audio, buffer, targetDuration, start, end]);
  useEffect(() => {
    player.current?.pause();
    const url = URL.createObjectURL(selection);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selection]);
  // Keep native controls on the exact bytes that will be submitted, including after trimming.
  const change = (nextStart: number) => {
    if (disabled || !buffer || !Number.isFinite(nextStart)) return;
    const clamped = Math.max(0, Math.min(maxStart, nextStart));
    if (clamped === start) return;
    player.current?.pause();
    setStart(clamped); setError(''); onChange();
  };
  const downloadWav = (full: boolean) => {
    if (disabled || !buffer) return;
    let url: string | undefined;
    const link = document.createElement('a');
    try {
      const wav = full ? trimToWav(buffer, 0, buffer.duration)
        : trimToWav(buffer, start, end, { padEnd: true });
      url = URL.createObjectURL(wav);
      link.href = url;
      const basename = name.replace(/\.[^.]+$/, '') || 'humming';
      link.download = `${basename}${full ? '' : '-trimmed'}.wav`;
      document.body.appendChild(link);
      link.click();
      setError('');
    } catch {
      setError('無法下載 WAV 音訊，請再試一次。');
    } finally {
      link.remove();
      if (url) { const downloadUrl = url; setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000); }
    }
  };
  const loading = !buffer && failed !== audio;
  const tooLong = !!buffer && targetDuration > 60;
  const tooLarge = selection.size > 25 * 1024 * 1024;
  const firstPercent = buffer ? start / buffer.duration * 100 : 0;
  const endPercent = buffer ? Math.min(end, buffer.duration) / buffer.duration * 100 : 100;
  return <section className="audio-trim" aria-label="轉譜前裁切音訊">
    <div className="audio-trim-heading"><div><strong>{name}</strong><p>依原曲速度固定保留 {targetDuration.toFixed(2)} 秒；調整起點以避開錄音前的空白，再試聽。窗口超出音檔尾端時，轉譜前會自動補足靜音。</p></div>
      {buffer && <button className="button ghost small" disabled={disabled || start === 0} onClick={() => change(0)}>重設裁切起點</button>}
    </div>
    {loading && <p role="status">正在讀取音訊與波形…</p>}
    {failed === audio && <p role="status">無法在瀏覽器讀取這個音訊的波形。請換一個 WAV 檔案或重新錄音，以便裁切指定長度後轉譜。</p>}
    {buffer && <>
      <svg className="audio-waveform" viewBox="0 0 600 100" preserveAspectRatio="none" role="img" aria-label="音訊波形，淺色區域將被裁掉">
        <rect width="600" height="100" fill="#eef3e6"/>
        {peaks.map((peak, index) => <line key={index} x1={(index + 0.5) / peaks.length * 600} x2={(index + 0.5) / peaks.length * 600} y1={50 - Math.max(1, peak * 44)} y2={50 + Math.max(1, peak * 44)} stroke="#557650" strokeWidth="2"/>)}
        <rect width={firstPercent * 6} height="100" fill="#fafbf8" opacity=".8"/>
        <rect x={endPercent * 6} width={(100 - endPercent) * 6} height="100" fill="#fafbf8" opacity=".8"/>
        <line x1={firstPercent * 6} x2={firstPercent * 6} y1="0" y2="100" stroke="#c67852" strokeWidth="3"/>
        <line x1={endPercent * 6} x2={endPercent * 6} y1="0" y2="100" stroke="#c67852" strokeWidth="3"/>
      </svg>
      <div className="audio-trim-inputs">
        <div><label>起點（秒）<input aria-label="裁切起點秒數" type="number" min="0" max={maxStart} step="0.01" value={Number(start.toFixed(3))} disabled={disabled} onChange={e => { if (e.target.value !== '') change(Number(e.target.value)); }}/></label>
          <input aria-label="拖曳裁切起點" type="range" min="0" max={maxStart} step="any" value={start} disabled={disabled} onChange={e => change(Number(e.target.value))}/></div>
        <div><label>終點（秒）<input aria-label="裁切終點秒數" type="number" value={Number(end.toFixed(3))} readOnly disabled/></label></div>
      </div>
      <p className="audio-trim-summary">保留 {start.toFixed(2)}–{end.toFixed(2)} 秒，共 {(end - start).toFixed(2)} 秒；轉譜將從裁切起點開始，長度固定。</p>
      {padding > 0 && <p role="status">窗口超出音檔尾端，將自動補上 {padding.toFixed(2)} 秒靜音。</p>}
      {tooLong && <p role="alert">選取片段超過轉譜上限 60 秒，請減少選取小節數。</p>}
    </>}
    {tooLarge && <p role="alert">裁切後的音訊仍超過 25 MB，請減少選取小節數或改用較小的音訊檔案。</p>}
    <div className="audio-trim-actions"><audio ref={player} src={previewUrl || undefined} controls aria-label="試聽轉譜範圍"/><button className="button primary" disabled={disabled || loading || !buffer || tooLong || tooLarge} onClick={() => {
      try { player.current?.pause(); onTranscribe(selection); } catch { setError('無法準備裁切音訊，請調整範圍後重試。'); }
    }}>{transcribing ? '轉換中…' : '轉換成 MIDI →'}</button></div>
    <div className="actions">
      <button className="button outline small" disabled={disabled || !buffer} onClick={() => downloadWav(true)}>下載完整 WAV ↓</button>
      {trimmed && <button className="button outline small" disabled={disabled || !buffer} onClick={() => downloadWav(false)}>下載裁切 WAV ↓</button>}
    </div>
    {error && <p role="alert">{error}</p>}
  </section>;
}
