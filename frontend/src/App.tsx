import { assignMidiRoles } from './midiRoles';
import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import { encodeMidi, makeDemo, parseMidi, tickToSeconds } from './midi.js';
import { Player } from './player.js';
import PianoRoll from './PianoRoll';
import ChordTrack from './ChordTrack.tsx';
import AudioTrim from './AudioTrim.tsx';
import { RecordingMetronome } from './metronome';
import { visualBeatAt, type VisualBeat } from './visualBeat';
import { applySourceTempo, quantizeHummingMidi, fitHummingToSelection, selectionDuration } from './hummingTiming';
import { musicService, transcriptionMode, generationMode } from './services';
import { analyzeChords } from './chordAnalyzer';
import type { BarRange, ChordAnalysis, ChordQuality, KeyEstimate, Midi } from './types';

const time = (s: number) => `${Math.floor(Math.max(0, s) / 60)}:${String(Math.floor(Math.max(0, s)) % 60).padStart(2, '0')}`;
type Snapshot = { tick: number; playing: boolean; loading: boolean; error?: string | null };
function usePlayer() {
  const [snapshot, setSnapshot] = useState<Snapshot>({ tick: 0, playing: false, loading: false });
  const player = useMemo(() => new Player(p => setSnapshot({ tick: p.tick, playing: p.playing, loading: p.loading, error: p.error })), []);
  useEffect(() => () => player.pause(), [player]);
  return { player, ...snapshot };
}
type PlayerState = ReturnType<typeof usePlayer>;
function Transport({ state, onPlay }: { state: PlayerState; onPlay: () => void }) {
  const { player, tick, playing, loading, error } = state;
  return <div className="transport"><button className="play" aria-label={playing || loading ? '暫停' : '播放'} onClick={onPlay}>{loading ? '…' : playing ? '❚❚' : '▶'}</button>{loading && <span>載入音源中…</span>}{error && <span role="alert">播放失敗：{error}</span>}<button aria-label="回到開頭" onClick={() => player.seek(0)}>↤</button><span className="time">{player.midi ? `${time(tickToSeconds(player.midi, tick))} / ${time(tickToSeconds(player.midi, player.midi.maxTick))}` : '0:00 / 0:00'}</span><span className="spacer"/><label>音量 <input type="range" min="0" max="1" step="0.05" defaultValue="0.55" aria-label="音量" onChange={e => player.setVolume(Number(e.target.value))}/></label></div>;
}
function Heading({ kicker, title, description, side }: { kicker: string; title: string; description: string; side?: React.ReactNode }) {
  return <div className="section-heading compact"><div><div className="section-kicker">{kicker}</div><h2>{title} <span>✳</span></h2><p>{description}</p></div>{side}</div>;
}


function BeatIndicator({ beat, total, bpm, pulseKey, progress, countdown = false }: VisualBeat & { countdown?: boolean }) {
  return <div className="visual-metronome" role="img" aria-label={`${countdown ? '倒數' : '錄音'}節拍：第 ${beat} / ${total} 拍，${bpm} BPM`}>
    <div className="beat-heading"><span>{countdown ? '準備開始' : '跟著拍點哼唱'}</span><span>{bpm} BPM</span></div>
    <div className="beat-dots" aria-hidden="true">{Array.from({ length: total }, (_, index) => <span key={index} className={`beat-dot${index + 1 === beat ? ' active' : ''}${index === 0 ? ' downbeat' : ''}`}>{index + 1}</span>)}</div>
    <div className="beat-readout" aria-hidden="true"><strong key={pulseKey} className="beat-pulse">{beat}</strong><span>第 {beat} / {total} 拍</span></div>
    {!countdown && <div className="beat-progress" aria-hidden="true"><span style={{ width: `${progress * 100}%` }}/></div>}
  </div>;
}

export default function App() {
  const sourcePlayer = usePlayer(), humPlayer = usePlayer(), resultPlayer = usePlayer();
  const [source, setSource] = useState<Midi | null>(null), [name, setName] = useState('');
  const [range, setRange] = useState<BarRange | null>(null), [hum, setHum] = useState<Midi | null>(null), [edited, setEdited] = useState<Midi | null>(null), [undo, setUndo] = useState<Midi | null>(null);
  const [chords, setChords] = useState<ChordAnalysis | null>(null);
  const [editedBeats, setEditedBeats] = useState<Set<number>>(() => new Set());
  const [keyEdited, setKeyEdited] = useState(false);
  const [sourceScrollLeft, setSourceScrollLeft] = useState(0);
  const [audio, setAudio] = useState<Blob | null>(null), [audioName, setAudioName] = useState('');
  const [comparison, setComparison] = useState<{ source: Midi; range: BarRange } | null>(null);
  const [humOrigin, setHumOrigin] = useState('');
  const [hummingOpen, setHummingOpen] = useState(false), [version, setVersion] = useState<'original' | 'edited'>('original'), [busy, setBusy] = useState(''), [notice, setNotice] = useState(''), [preparing, setPreparing] = useState(false), [countdown, setCountdown] = useState<number | null>(null), [recording, setRecording] = useState(false), [recordTime, setRecordTime] = useState(0), [scrollLeft, setScrollLeft] = useState(0);
  const input = useRef<HTMLInputElement>(null), recorder = useRef<MediaRecorder | null>(null), stream = useRef<MediaStream | null>(null), timer = useRef<ReturnType<typeof setInterval> | null>(null), revision = useRef(0), mounted = useRef(true);
  const recordingAttempt = useRef(0), preparingRef = useRef(false);
  const [visualBeat, setVisualBeat] = useState<VisualBeat | null>(null);
  const metronome = useRef<RecordingMetronome | null>(null);
  const stopMetronome = () => { metronome.current?.stop(); metronome.current = null; };
  const countTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const clearCountIn = () => {
    if (countTimer.current !== null) clearTimeout(countTimer.current);
    countTimer.current = null;
  };
  const cancelRecording = () => {
    recordingAttempt.current++;
    preparingRef.current = false;
    clearCountIn();
    stopMetronome();
    if (timer.current) clearInterval(timer.current);
    if (recorder.current?.state === 'recording') recorder.current.stop();
    stream.current?.getTracks().forEach(t => t.stop());
    stream.current = null;
    setPreparing(false); setCountdown(null); setRecording(false); setVisualBeat(null);
  };
  const countTick = source?.bars[range?.start ?? 0]?.start ?? 0;
  const countTempo = source?.tempos.filter(tempo => tempo.tick <= countTick).at(-1)?.us ?? 500000;
  const targetDuration = source && range ? selectionDuration(source, range) : 0;
  const comparisonRange = comparison?.range ?? range;
  const sourceTrackCount = useMemo(() => new Set(source?.notes.map(note => note.track)).size, [source]);
  const pairNotes = useMemo(() => source && edited ? [...source.notes, ...edited.notes] : undefined, [source, edited]);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; revision.current++; recordingAttempt.current++; clearCountIn(); stopMetronome(); if (timer.current) clearInterval(timer.current); if (recorder.current?.state === 'recording') recorder.current.stop(); stream.current?.getTracks().forEach(t => t.stop()); }; }, []);
  useEffect(() => { if (!notice) return; const id = setTimeout(() => setNotice(''), 5000); return () => clearTimeout(id); }, [notice]);
  const stopAll = (except?: Player) => { for (const p of [sourcePlayer.player, humPlayer.player, resultPlayer.player]) if (p !== except) p.pause(); };
  const toggle = (player: Player) => { if (player.playing || player.loading) player.pause(); else { stopAll(player); player.play().catch(error => setNotice(`無法啟動音訊播放：${error instanceof Error ? error.message : '請檢查瀏覽器音訊設定。'}`)); } };
  const invalidate = () => { revision.current++; cancelRecording(); setHum(null); setEdited(null); setComparison(null); setHummingOpen(false); humPlayer.player.pause(); resultPlayer.player.pause(); };
  const load = (midi: Midi, filename: string) => { stopAll(); invalidate(); setSource(midi); setChords(analyzeChords(midi)); setEditedBeats(new Set()); setKeyEdited(false); setSourceScrollLeft(0); setName(filename); setRange(null); setUndo(null); setAudio(null); sourcePlayer.player.setMidi(midi); };
  const changeChord = (beat: number, next: { root: number; quality: ChordQuality }) => {
    setChords(prev => prev ? { ...prev, chords: prev.chords.map(c => c.beat === beat ? { ...c, ...next } : c) } : prev);
    setEditedBeats(prev => { const copy = new Set(prev); copy.add(beat); return copy; });
  };
  const changeKey = (nextKey: KeyEstimate) => {
    setChords(prev => prev ? { ...prev, key: nextKey } : prev);
    setKeyEdited(true);
  };
  const resetChords = () => {
    if (!source) return;
    setChords(analyzeChords(source));
    setEditedBeats(new Set());
    setKeyEdited(false);
  };
  const upload = async (file?: File) => { if (!file) return; if (!/\.(mid|midi)$/i.test(file.name)) return setNotice('請選擇 .mid 或 .midi 檔案。'); if (file.size > 10 * 1024 * 1024) return setNotice('MIDI 檔案不能超過 10 MB。'); try { load(assignMidiRoles(parseMidi(await file.arrayBuffer())), file.name); } catch (error) { setNotice(`無法讀取 MIDI：${error instanceof Error ? error.message : '檔案格式錯誤'}`); } };
  const setInputAudio = (blob: Blob, filename: string) => { cancelRecording(); revision.current++; humPlayer.player.pause(); resultPlayer.player.pause(); setAudio(blob); setAudioName(filename); setHum(null); setEdited(null); setComparison(null); };
  const uploadAudio = (e: ChangeEvent<HTMLInputElement>) => { const file = e.target.files?.[0]; if (file) { if (file.size > 25 * 1024 * 1024) setNotice('音訊檔案不能超過 25 MB。'); else setInputAudio(file, file.name); } e.target.value = ''; };
  const record = async () => {
    if (preparingRef.current) { cancelRecording(); return; }
    if (recorder.current?.state === 'recording') { clearCountIn(); stopMetronome(); recorder.current.stop(); return; }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) { setNotice('目前瀏覽器無法錄音，請改用音訊上傳，或使用 localhost / HTTPS。'); return; }
    const attempt = ++recordingAttempt.current, recordingRevision = revision.current;
    const isCurrent = () => mounted.current && attempt === recordingAttempt.current && recordingRevision === revision.current;
    preparingRef.current = true; setPreparing(true); setRecordTime(0); stopAll();
    try {
      const guide = new RecordingMetronome();
      metronome.current = guide;
      await guide.prepare();
      if (!isCurrent()) return;
      const media = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      if (!isCurrent()) { media.getTracks().forEach(t => t.stop()); return; }
      stream.current = media;
      setNotice('');
      const r = new MediaRecorder(media), chunks: Blob[] = []; recorder.current = r;
      r.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      r.onstop = () => {
        media.getTracks().forEach(t => t.stop());
        if (!isCurrent()) return;
        if (timer.current) clearInterval(timer.current);
        clearCountIn();
        stopMetronome();
        setRecording(false); setVisualBeat(null);
        if (chunks.length) setInputAudio(new Blob(chunks, { type: r.mimeType }), '你的錄音');
      };
      const beatMs = countTempo / 1000;
      const startRecording = () => {
        if (!isCurrent() || !preparingRef.current) return;
        if (countTimer.current !== null) clearTimeout(countTimer.current);
        countTimer.current = null;
        r.start();
        if (source) guide.startRecording(source, countTick);
        preparingRef.current = false;
        setPreparing(false); setCountdown(null); setRecording(true);
        const recordingStarted = performance.now();
        const updateBeat = () => {
          if (!isCurrent()) return;
          const elapsed = (performance.now() - recordingStarted) / 1000;
          setRecordTime(elapsed);
          if (source) setVisualBeat(visualBeatAt(source, countTick, elapsed));
        };
        updateBeat();
        timer.current = setInterval(updateBeat, 25);
      };
      guide.countIn(beatMs / 1000);
      const started = performance.now();
      const updateCountdown = () => {
        if (!isCurrent() || !preparingRef.current) return;
        const elapsed = performance.now() - started;
        if (elapsed >= 4 * beatMs) { startRecording(); return; }
        setCountdown(4 - Math.floor(elapsed / beatMs));
        countTimer.current = setTimeout(() => {
          try { updateCountdown(); } catch { fail(); }
        }, Math.min(25, 4 * beatMs - elapsed));
      };
      updateCountdown();
    } catch { fail(); }
    function fail() {
      if (!isCurrent()) return;
      cancelRecording();
      setNotice('無法啟動錄音或節拍聲，請確認麥克風權限與瀏覽器音訊設定，或改用音訊上傳。');
    }
  };
  const transcribe = async (inputAudio: Blob) => { if (!source || !range) return; const current = revision.current; setBusy('transcribe'); try { const transcription = await musicService.transcribe(inputAudio); if (current !== revision.current) return; const result = fitHummingToSelection(quantizeHummingMidi(applySourceTempo(transcription, source, range)), source, range); setHumOrigin(transcriptionMode === 'remote' ? (result.transcriptionModel === 'cqt_1d' ? 'CQT-1D 實驗模型' : 'Dynamic HumTrans') : '模擬轉譜'); setHum(result); humPlayer.player.setMidi(result); } catch (error) { if (current === revision.current) setNotice(error instanceof Error ? error.message : '轉譜失敗，請再試一次。'); } finally { if (mounted.current) setBusy(''); } };
  const uploadHumMidi = async (file?: File) => { if (!file || !source || !range) return; if (!/\.(mid|midi)$/i.test(file.name) || file.size > 10 * 1024 * 1024) { setNotice('請選擇小於 10 MB 的 MIDI 檔案。'); return; } cancelRecording(); const current = ++revision.current; try { const midi = assignMidiRoles(parseMidi(await file.arrayBuffer())); if (current !== revision.current) return; if (midi.bars.length !== range.end - range.start) throw new Error(`旋律 MIDI 必須與選取範圍相同，為 ${range.end - range.start} 小節。`); const fitted = fitHummingToSelection(midi, source, range); stopAll(); setAudio(null); setEdited(null); setComparison(null); setHumOrigin('上傳的 MIDI'); setHum(fitted); humPlayer.player.setMidi(fitted); } catch (error) { if (current === revision.current) setNotice(`無法讀取旋律 MIDI：${error instanceof Error ? error.message : '檔案格式錯誤'}`); } };
  const generate = async () => { if (!source || !range || !hum) return; const current = revision.current; setBusy('generate'); try { if (hum.bars.length !== range.end - range.start) throw new Error('哼唱小節數必須等於選取小節數。'); const result = await musicService.generate(source, range, hum, chords ?? undefined); if (current !== revision.current) return; setComparison({ source, range }); setEdited(result); setVersion('original'); resultPlayer.player.setMidi(source); } catch (error) { if (current === revision.current) setNotice(error instanceof Error ? error.message : '產生結果失敗，請再試一次。'); } finally { if (mounted.current) setBusy(''); } };
  const selectRange = (next: BarRange) => { if (range?.start === next.start && range.end === next.end) return; invalidate(); setRange(next); };
  const accept = () => { if (!edited || !source) return; const old = source; stopAll(); invalidate(); setSource(edited); setChords(analyzeChords(edited)); setEditedBeats(new Set()); setKeyEdited(false); setUndo(old); setName('已接受的編輯版本'); setRange(null); sourcePlayer.player.setMidi(edited); setNotice('已接受修改，可以繼續編輯或復原上次修改。'); };
  const download = () => { if (!edited) return; const url = URL.createObjectURL(new Blob([encodeMidi(edited)], { type: 'audio/midi' })); const a = document.createElement('a'); a.href = url; a.download = 'hum2edit-result.mid'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); };
  return <><header className="topbar"><a className="brand" href="#"><span className="brand-icon">♫</span><span>hum<span className="brand-accent">2</span>edit<small>MELODY WORKSPACE</small></span></a><span className="demo-badge"><i/> {generationMode === 'remote' ? '生成服務' : transcriptionMode === 'remote' ? '轉譜服務 / 模擬編輯' : '模擬模式'}</span></header><main>
    <section className="intro"><div><div className="eyebrow">YOUR MUSIC, REIMAGINED <span>✳</span></div><h1>把腦海中的旋律，<br/><em>哼</em>進你的音樂裡。</h1><p>上傳 MIDI、選取想修改的小節，再用哼唱描繪新的旋律。</p></div><div className="intro-art" aria-hidden="true"><span>♪</span><span>♫</span><span>♩</span><div className="art-line"/></div></section>
    <nav className="steps" aria-label="編輯步驟">{['匯入樂曲', '選取與哼唱', '比較與完成'].map((label, i) => <div className={`step ${i === 0 || (i === 1 && source) || (i === 2 && edited) ? 'active' : ''}`} key={label}><b>0{i + 1}</b><span>{label}<small>{['IMPORT', 'HUM', 'REVIEW'][i]}</small></span></div>)}</nav>
    <input ref={input} type="file" accept=".mid,.midi,audio/midi" hidden onChange={e => { void upload(e.target.files?.[0]); e.target.value = ''; }}/>
    {!source && <section className="panel upload-panel"><Heading kicker="STEP 01 / YOUR TRACK" title="從一首歌開始" description="上傳你想編輯的 MIDI 檔案，支援 1–3 個有音符的音軌。" side={<span className="number-mark">01</span>}/><div className="dropzone" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void upload(e.dataTransfer.files[0]); }} onClick={() => input.current?.click()} role="button" tabIndex={0} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.current?.click(); } }}><span className="upload-icon">↑</span><strong>拖曳 MIDI 到這裡</strong><span>或 <u>瀏覽檔案</u> 上傳</span><small>支援 .mid / .midi · 最大 10 MB</small></div><div className="example-row"><span>還沒有 MIDI？</span><button className="text-button" onClick={() => load(makeDemo(), 'Morning Sketch.mid · 範例樂曲')}>試試範例樂曲 ↗</button></div></section>}
    {source && <section className="panel editor-panel"><Heading kicker="STEP 02 / SELECT A MOMENT" title="找到想改變的片段" description="在小節標尺上拖曳選取範圍；拖曳橘色游標可調整播放位置。" side={<div>{undo && <button className="button ghost small" onClick={() => load(undo, '復原後的版本')}>復原上次修改</button>} <button className="button ghost small" onClick={() => input.current?.click()}>更換 MIDI</button></div>}/><div className="track-info"><div className="track-icon">♫</div><div><strong>{name}</strong><small>{source.bars.length} 小節 · {sourceTrackCount} 音軌 · {Math.round(60000000 / source.tempos[0].us)} BPM · {source.signatures[0].numerator}/{source.signatures[0].denominator}</small></div><span className="track-tag">ORIGINAL</span></div><p>偵測到 {sourceTrackCount} 個音軌</p><Transport state={sourcePlayer} onPlay={() => toggle(sourcePlayer.player)}/><PianoRoll midi={source} tick={sourcePlayer.tick} range={range} editable onSeek={t => sourcePlayer.player.seek(t)} onSelect={selectRange} scrollLeft={sourceScrollLeft} onScroll={setSourceScrollLeft}/>{chords && <ChordTrack midi={source} chords={chords} range={range} scrollLeft={sourceScrollLeft} onScroll={setSourceScrollLeft} onChangeChord={changeChord} onChangeKey={changeKey} editedBeats={editedBeats} onReset={editedBeats.size > 0 || keyEdited ? resetChords : undefined}/>}<div className="selection-footer"><div><span className="selection-dot"/><strong>{range ? `已選取第 ${range.start + 1}–${range.end} 小節 · ${range.end - range.start} 小節` : '尚未選取小節'}</strong><small>在上方小節標尺拖曳選取</small></div><button className="button primary" disabled={!range} onClick={() => setHummingOpen(true)}>為這段加入哼唱 <span>→</span></button></div></section>}
    {source && hummingOpen && <section className="panel"><Heading kicker="STEP 02 / YOUR MELODY" title="哼出你的想法" description="哼唱小節數必須等於選取的小節數。錄音後依原曲速度裁切固定長度，再轉換成旋律。" side={<span className="number-mark">02</span>}/><div className="input-grid"><div className="input-card"><div className="card-icon">◉</div><h3>直接錄製</h3><p>依片段速度 {Math.round(60000000 / countTempo)} BPM 倒數 4 拍後開始錄音，倒數與錄音中皆有節拍聲及視覺拍點，並跟隨原曲變速與拍號變化。建議戴耳機，避免節拍聲被麥克風收錄。請哼唱 {range ? range.end - range.start : 0} 小節，共 {targetDuration.toFixed(2)} 秒。</p><button className="button dark" onClick={() => void record()}>{preparing ? '取消倒數' : recording ? '■  停止錄音' : '●  開始錄音'}</button>{preparing && <div className="record-status" role="status" aria-live="polite">{countdown === null ? '準備麥克風…' : `準備錄音：${countdown}`}</div>}{recording && <div className="record-status">錄音中 {time(recordTime)}</div>}
        {preparing && countdown !== null && <BeatIndicator beat={5 - countdown} total={4} bpm={Math.round(60000000 / countTempo)} pulseKey={`count-${countdown}`} progress={0} countdown/>}
        {recording && visualBeat && <BeatIndicator {...visualBeat}/>}
        </div><div className="input-card"><div className="card-icon">↥</div><h3>上傳音訊</h3><p>已經準備好錄音了嗎？</p><label className="button outline">選擇音訊檔案<input type="file" accept="audio/*" hidden onChange={uploadAudio}/></label><small>WAV、MP3、M4A、WebM</small></div></div>
      <div className="example-row"><span>已有轉譜好的旋律？</span><label className="text-button" style={{cursor:'pointer'}}>上傳旋律 MIDI ↗<input type="file" accept=".mid,.midi,audio/midi" hidden onChange={e => { void uploadHumMidi(e.target.files?.[0]); e.target.value = ''; }}/></label></div>
      {audio && <AudioTrim key={`${range?.start}-${range?.end}`} targetDuration={targetDuration} audio={audio} name={audioName} disabled={!!busy || recording || preparing} transcribing={busy === 'transcribe'} onChange={() => {
        revision.current++; humPlayer.player.pause(); resultPlayer.player.pause(); setHum(null); setEdited(null); setComparison(null);
      }} onTranscribe={inputAudio => void transcribe(inputAudio)}/>}
      {hum && <div className="transcription"><div className="subheading"><div><span className="section-kicker">MELODY PREVIEW</span><h3>聽聽轉換後的旋律</h3><p>確認旋律是否符合你的想法。{humOrigin !== '上傳的 MIDI' && '已對齊十六分音符格。'}起始速度 {Math.round(60000000 / hum.tempos[0].us)} BPM。</p></div><span className="mock-label">{humOrigin}</span></div><Transport state={humPlayer} onPlay={() => toggle(humPlayer.player)}/><PianoRoll midi={hum} tick={humPlayer.tick} onSeek={t => humPlayer.player.seek(t)}/><p role="status">選取片段 {range ? range.end - range.start : 0} 小節 → 哼唱 {hum.bars.length} 小節；僅修改選取範圍，保留原曲小節數。</p><div className="actions"><button className="button ghost" onClick={() => { cancelRecording(); revision.current++; humPlayer.player.pause(); setAudio(null); setHum(null); setEdited(null); setComparison(null); }}>重新錄製 / 選擇</button><button className="button primary" disabled={!!busy} onClick={() => void generate()}>{busy === 'generate' ? '產生中…' : '使用這段旋律 →'}</button></div></div>}</section>}
    {source && edited && <section className="panel"><Heading kicker="STEP 03 / THE RESULT" title="聽聽新的可能" description="比較完整原曲和編輯後版本，決定是否保留這次修改。" side={<span className="mock-label">{generationMode === 'remote' ? '模型生成結果' : '模擬編輯結果'}</span>}/><div className="comparison-control"><div className="segmented">{(['original', 'edited'] as const).map(v => <button key={v} className={version === v ? 'selected' : ''} onClick={() => { setVersion(v); resultPlayer.player.setMidi(v === 'original' ? source : edited, true); }}>{v === 'original' ? '原始版本' : '編輯後版本'}</button>)}</div><span>切換版本時保留播放位置，原曲小節數與後續段落位置維持不變。</span></div><Transport state={resultPlayer} onPlay={() => toggle(resultPlayer.player)}/><div className="compare-label"><span>ORIGINAL</span><span>原始版本 · {source.bars.length} 小節</span></div><PianoRoll midi={source} tick={resultPlayer.tick} range={range} pitchNotes={pairNotes} onSeek={t => resultPlayer.player.seek(t)} scrollLeft={scrollLeft} onScroll={setScrollLeft}/><div className="compare-label edited"><span>EDITED</span><span>編輯後版本 · {edited.bars.length} 小節</span></div><PianoRoll midi={edited} tick={resultPlayer.tick} range={comparisonRange} pitchNotes={pairNotes} edited onSeek={t => resultPlayer.player.seek(t)} scrollLeft={scrollLeft} onScroll={setScrollLeft}/><div className="actions result-actions"><button className="button ghost" onClick={() => { resultPlayer.player.pause(); setEdited(null); setComparison(null); }}>放棄這次修改</button><button className="button outline" onClick={download}>下載 MIDI ↓</button><button className="button primary" onClick={accept}>接受修改 ✓</button></div></section>}
    {notice && <div className="notice visible" role="status">{notice}</div>}<footer><span>♫ &nbsp; hum2edit</span><span>MADE FOR THE MELODIES IN YOUR HEAD</span></footer></main></>;
}
