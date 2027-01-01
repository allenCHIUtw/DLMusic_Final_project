import { useEffect, useRef, useState, type KeyboardEvent, type UIEvent } from 'react';
import { NOTE_NAMES, formatChordLabel, parseChordLabel } from './chordAnalyzer';
import type { BarRange, ChordAnalysis, ChordQuality, KeyEstimate, Midi } from './types';

interface Props {
  midi: Midi;
  chords: ChordAnalysis;
  range?: BarRange | null;
  scrollLeft?: number;
  onScroll?: (left: number) => void;
  onChangeChord: (beat: number, next: { root: number; quality: ChordQuality }) => void;
  onChangeKey: (key: KeyEstimate) => void;
  editedBeats?: ReadonlySet<number>;
  onReset?: () => void;
}

export default function ChordTrack({
  midi,
  chords,
  range,
  scrollLeft,
  onScroll,
  onChangeChord,
  onChangeKey,
  editedBeats,
  onReset,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const [width, setWidth] = useState(() => Math.max(600, midi.bars.length * 100));
  const [editingBeat, setEditingBeat] = useState<number | null>(null);
  const [draft, setDraft] = useState('');
  const [error, setError] = useState('');

  const endTick = midi.bars[midi.bars.length - 1].end;
  const ppq = midi.ppq;
  const xFor = (tick: number) => 42 + (tick / endTick) * (width - 42);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const measure = () => setWidth(Math.max(el.clientWidth || 600, midi.bars.length * 100));
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [midi.bars.length]);

  useEffect(() => {
    if (wrapRef.current && scrollLeft !== undefined && wrapRef.current.scrollLeft !== scrollLeft) {
      wrapRef.current.scrollLeft = scrollLeft;
    }
  }, [scrollLeft]);

  useEffect(() => {
    if (editingBeat !== null) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [editingBeat]);

  const startEdit = (beat: number) => {
    const current = chords.chords[beat];
    if (!current) return;
    setEditingBeat(beat);
    setDraft(formatChordLabel(current.root, current.quality));
    setError('');
  };

  const cancelEdit = () => {
    setEditingBeat(null);
    setDraft('');
    setError('');
  };

  const commitEdit = (beat: number, keepOpenOnError: boolean) => {
    const parsed = parseChordLabel(draft);
    if (!parsed) {
      setError(`無法辨識和弦「${draft}」，請輸入如 C、Am、F#m、Bb 或 N`);
      if (!keepOpenOnError) setEditingBeat(null);
      return;
    }
    setError('');
    setEditingBeat(null);
    const current = chords.chords[beat];
    if (!current || current.root !== parsed.root || current.quality !== parsed.quality) {
      onChangeChord(beat, parsed);
    }
  };

  const handleKeyDown = (beat: number, e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      commitEdit(beat, true);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      cancelEdit();
    }
  };

  const handleScroll = (e: UIEvent<HTMLDivElement>) => onScroll?.(e.currentTarget.scrollLeft);

  const rangeStartTick = range && midi.bars[range.start] ? midi.bars[range.start].start : -1;
  const rangeEndTick = range && midi.bars[range.end - 1] ? midi.bars[range.end - 1].end : -1;

  return (
    <div className="chord-bar">
      <div className="chord-toolbar">
        <div className="chord-toolbar-left">
          <strong>自動和弦</strong>
          <small>雙擊任一拍可手動修改（支援 maj / min / N）</small>
        </div>
        <div className="chord-toolbar-right">
          <label className="chord-key-select">
            <span>調性</span>
            <select
              aria-label="調性主音"
              value={chords.key.tonic}
              onChange={e => onChangeKey({ tonic: Number(e.target.value), mode: chords.key.mode })}
            >
              {NOTE_NAMES.map((name, idx) => (
                <option key={name} value={idx}>{name}</option>
              ))}
            </select>
            <select
              aria-label="調性大小調"
              value={chords.key.mode}
              onChange={e => onChangeKey({ tonic: chords.key.tonic, mode: Number(e.target.value) as 0 | 1 })}
            >
              <option value={0}>大調 (maj)</option>
              <option value={1}>小調 (min)</option>
            </select>
          </label>
          {onReset && (
            <button type="button" className="button ghost small" onClick={() => { cancelEdit(); onReset(); }}>
              重設自動分析
            </button>
          )}
        </div>
      </div>

      <div ref={wrapRef} className="chord-wrap" onScroll={handleScroll}>
        <div className="chord-lane" style={{ width: `${width}px` }}>
          <div className="chord-gutter">和弦</div>
          {chords.chords.map((c, idx) => {
            const bStart = c.beat * ppq;
            const bEnd = Math.min(endTick, (c.beat + 1) * ppq);
            const left = xFor(bStart);
            const cellWidth = Math.max(12, xFor(bEnd) - left);
            const prev = idx > 0 ? chords.chords[idx - 1] : null;
            const isBarStart = c.beat % 4 === 0;
            const isNewRun = !prev || prev.root !== c.root || prev.quality !== c.quality;
            const showLabel = isBarStart || isNewRun;
            const inRange = rangeStartTick >= 0 && bStart < rangeEndTick && bEnd > rangeStartTick;
            const isEdited = !!editedBeats?.has(c.beat);
            const label = formatChordLabel(c.root, c.quality);
            const isEditing = editingBeat === c.beat;

            return (
              <div
                key={c.beat}
                role="button"
                tabIndex={0}
                className={`chord-cell${isBarStart ? ' bar-start' : ''}${inRange ? ' in-range' : ''}${isEdited ? ' edited' : ''}${isEditing ? ' editing' : ''}`}
                style={{ left: `${left}px`, width: `${cellWidth}px` }}
                title={`第 ${Math.floor(c.beat / 4) + 1} 小節 第 ${(c.beat % 4) + 1} 拍：${label}（雙擊修改）`}
                aria-label={`第 ${Math.floor(c.beat / 4) + 1} 小節 第 ${(c.beat % 4) + 1} 拍 和弦 ${label}`}
                onDoubleClick={() => startEdit(c.beat)}
                onKeyDown={e => {
                  if (e.key === 'Enter' && !isEditing) {
                    e.preventDefault();
                    startEdit(c.beat);
                  }
                }}
              >
                {isEditing ? (
                  <input
                    ref={inputRef}
                    type="text"
                    className="chord-input"
                    aria-label={`編輯第 ${c.beat + 1} 拍和弦`}
                    value={draft}
                    onChange={e => { setDraft(e.target.value); if (error) setError(''); }}
                    onKeyDown={e => handleKeyDown(c.beat, e)}
                    onBlur={() => commitEdit(c.beat, false)}
                    onClick={e => e.stopPropagation()}
                    onDoubleClick={e => e.stopPropagation()}
                  />
                ) : (
                  <span className={`chord-label${showLabel ? '' : ' faint'}${c.quality === 0 ? ' none' : ''}`}>
                    {showLabel ? label : '·'}
                  </span>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {error && <p className="chord-error" role="alert">{error}</p>}
    </div>
  );
}
