import { useEffect, useRef, type PointerEvent, type UIEvent } from 'react';
import type { BarRange, Midi, Note } from './types';
import { pitchRange } from './pitchRange';

interface Props { midi: Midi; tick: number; range?: BarRange | null; editable?: boolean; edited?: boolean; pitchNotes?: Note[]; onSeek: (tick: number) => void; onSelect?: (range: BarRange) => void; onScroll?: (left: number) => void; scrollLeft?: number; }

export default function PianoRoll({ midi, tick, range, editable, edited, pitchNotes, onSeek, onSelect, onScroll, scrollLeft }: Props) {
  const wrap = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ mode: 'select' | 'seek'; first: number } | null>(null);
  const size = useRef({ width: 600, height: 250 });
  const endTick = midi.bars[midi.bars.length - 1].end;
  const xFor = (value: number) => 42 + value / endTick * (size.current.width - 42);
  const tickFor = (x: number) => Math.max(0, Math.min(midi.maxTick, (x - 42) / (size.current.width - 42) * endTick));
  const barFor = (x: number) => { const t = tickFor(x); const i = midi.bars.findIndex(bar => t < bar.end); return i < 0 ? midi.bars.length - 1 : i; };

  useEffect(() => {
    const element = wrap.current, surface = canvas.current; if (!element || !surface) return;
    const draw = () => {
      const width = Math.max(element.clientWidth, midi.bars.length * 100), height = element.clientHeight;
      if (!width || !height) return;
      size.current = { width, height }; const dpr = window.devicePixelRatio || 1;
      surface.width = width * dpr; surface.height = height * dpr; surface.style.width = `${width}px`; surface.style.height = `${height}px`;
      const ctx = surface.getContext('2d'); if (!ctx) return; ctx.scale(dpr, dpr);
      ctx.fillStyle = '#fafbf8'; ctx.fillRect(0, 0, width, height);
      const { min, max } = pitchRange(pitchNotes ? [...midi.notes, ...pitchNotes] : midi.notes);
      const row = (height - 30) / (max - min + 1);
      for (let pitch = min; pitch <= max; pitch++) { const y = 30 + (max - pitch) * row;
        if ([1, 3, 6, 8, 10].includes(pitch % 12)) { ctx.fillStyle = '#f1f4ee'; ctx.fillRect(42, y, width - 42, row); }
        if (pitch % 12 === 0) { ctx.fillStyle = '#9ba89a'; ctx.font = '10px sans-serif'; ctx.fillText(`C${Math.floor(pitch / 12) - 1}`, 8, y + row * .75); }
        ctx.strokeStyle = '#e9eee6'; ctx.beginPath(); ctx.moveTo(42, y); ctx.lineTo(width, y); ctx.stroke();
      }
      if (range && midi.bars[range.start] && midi.bars[range.end - 1]) { const a = xFor(midi.bars[range.start].start), b = xFor(midi.bars[range.end - 1].end); ctx.fillStyle = '#dcebc780'; ctx.fillRect(a, 30, b - a, height - 30); }
      midi.bars.forEach((bar, i) => { const x = xFor(bar.start); ctx.strokeStyle = '#dce4d9'; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke(); ctx.fillStyle = '#889686'; ctx.font = '10px sans-serif'; ctx.fillText(String(i + 1), x + 6, 19); });
      // Keep role brightness consistent even when MIDI track order changes.
      const palette: Record<string, string> = edited
        ? { MELODY: '#88452f', BRIDGE: '#bd7958', PIANO: '#dfae94' }
        : { MELODY: '#416a41', BRIDGE: '#759a75', PIANO: '#b5cba7' };
      const tracks = [...new Set(midi.notes.map(note => note.track))];
      const trackColors = new Map(tracks.map(track => {
        const role = midi.trackNames?.[track]?.trim().toUpperCase();
        return [track, palette[role ?? ''] ?? (tracks.length === 1 ? palette.MELODY : palette.BRIDGE)];
      }));
      for (const note of midi.notes) { const x = xFor(note.start), w = Math.max(2, xFor(note.end) - x), y = 30 + (max - note.pitch) * row; ctx.fillStyle = trackColors.get(note.track)!; ctx.globalAlpha = .85; ctx.fillRect(x + 1, y + 1, Math.max(1, w - 2), Math.max(2, row - 2)); ctx.globalAlpha = 1; }
      const x = xFor(tick); ctx.strokeStyle = '#dc805a'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke(); ctx.fillStyle = '#dc805a'; ctx.beginPath(); ctx.moveTo(x - 5, 0); ctx.lineTo(x + 5, 0); ctx.lineTo(x, 8); ctx.fill();
    };
    draw(); const observer = new ResizeObserver(draw); observer.observe(element); return () => observer.disconnect();
  }, [midi, tick, range, edited, pitchNotes, endTick]);
  useEffect(() => { if (wrap.current && scrollLeft !== undefined && wrap.current.scrollLeft !== scrollLeft) wrap.current.scrollLeft = scrollLeft; }, [scrollLeft]);
  const coords = (e: PointerEvent<HTMLCanvasElement>) => { const rect = e.currentTarget.getBoundingClientRect(); return { x: e.clientX - rect.left, y: e.clientY - rect.top }; };
  const down = (e: PointerEvent<HTMLCanvasElement>) => { const { x, y } = coords(e); e.currentTarget.setPointerCapture(e.pointerId); if (editable && y < 30 && Math.abs(x - xFor(tick)) > 8) { const first = barFor(x); drag.current = { mode: 'select', first }; onSelect?.({ start: first, end: first + 1 }); } else { drag.current = { mode: 'seek', first: 0 }; onSeek(tickFor(x)); } };
  const move = (e: PointerEvent<HTMLCanvasElement>) => { if (!drag.current) return; const { x } = coords(e); if (drag.current.mode === 'seek') onSeek(tickFor(x)); else { const bar = barFor(x); onSelect?.({ start: Math.min(drag.current.first, bar), end: Math.max(drag.current.first, bar) + 1 }); } };
  const scroll = (e: UIEvent<HTMLDivElement>) => onScroll?.(e.currentTarget.scrollLeft);
  return <div ref={wrap} className={`roll-wrap ${editable ? '' : 'mini'}`} onScroll={scroll}><canvas ref={canvas} aria-label={editable ? 'MIDI 鋼琴捲軸，拖曳小節標尺選取範圍' : 'MIDI 鋼琴捲軸'} onPointerDown={down} onPointerMove={move} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }} /></div>;
}
