// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import ChordTrack from './ChordTrack.tsx';
import { makeBars } from './midi.js';
import type { ChordAnalysis, Midi } from './types';

afterEach(cleanup);

function makeFixtureMidi(): Midi {
  const ppq = 480;
  const maxTick = 8 * ppq;
  const midi: Midi = {
    ppq,
    notes: [],
    tempos: [{ tick: 0, us: 500000 }],
    signatures: [{ tick: 0, numerator: 4, denominator: 4 }],
    maxTick,
    trackCount: 1,
    bars: [],
  };
  midi.bars = makeBars(midi);
  return midi;
}

function makeFixtureChords(): ChordAnalysis {
  return {
    key: { tonic: 0, mode: 0 },
    beatsPerChord: 1,
    chords: [
      { beat: 0, root: 0, quality: 1 }, // C
      { beat: 1, root: 0, quality: 1 },
      { beat: 2, root: 0, quality: 1 },
      { beat: 3, root: 0, quality: 1 },
      { beat: 4, root: 7, quality: 1 }, // G
      { beat: 5, root: 7, quality: 1 },
      { beat: 6, root: 7, quality: 1 },
      { beat: 7, root: 7, quality: 1 },
    ],
  };
}

describe('ChordTrack', () => {
  it('renders chord labels and key selectors', () => {
    render(
      <ChordTrack
        midi={makeFixtureMidi()}
        chords={makeFixtureChords()}
        onChangeChord={vi.fn()}
        onChangeKey={vi.fn()}
      />,
    );
    expect(screen.getByLabelText('第 1 小節 第 1 拍 和弦 C').textContent).toBe('C');
    expect(screen.getByLabelText('第 2 小節 第 1 拍 和弦 G').textContent).toBe('G');
    expect((screen.getByLabelText('調性主音') as HTMLSelectElement).value).toBe('0');
    expect((screen.getByLabelText('調性大小調') as HTMLSelectElement).value).toBe('0');
  });

  it('commits valid edit on double-click + Enter', () => {
    const onChangeChord = vi.fn();
    render(
      <ChordTrack
        midi={makeFixtureMidi()}
        chords={makeFixtureChords()}
        onChangeChord={onChangeChord}
        onChangeKey={vi.fn()}
      />,
    );
    fireEvent.doubleClick(screen.getByLabelText('第 1 小節 第 1 拍 和弦 C'));
    const input = screen.getByLabelText('編輯第 1 拍和弦') as HTMLInputElement;
    fireEvent.change(input, { target: { value: 'Am' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(onChangeChord).toHaveBeenCalledWith(0, { root: 9, quality: 2 });
  });

  it('cancels editing on Escape without calling onChangeChord', () => {
    const onChangeChord = vi.fn();
    render(
      <ChordTrack
        midi={makeFixtureMidi()}
        chords={makeFixtureChords()}
        onChangeChord={onChangeChord}
        onChangeKey={vi.fn()}
      />,
    );
    fireEvent.doubleClick(screen.getByLabelText('第 1 小節 第 1 拍 和弦 C'));
    const input = screen.getByLabelText('編輯第 1 拍和弦');
    fireEvent.change(input, { target: { value: 'F#m' } });
    fireEvent.keyDown(input, { key: 'Escape' });
    expect(onChangeChord).not.toHaveBeenCalled();
    expect(screen.queryByLabelText('編輯第 1 拍和弦')).toBeNull();
  });

  it('shows error and does not commit invalid chord input', () => {
    const onChangeChord = vi.fn();
    render(
      <ChordTrack
        midi={makeFixtureMidi()}
        chords={makeFixtureChords()}
        onChangeChord={onChangeChord}
        onChangeKey={vi.fn()}
      />,
    );
    fireEvent.doubleClick(screen.getByLabelText('第 1 小節 第 1 拍 和弦 C'));
    const input = screen.getByLabelText('編輯第 1 拍和弦');
    fireEvent.change(input, { target: { value: 'XYZ' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(onChangeChord).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toContain('無法辨識和弦');
  });

  it('updates key when tonic or mode selector changes', () => {
    const onChangeKey = vi.fn();
    render(
      <ChordTrack
        midi={makeFixtureMidi()}
        chords={makeFixtureChords()}
        onChangeChord={vi.fn()}
        onChangeKey={onChangeKey}
      />,
    );
    fireEvent.change(screen.getByLabelText('調性主音'), { target: { value: '7' } });
    expect(onChangeKey).toHaveBeenCalledWith({ tonic: 7, mode: 0 });
    fireEvent.change(screen.getByLabelText('調性大小調'), { target: { value: '1' } });
    expect(onChangeKey).toHaveBeenCalledWith({ tonic: 0, mode: 1 });
  });
});
