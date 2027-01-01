export interface Note { pitch: number; start: number; end: number; velocity: number; track: number; channel: number }
export interface ProgramChange { tick: number; channel: number; program: number }
export interface BankSelect { tick: number; channel: number; controller: number; value: number }
export interface PitchBend { tick: number; channel: number; value: number }
export interface Tempo { tick: number; us: number }
export interface Signature { tick: number; numerator: number; denominator: number }
export interface Bar { start: number; end: number }
export interface Midi { ppq: number; notes: Note[]; programs?: ProgramChange[]; banks?: BankSelect[]; controls?: BankSelect[]; bends?: PitchBend[]; tempos: Tempo[]; signatures: Signature[]; maxTick: number; trackCount: number; trackNames?: string[]; bars: Bar[]; transcriptionModel?: string }
/** Zero-based, half-open bar interval. */
export interface BarRange { start: number; end: number }
/** 0 = N (no chord), 1 = maj, 2 = min (matches POP909 QUALITIES[:3]). */
export type ChordQuality = 0 | 1 | 2;
export interface KeyEstimate { tonic: number; mode: 0 | 1 }
export interface BeatChord { beat: number; root: number; quality: ChordQuality }
export interface ChordAnalysis { key: KeyEstimate; beatsPerChord: 1; chords: BeatChord[] }
