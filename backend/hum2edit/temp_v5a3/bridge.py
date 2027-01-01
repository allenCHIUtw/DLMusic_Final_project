"""V5A3 native model/codec, with the application's event-preserving MIDI merge."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from hum2edit.adapters.inference import InferenceContextBuilder
from hum2edit.adapters.merging import LocalIntegrityValidator, LocalMidiMerger
from hum2edit.adapters.midi import MidoMidiIO
from hum2edit.domain import BarRange, Note, PipelineError, Segment, TrackRole

VENDOR = Path(__file__).with_name('vendor')
sys.path.insert(0, str(VENDOR))
from Models.hum_chord_transformer_v5a3 import HumChordTransformer  # noqa: E402
from dataloader.POPloader_v5a3 import MASK_ID, N_IN, pack_hum, tracks_to_grid  # noqa: E402
from dataloader.chord_timeline_v5a3 import chord_onset_flags  # noqa: E402
from dataloader.hum_draft_v5a3 import W_ALIGNED, sounding  # noqa: E402
from src.generate_v5a3 import infill, parts_of  # noqa: E402


def humming_bins(document, duration, K, timing):
    """Sample MIDI notes in beats: five samples/bin, majority voiced + median pitch."""
    notes = sorted((n for n in document.notes if n.channel != 9), key=lambda n: n.start)
    if not notes:
        raise PipelineError('哼唱 MIDI 沒有可用音符')
    if any(a.start + a.duration > b.start + 1e-8 for a, b in zip(notes, notes[1:])):
        raise PipelineError('哼唱 MIDI 必須是單音，請先移除重疊音符')
    if timing == 'free':
        start, end = notes[0].start, max(n.start + n.duration for n in notes)
    elif timing == 'aligned':
        start, end = 0.0, duration
        if any(n.start + n.duration > duration + 1e-8 for n in notes):
            raise PipelineError('aligned 哼唱不能超出選取範圍')
    else:
        raise PipelineError(f'不支援的 hum_timing: {timing}')
    J = round(duration * 4) * K
    width = (end - start) / J
    times = start + (np.arange(J)[:, None] + (np.arange(5) + 0.5) / 5) * width
    values = np.full((J, 5), np.nan)
    onset = np.zeros(J, dtype=bool)
    for note in notes:
        values[(times >= note.start) & (times < note.start + note.duration)] = note.pitch
        j = int(np.floor((note.start - start) / width + 0.5))
        if 0 <= j < J:
            onset[j] = True
    voiced = np.isfinite(values).sum(1) > 2
    pitch = np.full(J, np.nan)
    rows = np.sort(values[voiced], axis=1)
    pitch[voiced] = rows[np.arange(len(rows)), (np.isfinite(rows).sum(1) - 1) // 2]
    if not voiced.any():
        raise PipelineError('哼唱取樣後沒有可用音高，請增加音符長度')
    return pitch, onset & voiced


def decode_gap(sequence, lo, hi):
    """Native V5A3 decoding; incoming monophonic HOLDs rearticulate at B origin."""
    prefix = np.array([[129, 129, 0, 8]], dtype=np.int64)
    for col in (0, 1):
        if lo and sequence[lo, col] == 128:
            lead = sounding(sequence[:lo, col])[-1]
            if lead >= 0:
                prefix[0, col] = lead
    if (prefix[0, :2] < 128).any():
        prefix[0, 3] = 4
    gap = np.concatenate([prefix, sequence[lo:hi]])
    notes = []
    roles = tuple(TrackRole(i, name) for i, name in enumerate(('MELODY', 'BASS', 'HARM')))
    for track, (_, part, _) in enumerate(parts_of(gap)):
        for start, length, pitch, velocity in part:
            left, right = max(1, start), min(len(gap), start + length)
            if right > left:
                notes.append(Note(int(pitch), (left - 1) / 4, (right - left) / 4,
                                  int(velocity), track, track))
    return Segment(tuple(notes), (hi - lo) / 4, track_roles=roles)


def build_chord_grid(chords_payload, window_start, max_steps):
    """Expand per-beat chord analysis JSON into V5A3 (max_steps, 6) int64 grid."""
    if not isinstance(chords_payload, dict):
        raise PipelineError('chords 必須是 JSON 物件')
    key = chords_payload.get('key')
    items = chords_payload.get('chords')
    if not isinstance(key, dict) or not isinstance(items, list):
        raise PipelineError('chords 必須包含 key 與 chords 陣列')
    tonic, mode = key.get('tonic'), key.get('mode')
    if (type(tonic) is not int or not 0 <= tonic <= 11
            or type(mode) is not int or mode not in (0, 1)):
        raise PipelineError('chords.key 必須包含 tonic (0–11) 與 mode (0/1)')
    beat_map = {}
    for entry in items:
        if not isinstance(entry, dict):
            raise PipelineError('chords 項目必須是物件')
        beat, root, quality = entry.get('beat'), entry.get('root'), entry.get('quality')
        if type(beat) is not int or beat < 0:
            raise PipelineError('chords[].beat 必須是非負整數')
        if (type(root) is not int or not 0 <= root <= 12
                or type(quality) is not int or quality not in (0, 1, 2)
                or (root == 12) != (quality == 0)):
            raise PipelineError('chords[] 的 root/quality 不合法（需為 maj/min 或 root=12, quality=0）')
        beat_map[beat] = (root, quality)
    c5 = np.empty((max_steps, 5), dtype=np.int64)
    for t in range(max_steps):
        abs_beat = int(np.floor(window_start + t / 4.0 + 1e-8))
        root, quality = beat_map.get(abs_beat, (12, 0))
        c5[t] = (root, quality, tonic, mode, 12)
    return np.concatenate([c5, chord_onset_flags(c5)[:, None]], axis=1)


class V5A3Bridge:
    def __init__(self, checkpoint, device='cpu', temperature=0.2, rounds=10):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if not np.isfinite(temperature) or temperature <= 0 or rounds < 0:
            raise ValueError('temperature must be positive; rounds must be nonnegative')
        torch.set_num_threads(2)
        self.device, self.temperature, self.rounds = device, temperature, rounds
        # Read only tensor/primitive checkpoint data; never use upstream's pickle loader.
        self.ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if self.ck.get('version') != 'V5A3':
            raise PipelineError('這個臨時 adapter 只接受 V5A3 checkpoint')
        self.model = HumChordTransformer(**self.ck['model_args'])
        self.model.load_state_dict(self.ck['model'], strict=True)
        self.model.to(device).eval()
        self.ck = {k: v for k, v in self.ck.items() if k != 'model'}
        self.max_steps = min(256, self.model.pos.pe.shape[0])
        self.io = MidoMidiIO(note_overlap='fifo', global_conflicts='last', malformed_notes='ignore')

    def generate(self, source_path, humming_path, output_path, start_bar, end_bar, seed=0, chords=None):
        if seed < 0:
            raise PipelineError('seed 必須大於等於 0')
        source, humming = self.io.read(source_path), self.io.read(humming_path)
        if any(m.numerator != 4 or m.denominator != 4 for m in source.source_data.meter_map):
            raise PipelineError('V5A3 臨時模式只支援 4/4 MIDI')
        if any(abs(b - a - 4) > 1e-7 for a, b in zip(source.bar_edges, source.bar_edges[1:])):
            raise PipelineError('V5A3 臨時模式只支援完整的 4/4 小節')
        builder = InferenceContextBuilder()
        builder.configure_inference(window_bars=self.max_steps // 16, max_steps=self.max_steps)
        context = builder.build(source, BarRange(start_bar, end_bar))
        validator = LocalIntegrityValidator(self.io)
        validator.check_source(source, context)
        roles = {r.track: r.role for r in context.track_roles}
        tracks = {r: [] for r in roles.values()}
        # Only clipped A/C notes enter native V5A3 tokenization. Hidden B is never encoded.
        for n in context.before + context.after:
            tracks[roles[n.track]].append((n.start - context.window_start,
                                          n.start + n.duration - context.window_start,
                                          n.pitch, n.velocity))
        seq = tracks_to_grid(tracks, np.arange(self.max_steps // 4 + 1, dtype=float))
        lo = round((context.start - context.window_start) * 4)
        hi = round((context.end - context.window_start) * 4)
        mask = np.zeros(self.max_steps, dtype=bool)
        mask[lo:hi] = True
        seq[mask] = MASK_ID
        if np.any(seq < 0) or np.any(seq >= np.array(N_IN)):
            raise PipelineError('V5A3 tokenizer produced invalid input IDs')
        if chords is not None:
            chord = build_chord_grid(chords, context.window_start, self.max_steps)
            chord_on = True
        else:
            chord = np.zeros((self.max_steps, 6), dtype=np.int64)
            chord_on = False
        K = self.model.hum_k
        pitch, onset = humming_bins(humming, context.end - context.start, K,
                                    self.ck.get('hum_timing', 'free'))
        hum, draft, shift = pack_hum(pitch, onset, len(seq), K, seq[:, 0], lo, hi,
                                     chord, self.ck.get('weights', W_ALIGNED))
        batch = {k: torch.from_numpy(np.array(v))[None].to(self.device) for k, v in
                 dict(x=seq, mask=mask, chord=chord, hum=hum, draft=draft).items()}
        gen = torch.Generator(self.device).manual_seed(seed)
        generated = infill(self.model, batch, chord_on=chord_on, hum_on=True,
                           temperature=self.temperature, gen=gen, rounds=self.rounds)[0].cpu().numpy()
        if not np.array_equal(generated[~mask], seq[~mask]):
            raise PipelineError('V5A3 changed visible context tokens')
        segment = decode_gap(generated, lo, hi)
        merger = LocalMidiMerger()
        result = merger.merge(replace(source, track_roles=context.track_roles), context, segment)
        validator.validate(source, result, context)
        self.io.write(result, output_path)
        return {'model': 'V5A3', 'chord_on': chord_on, 'kstar_uses_chords': chord_on,
                'key': chords.get('key') if chords is not None else None,
                'hum_timing': self.ck.get('hum_timing', 'free'), 'kstar': int(shift),
                'seed': seed, 'mask_bars': end_bar - start_bar,
                'trained_mask_bars': self.ck.get('mask_bars', []),
                'merge': merger.last_report, 'integrity': validator.last_report}
