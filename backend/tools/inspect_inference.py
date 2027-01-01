"""Use existing checkpoints to edit a real MIDI. No optimizer, prepare, or training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mido

from hum2edit.adapters.factory import build_runtime
from hum2edit.adapters.tokenizer import PR_SPEC, ROLL_SPEC
from hum2edit.domain import BarRange, InferenceRequest
from hum2edit.workflows import InferencePipeline, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/POP909/177/177.mid'))
    parser.add_argument('--start-bar', type=int, default=10)
    parser.add_argument('--end-bar', type=int, default=11)
    parser.add_argument('--pr-checkpoint', type=Path, default=Path('artifacts/training_pr/overfit.pt'))
    parser.add_argument('--roll-checkpoint', type=Path, default=Path('artifacts/training_roll/overfit.pt'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/midi_inference'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    humming = args.output/'humming.mid'
    if humming.exists():
        raise RuntimeError(f'Choose a new output directory: {humming} exists')
    # Independent synthetic humming fixture: leading silence and trailing silence
    # are explicit. Nothing is extracted from the source's hidden B melody.
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack(); mid.tracks.append(track)
    track.extend([mido.MetaMessage('set_tempo', tempo=500000),
                  mido.MetaMessage('track_name', name='HUMMING')])
    extent = (args.end_bar-args.start_bar)*4
    previous = 0
    for i, pitch in enumerate((60, 62, 64, 67)):
        start, stop = round((i+.5)*extent/4*480), round((i+.9)*extent/4*480)
        track.append(mido.Message('note_on', note=pitch, velocity=80, time=start-previous))
        track.append(mido.Message('note_off', note=pitch, time=stop-start))
        previous = stop
    track.append(mido.MetaMessage('end_of_track', time=round(extent*480)-previous))
    mid.save(humming)
    outcomes = []
    for kind, spec, checkpoint in (('pr', PR_SPEC, args.pr_checkpoint), ('roll', ROLL_SPEC, args.roll_checkpoint)):
        before = sha256(checkpoint.read_bytes()).hexdigest()
        runtime = build_runtime()
        output = args.output/f'{kind}_result.mid'
        request = InferenceRequest(args.source, humming, output, BarRange(args.start_bar, args.end_bar),
                                   checkpoint, spec=spec)
        InferencePipeline(runtime).run(request)
        assert before == sha256(checkpoint.read_bytes()).hexdigest()
        report = json.loads(output.with_suffix('.mid.report.json').read_text())
        assert report['memory_integrity']['passed'] and report['serialized_integrity']['passed']
        outcomes.append({'representation': kind, 'output': str(output),
                         'checkpoint_sha256': before, 'checkpoint_unchanged': True,
                         'model_window_beats': report['model_window_beats'],
                         'affected_source_notes': report['merge']['affected_source_note_count'],
                         'unrelated_notes_preserved': report['serialized_integrity']['unrelated_notes_preserved'],
                         'permitted_generated_tails': len(report['serialized_integrity']['result_permitted_tails']),
                         'memory_and_serialized_integrity': True})
    write_json(args.output/'checks.json', {'trained': False, 'source': str(args.source),
                'humming_source': 'independent synthetic local-beat MIDI, not hidden-B annotations',
                'scope': 'Existing tiny overfit checkpoints; tests editing integrity, not musical quality.',
                'results': outcomes})
    print(json.dumps(outcomes, indent=2))


if __name__ == '__main__':
    main()
