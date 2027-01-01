"""Export a real validation A/B/C sample and verify raw MIDI round-trip events."""
import argparse
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import sys

# Allow `python tools/inspect_pop909.py` without installing the package.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hum2edit.adapters.context import clip_notes
from hum2edit.adapters.datasets import Pop909DataModule, load_song
from hum2edit.adapters.midi import MidoMidiIO
from hum2edit.cli import load_config
from hum2edit.domain import MidiDocument


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/pipeline.json')
    parser.add_argument('--out',type=Path,default=Path('artifacts/pop909_data'))
    args=parser.parse_args();_,config=load_config(args.config)
    data=Pop909DataModule();splits=data.prepare(config)
    sample=next(data.examples('validation'))
    sid=sample.song_id
    b=next(b for song,b,_ in data.windows['validation'] if song==sid)
    doc=load_song(config.data_root/sid).document
    edges=doc.bar_edges[b:b+data.window_bars+1]
    start,end=edges[0],edges[-1]
    shift=lambda ns,offset: tuple(replace(n,start=n.start-offset) for n in ns)
    original=clip_notes(doc.notes,start,end,relative=True)
    masked=shift(sample.context.before+sample.context.after,start)
    target=sample.target.notes
    args.out.mkdir(parents=True,exist_ok=True)
    io=MidoMidiIO(note_overlap='fifo',global_conflicts='last')
    for name,notes,duration in [('window_original',original,end-start),
                                ('window_masked',masked,end-start),
                                ('B_target',target,sample.target.duration)]:
        output=args.out/f'{name}.mid'
        io.write(MidiDocument(notes,(0,duration),track_roles=doc.track_roles),output)
        restored=io.read(output)
        assert len(restored.notes)==len(notes)
        # Annotation coordinates are tick-quantized only for the diagnostic MIDI export.
        expected=sorted((n.track,n.channel,n.pitch,round(n.start*480),round((n.start+n.duration)*480),n.velocity) for n in notes)
        actual=sorted((n.track,n.channel,n.pitch,round(n.start*480),round((n.start+n.duration)*480),n.velocity) for n in restored.notes)
        assert expected==actual
    raw=io.read(config.data_root/sid/f'{sid}.mid')
    io.write(raw,args.out/'source_roundtrip.mid')
    reread=io.read(args.out/'source_roundtrip.mid')
    assert raw.source_data.tracks==reread.source_data.tracks
    assert raw.notes==reread.notes
    # Check samples from all splits; no epoch-dependent conditions in validation/test.
    counts={}
    for split in ('train','validation','test'):
        count=0
        for s in islice(data.examples(split,epoch=1,seed=7),32):
            assert not s.context.chord_condition.spans
            assert all(n.start+n.duration <= s.context.start+1e-8 for n in s.context.before)
            assert all(n.start >= s.context.end-1e-8 for n in s.context.after)
            assert all(0<=n.start<n.start+n.duration<=s.target.duration+1e-8 for n in s.target.notes)
            count+=1
        counts[split]=count
    # Iterate first 16 eval examples twice to verify values, not just sample IDs.
    assert list(islice(data.examples('validation',1,7),16))==list(islice(data.examples('validation',99,999),16))
    report=dict(sample=asdict(sample),window_beats=[start,end],
                raw_roundtrip='all track event payloads, ticks and ordering identical',
                sample_counts_checked=counts,dataset=data.summary,
                export_policy='score-coordinate previews at implicit 120 BPM; source_roundtrip preserves original tempo; boundary fragments may be re-attacked in standalone previews',
                tokenizer_status='not implemented; raw same-pitch overlap is retained and requires an explicit future piano-roll policy')
    (args.out/'sample.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'README.md').write_text(f'''# POP909 real-data sample

Source song: {sid}; validation sample `{sample.sample_id}`.
Window: {start}–{end} annotation beats. B: {sample.context.start}–{sample.context.end}.

- window_original.mid: complete score window.
- window_masked.mid: visible A/C only, no notes inside B.
- B_target.mid: clean training target, time relative to B.
- source_roundtrip.mid: full original MIDI with event-preserving read/write.
- sample.json: notes, role mapping, four boundary tie sets, manifest and verification results.

Window previews use annotation coordinates and default 120 BPM; they do not preserve the original expressive tempo.
Only source_roundtrip.mid preserves the raw source event timeline. A note crossing the gap has visible fragments
on either side; standalone preview fragments may re-attack. This is not the final generated-MIDI merger.
No model, tokenizer or chord condition was used.
''')
    print(json.dumps(dict(song_id=sid,sample_id=sample.sample_id,notes_original=len(original),
                         notes_visible=len(masked),notes_target=len(target),checked_samples=counts,
                         source_roundtrip='passed',out=str(args.out)),indent=2))


if __name__=='__main__':
    main()
