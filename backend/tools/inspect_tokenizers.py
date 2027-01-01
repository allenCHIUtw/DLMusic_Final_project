"""Compare two tokenizers on fixed POP909 validation windows; no model or optimizer."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hum2edit.adapters.context import TrackMelodyExtractor
from hum2edit.adapters.datasets import Pop909DataModule
from hum2edit.adapters.midi import MidoMidiIO
from hum2edit.adapters.tokenizer import GridTokenizer, PR_SPEC, ROLL_SPEC, vocabulary
from hum2edit.cli import load_config
from hum2edit.domain import Encoded, MidiDocument


def note_key(note,*,quantized=False):
    start=round(note.start*4) if quantized else round(note.start*4,7)
    end=max(start+1,round((note.start+note.duration)*4)) if quantized else round((note.start+note.duration)*4,7)
    return note.pitch,start,end


def score(reference,result,duration):
    limit=round(duration*4)
    # Include quantization-induced onset removal/clipping in the reference definition.
    expected=[(n.pitch,s,min(limit,e)) for n in reference
              for _,s,e in [note_key(n,quantized=True)] if s<limit]
    actual=[note_key(n) for n in result]
    matched=sum((Counter(expected)&Counter(actual)).values())
    va,vb=defaultdict(list),defaultdict(list)
    for n in reference:
        p,s,e=note_key(n,quantized=True)
        if s<limit:
            va[p,s,min(limit,e)].append(n.velocity)
    for n in result:
        vb[note_key(n)].append(n.velocity)
    errors=[abs(a-b) for key in va.keys()&vb.keys()
            for a,b in zip(sorted(va[key]),sorted(vb[key]))]
    return dict(reference_notes=len(reference),quantized_reference_notes=len(expected),
                decoded_notes=len(result),exact_pitch_timing_matches=matched,
                velocity_abs_error=sum(errors),velocity_matches=len(errors))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/pipeline.json')
    parser.add_argument('--samples',type=int,default=32)
    parser.add_argument('--out',type=Path,default=Path('artifacts/tokenizers'))
    args=parser.parse_args()
    if args.samples<=0:
        parser.error('--samples must be positive')
    _,config=load_config(args.config);data=Pop909DataModule();data.prepare(config)
    tokenizer=GridTokenizer();extractor=TrackMelodyExtractor();summaries={};results=[]
    args.out.mkdir(parents=True,exist_ok=True)
    for spec in (PR_SPEC,ROLL_SPEC):
        total=Counter();stats=Counter();failures=[]
        for i,sample in enumerate(islice(data.examples('validation'),args.samples)):
            # Clean melody is an explicit oracle condition only for codec diagnostics.
            condition=extractor.extract(sample.target)
            encoded=tokenizer.encode_training(sample,condition,spec)
            inputs=encoded.condition.values
            copy=inputs.music.copy();copy[inputs.target_mask]=encoded.labels[inputs.target_mask]
            try:
                decoded=tokenizer.decode(Encoded(replace(inputs,music=copy),inputs.valid_mask,spec),sample.target.duration)
            except Exception as exc:
                failures.append(dict(sample_id=sample.sample_id,error=str(exc)));continue
            row=score(sample.target.notes,decoded.notes,sample.target.duration)
            total.update(row);stats.update(encoded.diagnostics)
            results.append(dict(sample_id=sample.sample_id,spec=asdict(spec),metrics=row,diagnostics=encoded.diagnostics))
            # Confirm target edits cannot alter inference inputs with a fixed condition.
            changed=replace(sample,target=replace(sample.target,notes=tuple(
                replace(n,pitch=(n.pitch+1)%128) for n in sample.target.notes)))
            other=tokenizer.encode_training(changed,condition,spec)
            assert np.array_equal(inputs.music,other.condition.values.music)
            assert np.array_equal(inputs.humming,other.condition.values.humming)
            if i==0:
                stem='pr' if spec==PR_SPEC else 'roll'
                np.savez_compressed(args.out/f'{stem}_example.npz',inputs=inputs.music,labels=encoded.labels,
                    humming=inputs.humming,valid_mask=inputs.valid_mask,target_mask=inputs.target_mask,
                    supervision_mask=encoded.supervision_mask,metric_mask=encoded.metric_mask)
                io=MidoMidiIO(note_overlap='fifo',global_conflicts='last')
                io.write(MidiDocument(decoded.notes,(0,sample.target.duration),track_roles=decoded.track_roles),args.out/f'{stem}_decoded_B.mid')
                io.write(MidiDocument(sample.target.notes,(0,sample.target.duration),track_roles=sample.target.track_roles),args.out/'reference_B.mid')
        precision=total['exact_pitch_timing_matches']/total['decoded_notes'] if total['decoded_notes'] else 0
        recall=total['exact_pitch_timing_matches']/total['quantized_reference_notes'] if total['quantized_reference_notes'] else 0
        summaries[spec.representation]=dict(totals=dict(total),precision=precision,recall=recall,
                f1=2*precision*recall/(precision+recall) if precision+recall else 0,
                velocity_mae_on_exact_matches=total['velocity_abs_error']/total['velocity_matches'] if total['velocity_matches'] else None,
                vocabulary=vocabulary(spec),diagnostics=dict(stats),failures=failures)
    report=dict(samples_requested=args.samples,split='validation',manifest=str(data.manifest_path),
        fingerprint=data.manifest['fingerprint'],
        policy='Labels copied into masked B for codec-only round-trip. Clean-melody oracle condition. No model, optimizer, simulation or generation-quality claim.',
        metric='Exact multiset pitch+onset+offset on 1/16 grid, ignoring role/velocity. Compared against quantized raw B, BEFORE roll overlap normalization.',
        branches=summaries,per_sample=results)
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))
    if any(v['failures'] for v in summaries.values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
