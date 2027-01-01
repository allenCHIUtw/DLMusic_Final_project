"""POP909 indexing and raw note batches, shared by both representations.

The manifest fixes source fingerprints and groups before window sampling.
No chord labels are loaded as conditions; no tokenization or optimizer data from HumTrans.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from itertools import islice

from hum2edit.domain import (BarRange, Batch, DatasetSplits, MidiDocument, PipelineError,
                             TrackRole, TrainingConfig, TrainingExample)
from hum2edit.workflows import write_json
from .context import BeatContextBuilder
from .midi import MidoMidiIO

VERSION = 'pop909-notes-v3'
ROLES = ('MELODY', 'BRIDGE', 'PIANO')


def stable_seed(*parts):
    return int.from_bytes(sha256(json.dumps(parts,separators=(',',':')).encode()).digest()[:8],'big')


def source_files(folder):
    paths = [folder/f'{folder.name}.mid',folder/'beat_midi.txt']
    paths += [p for p in (folder/'chord_midi.txt',folder/'key_audio.txt') if p.is_file()]
    paths += sorted((folder/'versions').glob('*.mid'))
    for p in paths:
        if not p.is_file():
            raise PipelineError(f'Missing source file: {p}')
    return {str(p.relative_to(folder)):sha256(p.read_bytes()).hexdigest() for p in paths}


def beat_rows(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 3:
            raise PipelineError('Expected three columns in beat_midi.txt')
        seconds, beat, downbeat = map(float,parts)
        if not isfinite(seconds) or seconds < 0 or beat not in (0,1) or downbeat not in (0,1):
            raise PipelineError('Invalid POP909 beat annotation')
        if rows and seconds <= rows[-1][0]:
            raise PipelineError('Non-increasing beat annotation')
        rows.append((seconds,beat,downbeat))
    if len(rows) < 2:
        raise PipelineError('Not enough beat annotations')
    return rows


def _interpolate(value, knots):
    # Explicit extrapolation allows recording notes clipped at the annotation extent.
    i = min(max(bisect_right(knots,value)-1,0),len(knots)-2)
    return i+(value-knots[i])/(knots[i+1]-knots[i])


@dataclass(frozen=True)
class PopSong:
    document: MidiDocument
    segments: tuple[tuple[int,int], ...]  # bar-edge indices, complete consecutive 4-beat intervals
    melody_onsets: tuple[float, ...]
    melody_signature: str
    clipped_notes: int
    dropped_notes: int
    midi_meters: tuple[tuple[int,int], ...]
    diagnostics: tuple[str, ...]


def load_song(folder: Path, midi=None) -> PopSong:
    raw = (midi or MidoMidiIO(note_overlap="fifo", global_conflicts="last")).read(folder/f'{folder.name}.mid')
    names = raw.source_data.track_names
    mapping = tuple(TrackRole(i,name) for i,name in enumerate(names) if name in ROLES)
    if Counter(r.role for r in mapping) != Counter(ROLES):
        raise PipelineError('Expected exactly one MELODY, BRIDGE and PIANO track')
    allowed = {r.track for r in mapping}
    if any(n.track not in allowed for n in raw.notes):
        raise PipelineError('Unrecognized note-bearing track')
    rows = beat_rows(folder/'beat_midi.txt')
    times = [r[0] for r in rows]
    down = [i for i,r in enumerate(rows) if r[2]]
    if len(down) < 2:
        raise PipelineError('Not enough downbeats')
    counts = Counter(b-a for a,b in zip(down,down[1:]))
    dominant = min(counts,key=lambda x:(-counts[x],x))
    if dominant != 4:
        raise PipelineError(f'Dominant annotated bar length is {dominant}, not four beats')
    segments, start = [], None
    for i,(a,b) in enumerate(zip(down,down[1:])):
        if b-a == 4:
            if start is None:
                start=i
        elif start is not None:
            segments.append((start,i));start=None
    if start is not None:
        segments.append((start,len(down)-1))
    if not segments:
        raise PipelineError('No complete consecutive four-beat bars')
    notes, clipped, dropped, onsets = [], 0, 0, []
    melody_track = next(r.track for r in mapping if r.role == 'MELODY')
    for n in raw.notes:
        s = _interpolate(raw.source_data.beat_to_seconds(n.start),times)
        e = _interpolate(raw.source_data.beat_to_seconds(n.start+n.duration),times)
        lo,hi = max(float(down[0]),s),min(float(down[-1]),e)
        if hi-lo <= 1e-9:
            dropped+=1;continue
        clipped += int(abs(s-lo)>1e-8 or abs(e-hi)>1e-8)
        notes.append(replace(n,start=lo,duration=hi-lo))
        if n.track == melody_track and s >= down[0] and s < down[-1]:
            onsets.append(s)
    if not onsets:
        raise PipelineError('No melody onsets in complete annotation extent')
    # Exact fingerprint at grid resolution, invariant to global transposition/start offset.
    mel = sorted((n for n in notes if n.track == melody_track),key=lambda n:(n.start,n.pitch,n.duration))
    origin, pitch = mel[0].start,mel[0].pitch
    signature = [(round((n.start-origin)*4),round(n.duration*4),n.pitch-pitch) for n in mel]
    digest = sha256(json.dumps(signature,separators=(',',':')).encode()).hexdigest()
    # Training-score view has annotation coordinates, so do not attach the raw-tick snapshot.
    doc = MidiDocument(tuple(sorted(notes,key=lambda n:(n.start,n.track,n.pitch))),tuple(map(float,down)),
                       track_roles=mapping)
    return PopSong(doc,tuple(segments),tuple(onsets),digest,clipped,dropped,
                   tuple((m.numerator,m.denominator) for m in raw.source_data.meter_map),raw.source_data.diagnostics)


class Pop909DataModule:
    version = VERSION
    manifest_name = 'pop909_manifest_v3.json'
    sample_namespace = 'pop909'
    timing_description = 'beat_midi.txt quarter-note annotation index; complete 4-beat intervals only'

    def _sources(self):
        return sorted(p for p in self.root.iterdir() if p.is_dir() and p.name.isdigit())

    def _source_files(self, path):
        return source_files(path)

    def _read_song(self, path):
        return load_song(path, self.midi)

    def __init__(self, midi=None, context_builder=None):
        self.midi = midi or MidoMidiIO(note_overlap="fifo", global_conflicts="last")
        self.context_builder = context_builder or BeatContextBuilder()
        self.manifest = None
        self.windows = {}
        self._song = lru_cache(maxsize=1024)(self._load_song)

    def prepare(self, config: TrainingConfig) -> DatasetSplits:
        self.config = config
        options = config.adapter_options
        from .chords import ChordConfig
        if ChordConfig.from_options(options).enabled and self.sample_namespace != "pop909-cl":
            raise PipelineError("Chord conditions currently require POP909-CL")
        cache_size = _positive(options.get('song_cache_size', 1024), 'song_cache_size')
        self._song.cache_clear()
        self._song = lru_cache(maxsize=cache_size)(self._load_song)
        limits = options.get('max_windows_per_split', {})
        if (not isinstance(limits, dict) or set(limits) - {'train', 'validation', 'test'}
                or any(type(v) is not int or v <= 0 for v in limits.values())):
            raise PipelineError('max_windows_per_split must map split names to positive integers (smoke tests only)')
        self.limits = dict(limits)
        self.root = config.data_root.resolve()
        self.window_bars = _positive(options.get('window_bars',16),'window_bars')
        self.hop = _positive(options.get('hop',4),'hop')
        self.batch_size = _positive(options.get('batch_size',8),'batch_size')
        self.mask_bars = tuple(options.get('mask_bars',(2,4)))
        if not self.mask_bars or any(type(x) is not int or x<=0 or x+2>self.window_bars for x in self.mask_bars):
            raise PipelineError('mask_bars must leave at least one visible bar on each side')
        split_seed = options.get('split_seed',0)
        if type(split_seed) is not int or split_seed < 0:
            raise PipelineError('split_seed must be a nonnegative integer')
        self.manifest_path = Path(options.get('manifest_path',self.root.parent/self.manifest_name)).resolve()
        folders = self._sources()
        if not folders:
            raise PipelineError(f'No POP909 song folders: {self.root}')
        files = {p.stem:self._source_files(p) for p in folders}
        fingerprint = sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        ledger = None
        if options.get('split_manifest') is not None:
            ledger = json.loads(Path(options['split_manifest']).read_text())
            if (ledger.get('version') != self.version or ledger.get('fingerprint') != fingerprint
                    or ledger.get('split_seed') != split_seed):
                raise PipelineError('Fixed split ledger does not match data/version/seed')
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text())
            if (manifest.get('version') != self.version or manifest.get('fingerprint') != fingerprint
                    or manifest.get('split_seed') != split_seed):
                raise PipelineError('Dataset/split policy changed; refusing stale manifest. Use a new manifest_path.')
        else:
            records = []
            for p in folders:
                row = dict(song_id=p.stem,files=files[p.stem],group_id=p.stem,
                           versions=sorted(k for k in files[p.stem] if k.startswith('versions/')))
                try:
                    song = self._read_song(p)
                    row.update(status='included',bar_edges=song.document.bar_edges,segments=song.segments,
                               melody_onsets=song.melody_onsets,melody_signature=song.melody_signature,
                               note_count=len(song.document.notes),clipped_notes=song.clipped_notes,
                               dropped_notes=song.dropped_notes,midi_meters=song.midi_meters,
                               diagnostics=dict(Counter(x.split(':')[0] for x in song.diagnostics)))
                except (PipelineError,ValueError,OSError) as exc:
                    row.update(status='excluded',reason=str(exc))
                records.append(row)
            # Union groups with an identical MIDI (including versions) or exact melody fingerprint.
            parent = {r['song_id']:r['song_id'] for r in records}
            def find(x):
                while parent[x]!=x:
                    x=parent[x]
                return x
            seen = {}
            for row in records:
                keys = ['midi:'+v for k,v in row['files'].items() if k.endswith('.mid')]
                if row['status']=='included':
                    keys.append('melody:'+row['melody_signature'])
                for key in keys:
                    if key in seen:
                        a,b=find(row['song_id']),find(seen[key]);parent[max(a,b)]=min(a,b)
                    else:
                        seen[key]=row['song_id']
            for row in records:
                row['group_id']=find(row['song_id'])
            groups=sorted({r['group_id'] for r in records if r['status']=='included'})
            if len(groups)<3:
                raise PipelineError('Need at least three usable song groups for disjoint splits')
            random.Random(split_seed).shuffle(groups)
            count=max(1,len(groups)//10)
            assignment={g:('validation' if i<count else 'test' if i<2*count else 'train') for i,g in enumerate(groups)}
            if ledger is not None:
                assignment=ledger['assignments']
                if set(assignment)!=set(groups) or any(x not in ('train','validation','test') for x in assignment.values()):
                    raise PipelineError('Invalid fixed split ledger group coverage')
            for row in records:
                row['split']=assignment.get(row['group_id']) if row['status']=='included' else None
            manifest=dict(version=self.version,fingerprint=fingerprint,split_seed=split_seed,
                          grouping='song parent + identical canonical/version MIDI + exact transposition-invariant quantized melody',
                          timing=self.timing_description,records=records)
            write_json(self.manifest_path,manifest)
            manifest=json.loads(self.manifest_path.read_text())
        self._validate_manifest(manifest,files)
        if ledger is not None:
            actual={r['group_id']:r['split'] for r in manifest['records'] if r['status']=='included'}
            if actual != ledger.get('assignments'):
                raise PipelineError('Manifest assignments differ from fixed split ledger')
        self.manifest=manifest
        self.records={r['song_id']:r for r in manifest['records'] if r['status']=='included'}
        self._song.cache_clear()
        self.windows={split:[] for split in ('train','validation','test')}
        for sid,row in self.records.items():
            for seg_start,seg_end in row['segments']:
                for b in range(seg_start,seg_end-self.window_bars+1,self.hop):
                    choices=[]
                    for length in self.mask_bars:
                        starts=[a for a in range(1,self.window_bars-length)
                                if bisect_left(row['melody_onsets'],row['bar_edges'][b+a])
                                < bisect_left(row['melody_onsets'],row['bar_edges'][b+a+length])]
                        if starts:
                            choices.append((length,tuple(starts)))
                    if choices:
                        self.windows[row['split']].append((sid,b,tuple(choices)))
        if any(not v for v in self.windows.values()):
            raise PipelineError('No valid windows in one or more splits; check sampling policy and exclusions')
        splits=DatasetSplits(*(tuple(sorted(s for s,r in self.records.items() if r['split']==name))
                               for name in ('train','validation','test')))
        splits.validate()
        summary=dict(manifest=str(self.manifest_path),fingerprint=fingerprint,
                     included=len(self.records),excluded=[dict(song_id=r['song_id'],reason=r['reason'])
                                                         for r in manifest['records'] if r['status']=='excluded'],
                     song_counts={k:len(getattr(splits,k)) for k in self.windows},
                     group_counts={k:len({r['group_id'] for r in self.records.values() if r['split']==k}) for k in self.windows},
                     resolution_counts=dict(sum((Counter(r['diagnostics']) for r in self.records.values()),Counter())),
                     window_counts={k:len(v) for k,v in self.windows.items()},
                     sampling=dict(window_bars=self.window_bars,mask_bars=self.mask_bars,hop=self.hop),
                     chords='disabled; annotations are fingerprinted, not model conditions')
        write_json(config.output_dir/'data_summary.json',summary)
        self.summary=summary
        return splits

    def _validate_manifest(self, manifest, files):
        rows=manifest.get('records',[])
        if len(rows)!=len(files) or {r['song_id'] for r in rows}!=set(files):
            raise PipelineError('Invalid manifest song coverage')
        groups={}
        for r in rows:
            if r.get('files')!=files[r['song_id']]:
                raise PipelineError('Manifest per-song fingerprints do not match sources')
            if r['status']=='included':
                if r.get('split') not in ('train','validation','test'):
                    raise PipelineError('Invalid manifest split')
                if r['group_id'] in groups and groups[r['group_id']]!=r['split']:
                    raise PipelineError('Song group crosses manifest splits')
                groups[r['group_id']]=r['split']

    def _song_path(self, sid):
        return self.root/sid

    def _load_song(self,sid):
        if self._source_files(self._song_path(sid)) != self.records[sid]['files']:
            raise PipelineError(f'Song changed after prepare: {sid}; rerun with a new manifest')
        return self._read_song(self._song_path(sid))

    def _example_context(self, window, gap):
        return self.context_builder.build(window, gap)

    def examples(self,split,epoch=0,seed=0):
        if self.manifest is None:
            raise PipelineError('Call prepare before sampling')
        if split not in self.windows:
            raise PipelineError('Unknown dataset split')
        items=list(self.windows[split])
        # Cached score views remain valid only while their sources match the
        # prepared manifest. Check each song once per traversal, including hits.
        for sid in sorted({sid for sid, _, _ in items}):
            if self._source_files(self._song_path(sid)) != self.records[sid]['files']:
                raise PipelineError(f'Song changed after prepare: {sid}; rerun with a new manifest')
        if split=='train':
            random.Random(stable_seed(seed,epoch,'order')).shuffle(items)
        for sid,b,choices in items:
            window_id=f'{self.sample_namespace}:{sid}:bar{b}:n{self.window_bars}'
            rng=random.Random(stable_seed(seed if split=='train' else self.manifest['split_seed'],
                                          epoch if split=='train' else 0,window_id,'gap'))
            length,starts=rng.choice(choices);a=rng.choice(starts)
            doc=self._song(sid).document
            edges=doc.bar_edges[b:b+self.window_bars+1]
            window=replace(doc,bar_edges=edges)
            gap=BarRange(a,a+length)
            yield TrainingExample(self._example_context(window,gap),self.context_builder.target(window,gap),
                                  sample_id=f'{window_id}:gap{a}+{length}',song_id=sid,
                                  group_id=self.records[sid]['group_id'])

    def batches(self,split,epoch,seed):
        pending=[]
        examples = self.examples(split,epoch,seed)
        if split in self.limits:
            examples = islice(examples, self.limits[split])
        for sample in examples:
            pending.append(sample)
            if len(pending)==self.batch_size:
                yield Batch(tuple(pending),len(pending));pending=[]
        if pending:
            yield Batch(tuple(pending),len(pending))


def _positive(value,name):
    if type(value) is not int or value<=0:
        raise PipelineError(f'{name} must be a positive integer')
    return value
