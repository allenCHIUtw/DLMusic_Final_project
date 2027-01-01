"""Two versioned grid codecs. No torch, model, hidden-label conditioning or MIDI I/O."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from math import isclose, isfinite

import numpy as np

from hum2edit.domain import (Encoded, HummingCondition, Melody, ModelSpec, MusicContext, Note, NoteTie,
                             PipelineError, Segment, TrackRole, TrainingExample)

PR_SPEC = ModelSpec('grid16-four-stream-v2','masked-prediction','v3-ah-bidirectional')
ROLL_SPEC = ModelSpec('grid16-multitrack-state-v1','masked-prediction','grid16-roll-bidirectional')
ROLES = ('MELODY','BRIDGE','PIANO')
PR_OUT = np.array([130,130,4096,9],dtype=np.int64)
PR_MASK, PR_PAD = PR_OUT, PR_OUT+1
ROLL_STORAGE_CLASSES = np.array([3,9],dtype=np.int64)
ROLL_PREDICTION_CLASSES = np.array([3,8],dtype=np.int64)
ROLL_MASK, ROLL_PAD = ROLL_STORAGE_CLASSES, ROLL_STORAGE_CLASSES+1
OFF, ONSET, SUSTAIN, HOLD, REST, NO_VEL = 0, 1, 2, 128, 129, 8


@dataclass(frozen=True)
class GridLayout:
    window_start: float
    gap_start: int
    gap_end: int
    steps: int
    track_roles: tuple[TrackRole, ...]
    channels: tuple[int, ...]
    known_roles: tuple[bool, ...]
    left_notes: tuple[Note, ...]  # visible A fragments only
    right_ties: tuple[NoteTie, ...]  # visible C continuation identities only
    # Visible boundary notes selected BEFORE token transposition; no B labels.
    pr_left_notes: tuple[Note | None, Note | None] | None = None


@dataclass(frozen=True)
class GridInputs:
    music: np.ndarray
    humming: np.ndarray  # (T,3): relative semitone pitch, voiced, onset
    valid_mask: np.ndarray  # (T,), independent of silence
    target_mask: np.ndarray  # (T,), B only, independent of padding
    layout: GridLayout
    diagnostics: dict[str,int]
    chords: np.ndarray | None = None  # (T,12), external pitch-class conditions only
    chord_available: np.ndarray | None = None  # (T,), unknown != known no-chord


@dataclass(frozen=True)
class TrainingTokens:
    condition: Encoded  # GridInputs only, never labels
    labels: np.ndarray  # PAD outside B; never an input to forward/generate
    supervision_mask: np.ndarray  # same shape as labels; velocity only at ONSET
    metric_mask: np.ndarray  # HumTrans melody-only evaluation, zero optimizer supervision
    diagnostics: dict[str,int]  # label-side statistics must not enter condition
    sample_id: str
    humming_metadata: dict = field(default_factory=dict)  # audit only, never model input


@dataclass(frozen=True)
class QuantizedNote:
    note: Note
    start: int
    end: int
    tied: bool


def velocity_bin(value):
    return min(7,max(0,(round(float(value))-1)//16))


def velocity_center(value):
    return 16*int(value)+8


def transpose_pr_tokens(tokens, shift):
    """Transpose valid PR tokens, preserving HOLD/REST/velocity and stream roles."""
    if type(shift) is not int or abs(shift)>127:
        raise PipelineError('Token transposition must be an integer within -127..127')
    values=np.asarray(tokens)
    if (values.shape[-1:]!=(4,) or not np.issubdtype(values.dtype,np.integer)
            or np.any(values<0) or np.any(values>=PR_OUT)):
        raise PipelineError('Transpose only valid PR tokens, excluding MASK/PAD')
    out=values.copy()
    for k in (0,1):
        onset=out[...,k]<HOLD
        pitches=out[...,k][onset]+shift
        if np.any((pitches<0)|(pitches>127)):
            raise PipelineError('Token transposition exceeds MIDI pitch range')
        out[...,k][onset]=pitches
    r=shift%12
    h=out[...,2]
    out[...,2]=((h<<r)|(h>>(12-r)))&0xFFF
    return out


def _grid_length(beats):
    if not isfinite(beats) or beats <= 0 or not isclose(beats*4,round(beats*4),abs_tol=1e-7):
        raise PipelineError('Window/gap boundaries must align to quarter-beat grid')
    return round(beats*4)


def _quantize(segment):
    count=_grid_length(segment.duration)
    ties=Counter(segment.ties_in)
    out=[];diagnostics=Counter()
    for note in sorted(segment.notes,key=lambda n:(n.start,n.track,n.channel,n.pitch)):
        if note.start+note.duration > segment.duration+1e-8:
            raise PipelineError('Note exceeds segment duration')
        start,end=round(note.start*4),round((note.start+note.duration)*4)
        if start>=count:
            diagnostics['onsets_rounded_outside']+=1;continue
        end=min(count,max(start+1,end))
        key=NoteTie.of(note)
        tied=abs(note.start)<1e-8 and ties[key]>0
        if tied:
            ties[key]-=1
        out.append(QuantizedNote(note,start,end,tied))
    return out,diagnostics


def _role_map(roles):
    mapping={}
    for role in roles:
        if role.role not in ROLES or role.role in mapping or role.track in mapping.values():
            raise PipelineError('Expected unique MELODY/BRIDGE/PIANO track roles')
        mapping[role.role]=role.track
    if 'MELODY' not in mapping:
        raise PipelineError('Explicit MELODY role required')
    return mapping


def _encode_pr(segment):
    notes,diag=_quantize(segment);mapping=_role_map(segment.track_roles)
    size=_grid_length(segment.duration)
    grid=np.zeros((size,4),dtype=np.int64);grid[:,:2]=REST;grid[:,3]=NO_VEL
    if any(n.note.track not in mapping.values() for n in notes):
        raise PipelineError('Note has no track role')
    melody=[n for n in notes if n.note.track==mapping['MELODY']]
    acc=[n for n in notes if n.note.track in {v for k,v in mapping.items() if k!='MELODY'}]
    acc.sort(key=lambda n:(ROLES.index(next(r.role for r in segment.track_roles if r.track==n.note.track)),n.note.start))
    bass_onsets={}
    for col,candidates,highest in [(0,melody,True),(1,[n for n in acc if n.note.pitch<55],False)]:
        onset={}
        for n in candidates:
            prev=onset.get(n.start)
            if (prev is None or (prev.tied and not n.tied)
                    or (prev.tied == n.tied and
                        (n.note.pitch>prev.note.pitch if highest else n.note.pitch<prev.note.pitch))):
                onset[n.start]=n
        diag['monophonic_onset_collisions']+=len(candidates)-len(onset)
        for start,n in sorted(onset.items()):
            grid[start:n.end,col]=HOLD
            grid[n.end:,col]=REST
            if not n.tied:
                grid[start,col]=n.note.pitch
        if col==1:
            bass_onsets=onset
    used=set();velocities=defaultdict(list)
    # PR traverses BRIDGE then PIANO; preserve that order for equal-pitch bass ties.
    for n in acc:
        if n.tied:
            continue  # a clipped sustain is not a new harmony/velocity onset
        s=n.start;velocities[s].append(n.note.velocity)
        if s in bass_onsets and bass_onsets[s].note.pitch==n.note.pitch and s not in used:
            used.add(s);continue
        grid[s,2] |= 1<<(n.note.pitch%12)
    for n in melody:
        if not n.tied:
            velocities[n.start].append(n.note.velocity)
    for s,values in velocities.items():
        grid[s,3]=velocity_bin(np.mean(values))
    return grid,dict(diag)


def _encode_roll(segment):
    notes,diag=_quantize(segment);mapping=_role_map(segment.track_roles)
    size=_grid_length(segment.duration)
    grid=np.zeros((size,3,128,2),dtype=np.int64);grid[...,1]=NO_VEL
    grouped=defaultdict(list)
    channels=defaultdict(set)
    for n in notes:
        role=next((ROLES.index(k) for k,v in mapping.items() if v==n.note.track),None)
        if role is None:
            raise PipelineError('Note has no track role')
        channels[role].add(n.note.channel)
        grouped[role,n.note.pitch].append(n)
    if any(len(values)>1 for values in channels.values()):
        raise PipelineError('Piano roll does not merge different channels within one role')
    for (role,pitch),values in grouped.items():
        winners={}
        for n in sorted(values,key=lambda n:(n.start,n.note.start,n.note.velocity,n.end)):
            if n.start in winners:
                diag['same_cell_onset_collisions']+=1
            winners[n.start]=n  # latest actual onset, then higher velocity, then longer duration
        ordered=sorted(winners.values(),key=lambda n:n.start)
        for i,n in enumerate(ordered):
            end=n.end
            if i+1<len(ordered) and ordered[i+1].start<end:
                diag['same_pitch_truncations']+=1
                end=ordered[i+1].start
            grid[n.start:end,role,pitch,0]=SUSTAIN
            if not n.tied:
                grid[n.start,role,pitch,0]=ONSET
                grid[n.start,role,pitch,1]=velocity_bin(n.note.velocity)
    return grid,dict(diag)


def _shift_segment(notes,start,end,ties,roles):
    return Segment(tuple(Note(n.pitch,n.start-start,n.duration,n.velocity,n.track,n.channel) for n in notes),
                   end-start,ties_in=ties,track_roles=roles)


def _humming(melody,steps):
    if not isclose(melody.duration*4,steps,abs_tol=1e-7):
        raise PipelineError('Humming duration does not match B')
    from .humming import clean_melody_tokens, condition_features
    if isinstance(melody, HummingCondition):
        return condition_features(melody)
    from .humming_core import token_notes, hum_features
    tokens, lead = clean_melody_tokens(melody)
    pitch = np.full(steps, np.nan)
    onset = np.zeros(steps, dtype=bool)
    for start, end, value, has_onset in token_notes(tokens, lead):
        pitch[start:end] = value
        onset[start] = has_onset
    return hum_features(pitch, onset)


class GridTokenizer:
    """Dispatch by full ModelSpec; pads music without confusing PAD with OFF/REST."""
    def __init__(self,*,pad_to=None):
        if pad_to is not None and (type(pad_to) is not int or pad_to<=0):
            raise ValueError('pad_to must be a positive integer')
        self.pad_to=pad_to

    @staticmethod
    def _kind(spec):
        if spec==PR_SPEC:
            return 'pr'
        if spec==ROLL_SPEC:
            return 'roll'
        raise PipelineError(f'Unsupported tokenizer ModelSpec: {spec}')

    def encode(self,context: MusicContext,melody: Melody | HummingCondition,spec: ModelSpec) -> Encoded:
        kind=self._kind(spec)
        if context.window_start is None or context.window_end is None:
            raise PipelineError('Explicit context window bounds required; never infer bounds from labels')
        mapping=_role_map(context.track_roles)
        steps=_grid_length(context.window_end-context.window_start)
        lo=round((context.start-context.window_start)*4)
        if not isclose((context.start-context.window_start)*4,lo,abs_tol=1e-7):
            raise PipelineError('Gap start must align to grid')
        hi=lo+_grid_length(context.end-context.start)
        if not 0<=lo<hi<=steps:
            raise PipelineError('Gap exceeds context window')
        padded=self.pad_to or steps
        if padded<steps:
            raise PipelineError('pad_to shorter than window')
        channels=[]
        for i,role in enumerate(ROLES):
            observed={n.channel for n in context.before+context.after if n.track==mapping.get(role)}
            if len(observed)>1:
                raise PipelineError('Multiple channels within a role require a separate representation')
            channels.append(next(iter(observed)) if observed else i)
        layout=GridLayout(context.window_start,lo,hi,steps,context.track_roles,tuple(channels),
                          tuple(r in mapping for r in ROLES),
                          tuple(n for n in context.before if NoteTie.of(n) in context.ties_before),context.ties_after)
        shape=(padded,4) if kind=='pr' else (padded,3,128,2)
        pad,mask=(PR_PAD,PR_MASK) if kind=='pr' else (ROLL_PAD,ROLL_MASK)
        music=np.empty(shape,dtype=np.int64);music[:]=pad
        valid=np.arange(padded)<steps
        target=(np.arange(padded)>=lo)&(np.arange(padded)<hi)
        diagnostics=Counter()
        codec=_encode_pr if kind=='pr' else _encode_roll
        for notes,start,end,ties,begin,finish in [
                (context.before,context.window_start,context.start,context.window_ties_in,0,lo),
                (context.after,context.end,context.window_end,context.ties_after,hi,steps)]:
            if finish>begin:
                tokens,stats=codec(_shift_segment(notes,start,end,ties,context.track_roles))
                music[begin:finish]=tokens;diagnostics.update(stats)
            elif notes:
                raise PipelineError('Visible notes in an empty context interval')
        music[lo:hi]=mask
        if kind=='roll':
            for role,known in enumerate(layout.known_roles):
                if not known:
                    music[:steps,role]=ROLL_MASK
        elif not all(layout.known_roles):
            music[:steps,1:]=PR_MASK[1:]
        humming=np.zeros((padded,3),dtype=np.float32)
        humming[lo:hi]=_humming(melody,hi-lo)
        from .chords import grid_chords
        chords, available = grid_chords(context, padded, lo, hi)
        values=GridInputs(music,humming,valid,target,layout,dict(diagnostics),chords,available)
        return Encoded(values,valid,spec)

    def encode_training(self,example: TrainingExample,humming: Melody | HummingCondition,spec: ModelSpec) -> TrainingTokens:
        condition=self.encode(example.context,humming,spec)
        inputs=condition.values;kind=self._kind(spec)
        if example.target.track_roles!=example.context.track_roles:
            raise PipelineError('Target/context role metadata mismatch')
        codec=_encode_pr if kind=='pr' else _encode_roll
        target,diagnostics=codec(example.target)
        lo,hi=inputs.layout.gap_start,inputs.layout.gap_end
        labels=np.empty_like(inputs.music);labels[:]=PR_PAD if kind=='pr' else ROLL_PAD
        labels[lo:hi]=target
        metric=np.zeros_like(labels,dtype=bool)
        if kind=='pr':
            metric[lo:hi]=True
        else:
            metric[lo:hi,...,0]=True
            metric[lo:hi,...,1]=target[...,0]==ONSET
        if example.source=='humtrans':
            # Only melody ground truth exists; accompaniment/velocity are not negative labels.
            metric[:]=False
            if kind=='pr':
                metric[lo:hi,0]=True;labels[lo:hi,1:]=PR_PAD[1:]
            else:
                metric[lo:hi,0,:,0]=True
                labels[lo:hi,1:]=ROLL_PAD
                labels[lo:hi,0,:,1]=ROLL_PAD[1]
        elif not all(inputs.layout.known_roles):
            raise PipelineError('POP909 supervision requires all three explicit roles')
        supervised=metric.copy() if example.source=='pop909' else np.zeros_like(metric)
        metadata = ({key: getattr(humming, key) for key in
                     ('source', 'parameter_source', 'parameter_sha256', 'seed', 'sigma')}
                    if isinstance(humming, HummingCondition) else {'source': 'aligned-melody'})
        return TrainingTokens(condition,labels,supervised,metric,diagnostics,example.sample_id,metadata)

    def encode_transposed_training(self,example,humming,spec,shift):
        """Encode shifted/scaled raw notes with roles assigned at original pitches.

        Humming is already built from the shifted melody. Undo pitch only for
        role assignment, then shift valid visible/target tokens independently.
        Never rotate MASK/PAD harmony bits or put target labels into inputs.
        """
        if spec!=PR_SPEC or example.source!='pop909':
            raise PipelineError('Role-preserving token transposition requires PR POP909 data')
        if type(shift) is not int or abs(shift)>127:
            raise PipelineError('Invalid token transposition')
        def unshift(values):
            return tuple(replace(n,pitch=n.pitch-shift) for n in values)
        context=example.context
        fields=('before','after','ties_before','ties_after','window_ties_in','window_ties_out')
        context=replace(context,**{name:unshift(getattr(context,name)) for name in fields})
        target=replace(example.target,**{name:unshift(getattr(example.target,name))
                                        for name in ('notes','ties_in','ties_out')})
        encoded=self.encode_training(replace(example,context=context,target=target),humming,spec)
        values=encoded.condition.values
        music,labels=values.music.copy(),encoded.labels.copy()
        visible=values.valid_mask&~values.target_mask
        music[visible]=transpose_pr_tokens(music[visible],shift)
        labels[values.target_mask]=transpose_pr_tokens(labels[values.target_mask],shift)
        def moved(n):
            return replace(n,pitch=n.pitch+shift) if n is not None else None
        layout=replace(values.layout,left_notes=tuple(moved(n) for n in values.layout.left_notes),
                       right_ties=tuple(moved(n) for n in values.layout.right_ties),
                       pr_left_notes=tuple(moved(_left_for(values.layout,role)) for role in ('MELODY','BASS')))
        values=replace(values,music=music,layout=layout)
        return replace(encoded,condition=replace(encoded.condition,values=values),labels=labels)

    def decode(self,generated: Encoded,duration: float) -> Segment:
        kind=self._kind(generated.spec)
        if not isinstance(generated.values,GridInputs):
            raise PipelineError('Expected GridInputs with explicit decoding layout')
        values=generated.values;layout=values.layout
        if _grid_length(duration)!=layout.gap_end-layout.gap_start:
            raise PipelineError('Decoded gap duration mismatch')
        lo,hi=layout.gap_start,layout.gap_end
        if (generated.valid_mask is None or not np.array_equal(generated.valid_mask,values.valid_mask)
                or not np.all(values.valid_mask[lo:hi])):
            raise PipelineError('Invalid generated padding mask')
        grid=values.music[lo:hi]
        expected=(hi-lo,4) if kind=='pr' else (hi-lo,3,128,2)
        output=PR_OUT if kind=='pr' else ROLL_STORAGE_CLASSES
        if grid.shape!=expected or not np.issubdtype(grid.dtype,np.integer) or np.any(grid<0) or np.any(grid>=output):
            raise PipelineError('Decoded B contains MASK/PAD or invalid classes')
        return _decode_pr(grid,layout,duration) if kind=='pr' else _decode_roll(grid,layout,duration)


def _left_for(layout,role,pitch=None):
    if layout.pr_left_notes is not None and role in ('MELODY','BASS') and pitch is None:
        return layout.pr_left_notes[0 if role=='MELODY' else 1]
    mapping=_role_map(layout.track_roles)
    tracks={mapping.get(role)} if role in ROLES else {v for k,v in mapping.items() if k!='MELODY'}
    values=[n for n in layout.left_notes if n.track in tracks and (pitch is None or n.pitch==pitch)
            and (role!='BASS' or n.pitch<55)]
    if not values:
        return None
    return max(values,key=lambda n:(n.start,-n.pitch if role=='BASS' else n.pitch))


def _decode_roll(grid,layout,duration):
    mapping=_role_map(layout.track_roles)
    notes=[];ties_in=[];ties_out=[]
    for r,role in enumerate(ROLES):
        if role not in mapping:
            continue
        for pitch in range(128):
            current=None
            for t in range(len(grid)+1):
                state=int(grid[t,r,pitch,0]) if t<len(grid) else OFF
                if t<len(grid) and ((state==ONSET and grid[t,r,pitch,1]==NO_VEL)
                                    or (state!=ONSET and grid[t,r,pitch,1]!=NO_VEL)):
                    raise PipelineError('Velocity must exist only at ONSET')
                if state==SUSTAIN:
                    if current is None:
                        lead=_left_for(layout,role,pitch) if t==0 else None
                        if lead is None:
                            raise PipelineError('Orphan SUSTAIN without visible boundary note')
                        current=(0,velocity_center(velocity_bin(lead.velocity)))
                        ties_in.append(NoteTie(pitch,mapping[role],layout.channels[r]))
                    continue
                if current is not None:
                    start,velocity=current
                    note=Note(pitch,start/4,(t-start)/4,velocity,mapping[role],layout.channels[r]);notes.append(note)
                    if t==len(grid) and NoteTie.of(note) in layout.right_ties:
                        ties_out.append(NoteTie.of(note))
                current=(t,velocity_center(grid[t,r,pitch,1])) if state==ONSET else None
    return Segment(tuple(sorted(notes,key=lambda n:(n.start,n.track,n.pitch))),duration,
                   tuple(ties_in),tuple(ties_out),layout.track_roles)


def _decode_pr(grid,layout,duration):
    notes=[];ties_in=[];ties_out=[]
    roles=(TrackRole(0,'MELODY'),TrackRole(1,'BASS'),TrackRole(2,'HARM'))
    original_roles=_role_map(layout.track_roles)
    for t,row in enumerate(grid):
        onset=row[0]<HOLD or row[1]<HOLD or row[2]!=0
        if bool(onset)!=(row[3]!=NO_VEL):
            raise PipelineError('PR velocity/onset inconsistency')
    for col,role in [(0,'MELODY'),(1,'BASS')]:
        current=None
        for t,tok in enumerate(list(grid[:,col])+[REST]):
            if tok==HOLD:
                if current is None:
                    lead=_left_for(layout,role) if t==0 else None
                    if lead is None:
                        raise PipelineError('Orphan HOLD without visible boundary note')
                    current=(0,lead.pitch,velocity_center(velocity_bin(lead.velocity)))
                    ties_in.append(NoteTie(lead.pitch,col,col))
                continue
            if current is not None:
                start,pitch,velocity=current
                note=Note(pitch,start/4,(t-start)/4,velocity,col,col);notes.append(note)
                if t==len(grid) and any(x.pitch==pitch and x.track in (
                        {original_roles['MELODY']} if col==0 else
                        {v for k,v in original_roles.items() if k!='MELODY'}) for x in layout.right_ties):
                    ties_out.append(NoteTie.of(note))
            current=(t,int(tok),velocity_center(grid[t,3])) if tok<HOLD else None
    onsets=np.flatnonzero(grid[:,2])
    for i,t in enumerate(onsets):
        end=min(int(onsets[i+1]) if i+1<len(onsets) else len(grid),int(t)+8)
        for pc in range(12):
            if int(grid[t,2]) & (1<<pc):
                notes.append(Note(55+(pc-55)%12,int(t)/4,(end-int(t))/4,velocity_center(grid[t,3]),2,2))
    return Segment(tuple(sorted(notes,key=lambda n:(n.start,n.track,n.pitch))),duration,
                   tuple(ties_in),tuple(ties_out),roles)


@dataclass(frozen=True)
class GridBatchInputs:
    music: np.ndarray
    humming: np.ndarray
    valid_mask: np.ndarray
    target_mask: np.ndarray
    layouts: tuple[GridLayout, ...]
    chords: np.ndarray | None = None
    chord_available: np.ndarray | None = None


@dataclass(frozen=True)
class TrainingTensorBatch:
    condition: Encoded
    labels: np.ndarray
    supervision_mask: np.ndarray
    metric_mask: np.ndarray
    sample_ids: tuple[str, ...]


def collate_training(samples: tuple[TrainingTokens, ...]) -> TrainingTensorBatch:
    """Stack variable-length examples, without forwarding labels to model inputs."""
    if not samples:
        raise PipelineError('Cannot collate an empty batch')
    spec=samples[0].condition.spec
    kind=GridTokenizer._kind(spec)
    if any(sample.condition.spec!=spec for sample in samples):
        raise PipelineError('Cannot mix representations in a tensor batch')
    size=max(len(s.condition.values.valid_mask) for s in samples)
    tail=(4,) if kind=='pr' else (3,128,2)
    shape=(len(samples),size)+tail
    pad=PR_PAD if kind=='pr' else ROLL_PAD
    music=np.empty(shape,dtype=np.int64);music[:]=pad
    labels=np.empty(shape,dtype=np.int64);labels[:]=pad
    valid=np.zeros((len(samples),size),dtype=bool)
    target=np.zeros_like(valid)
    humming=np.zeros((len(samples),size,3),dtype=np.float32)
    chords=np.zeros((len(samples),size,12),dtype=np.float32)
    available=np.zeros((len(samples),size),dtype=bool)
    supervision=np.zeros(shape,dtype=bool);metric=np.zeros(shape,dtype=bool)
    for i,sample in enumerate(samples):
        values=sample.condition.values;length=len(values.valid_mask)
        music[i,:length]=values.music;labels[i,:length]=sample.labels
        humming[i,:length]=values.humming;valid[i,:length]=values.valid_mask
        target[i,:length]=values.target_mask
        if values.chords is not None:
            chords[i,:length]=values.chords
            available[i,:length]=values.chord_available
        supervision[i,:length]=sample.supervision_mask;metric[i,:length]=sample.metric_mask
    inputs=GridBatchInputs(music,humming,valid,target,tuple(s.condition.values.layout for s in samples),chords,available)
    return TrainingTensorBatch(Encoded(inputs,valid,spec),labels,supervision,metric,tuple(s.sample_id for s in samples))


def vocabulary(spec: ModelSpec) -> dict:
    """Serializable preprocessing contract for future checkpoints, not trained weights."""
    kind=GridTokenizer._kind(spec)
    if kind=='pr':
        return dict(streams=['melody','bass','harmony','velocity'],steps_per_beat=4,
                    input_classes=(PR_PAD+1).tolist(),prediction_classes=PR_OUT.tolist(),
                    mask_ids=PR_MASK.tolist(),pad_ids=PR_PAD.tolist(),hold=HOLD,rest=REST,
                    harmony='12-bit onset pitch-class set; fixed G3-F#4 decode, max 8 steps',
                    bass_max_exclusive=55,velocity_bins=8)
    return dict(roles=list(ROLES),pitches=128,steps_per_beat=4,fields=['state','velocity'],
                input_classes=(ROLL_PAD+1).tolist(),prediction_classes=ROLL_PREDICTION_CLASSES.tolist(),
                mask_ids=ROLL_MASK.tolist(),pad_ids=ROLL_PAD.tolist(),
                off=OFF,onset=ONSET,sustain=SUSTAIN,no_velocity=NO_VEL,
                velocity_policy='predict 8 bins at ONSET only; derive NO_VEL elsewhere',
                overlap='latest onset truncates previous; no resumption',
                collision='latest actual onset, higher velocity, longer duration')
