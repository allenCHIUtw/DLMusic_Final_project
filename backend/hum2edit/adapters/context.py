"""Representation-independent visible context and clean target extraction."""
from dataclasses import replace

from hum2edit.domain import (BarRange, Melody, MidiDocument, MusicContext, NoteTie,
                             PipelineError, Segment)


def clip_notes(notes, start, end, *, relative=False):
    out = []
    for n in notes:
        lo, hi = max(start,n.start), min(end,n.start+n.duration)
        if hi-lo > 1e-9:
            out.append(replace(n,start=lo-start if relative else lo,duration=hi-lo))
    return tuple(out)


def crossing(notes, beat):
    return tuple(NoteTie.of(n) for n in notes if n.start < beat-1e-9 and n.start+n.duration > beat+1e-9)


class BeatContextBuilder:
    def build(self, source: MidiDocument, bars: BarRange) -> MusicContext:
        if bars.end >= len(source.bar_edges):
            raise PipelineError("Selected bar range exceeds MIDI")
        start, end = source.bar_edges[bars.start], source.bar_edges[bars.end]
        return MusicContext(clip_notes(source.notes,source.bar_edges[0],start),
                            clip_notes(source.notes,end,source.bar_edges[-1]),start,end,
                            ties_before=crossing(source.notes,start),ties_after=crossing(source.notes,end),
                            window_ties_in=crossing(source.notes,source.bar_edges[0]),
                            window_ties_out=crossing(source.notes,source.bar_edges[-1]),
                            track_roles=source.track_roles,window_start=source.bar_edges[0],window_end=source.bar_edges[-1])

    def target(self, source: MidiDocument, bars: BarRange) -> Segment:
        if bars.end >= len(source.bar_edges):
            raise PipelineError("Selected bar range exceeds MIDI")
        start,end = source.bar_edges[bars.start],source.bar_edges[bars.end]
        return Segment(clip_notes(source.notes,start,end,relative=True),end-start,
                       crossing(source.notes,start),crossing(source.notes,end),source.track_roles)


class TrackMelodyExtractor:
    """Extract MELODY by explicit role; keep polyphony for the tokenizer to handle."""
    def extract(self, target: Segment) -> Melody:
        tracks = {r.track for r in target.track_roles if r.role == 'MELODY'}
        if not tracks:
            raise PipelineError("Missing explicit MELODY track role")
        return Melody(tuple(n for n in target.notes if n.track in tracks),target.duration,
                      tuple(t for t in target.ties_in if t.track in tracks),
                      tuple(t for t in target.ties_out if t.track in tracks))
