"""Visible bounded score windows, explicit track roles, and local-beat humming MIDI."""
from dataclasses import replace
from math import isclose
from collections.abc import Mapping

from hum2edit.domain import Melody, NoteTie, PipelineError, TrackRole
from .context import clip_notes, crossing
from .midi import MidiSource

ROLES = ('MELODY', 'BRIDGE', 'PIANO')


def resolve_roles(source, configured=None):
    if configured:
        if (not isinstance(configured, Mapping) or set(configured) != set(ROLES)
                or any(type(t) is not int or t < 0 for t in configured.values())
                or len(set(configured.values())) != 3):
            raise PipelineError('source_roles must assign MELODY/BRIDGE/PIANO to three unique track indices')
        roles = tuple(TrackRole(configured[r], r) for r in ROLES)
    elif source.track_roles:
        roles = source.track_roles
    elif isinstance(source.source_data, MidiSource):
        names = source.source_data.track_names
        if any(names.count(role) != 1 for role in ROLES):
            raise PipelineError('Source needs unique MELODY/BRIDGE/PIANO track names or explicit source_roles')
        roles = tuple(TrackRole(names.index(role), role) for role in ROLES)
    else:
        raise PipelineError('Source has no explicit track roles')
    if len(roles) != 3 or {r.role for r in roles} != set(ROLES) or len({r.track for r in roles}) != 3:
        raise PipelineError('Inference currently requires three distinct MELODY/BRIDGE/PIANO tracks')
    tracks = {r.track for r in roles}
    if any(n.track not in tracks for n in source.notes):
        raise PipelineError('Unmapped note-bearing track; configure source_roles or provide a three-role MIDI')
    if isinstance(source.source_data, MidiSource) and max(tracks) >= len(source.source_data.tracks):
        raise PipelineError('source_roles references a nonexistent MIDI track')
    return tuple(sorted(roles, key=lambda r: ROLES.index(r.role)))


def role_channels(source, roles):
    channels = {}
    for index, role in enumerate(roles):
        found = {n.channel for n in source.notes if n.track == role.track}
        if not found and isinstance(source.source_data, MidiSource):
            found = {msg.channel for e in source.source_data.tracks[role.track]
                     if hasattr(msg := e.message(), 'channel')}
        if len(found) > 1:
            raise PipelineError(f'Role {role.role} has multiple channels; split it into a single-channel role track')
        channels[role.track] = next(iter(found)) if found else index
    return channels


class InferenceContextBuilder:
    """Keep the complete source for merge; only a bounded, visible window enters the model."""
    def __init__(self):
        self.source_roles = None
        self.window_bars, self.max_steps = 16, 512

    def configure_inference(self, *, source_roles=None, window_bars=16, max_steps=512):
        if type(window_bars) is not int or window_bars <= 0 or type(max_steps) is not int or max_steps <= 0:
            raise PipelineError('Invalid inference window settings')
        self.source_roles = source_roles
        self.window_bars, self.max_steps = window_bars, max_steps

    def build(self, source, bars):
        from hum2edit.domain import MusicContext
        edges = source.bar_edges
        total = len(edges)-1
        if bars.end > total:
            raise PipelineError('Selected bar range exceeds source MIDI')
        roles = resolve_roles(source, self.source_roles)
        role_channels(source, roles)  # detect ambiguous channels even if all notes are hidden in B
        gap = bars.end-bars.start
        if gap > self.window_bars:
            raise PipelineError('Selected gap exceeds checkpoint window_bars')
        lo = max(0, min(bars.start-(self.window_bars-gap)//2, total-self.window_bars))
        hi = min(total, lo+self.window_bars)
        while (edges[hi]-edges[lo])*4 > self.max_steps + 1e-7:
            if bars.start-lo >= hi-bars.end and lo < bars.start:
                lo += 1
            elif hi > bars.end:
                hi -= 1
            else:
                raise PipelineError('Selected gap exceeds checkpoint max_len')
        start, end = edges[bars.start], edges[bars.end]
        for value in (edges[lo], start, end, edges[hi]):
            if not isclose(value*4, round(value*4), abs_tol=1e-7):
                raise PipelineError('Inference boundaries must align to the quarter-beat grid')
        return MusicContext(clip_notes(source.notes, edges[lo], start),
                            clip_notes(source.notes, end, edges[hi]), start, end,
                            ties_before=crossing(source.notes, start), ties_after=crossing(source.notes, end),
                            window_ties_in=crossing(source.notes, edges[lo]),
                            window_ties_out=crossing(source.notes, edges[hi]),
                            track_roles=roles, window_start=edges[lo], window_end=edges[hi])


class LocalBeatHummingAligner:
    """MIDI origin is B origin; preserve leading/trailing silence. No target-note lookup."""
    def __init__(self, mode='beats'):
        self.configure(mode)

    def configure(self, mode='beats'):
        if mode not in ('beats', 'fit-duration'):
            raise PipelineError('humming_alignment must be beats or fit-duration')
        self.mode = mode

    def align(self, humming, context):
        duration = context.end-context.start
        if not isinstance(humming.source_data, MidiSource):
            raise PipelineError('Humming MIDI must have an original PPQ event snapshot')
        extent = max((e.tick for tr in humming.source_data.tracks for e in tr), default=0)
        extent /= humming.source_data.ticks_per_beat
        scale = 1.0
        if self.mode == 'fit-duration':
            if extent <= 0:
                raise PipelineError('Cannot fit an empty-duration humming MIDI')
            scale = duration/extent
        elif extent > duration + 1e-8:
            raise PipelineError('Humming MIDI exceeds gap duration; trim it or explicitly select fit-duration')
        notes = tuple(replace(n, start=n.start*scale, duration=n.duration*scale) for n in humming.notes)
        ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
        if any(a.start+a.duration > b.start+1e-8 for a, b in zip(ordered, ordered[1:])):
            raise PipelineError('Humming MIDI must be monophonic, without overlapping notes')
        if any(n.start+n.duration > duration+1e-8 for n in notes):
            raise PipelineError('Aligned humming exceeds the gap')
        self.last_report = {'mode': self.mode, 'input_extent_beats': extent, 'output_duration_beats': duration,
                            'scale': scale, 'leading_silence_beats': min((n.start for n in notes), default=duration),
                            'note_count': len(notes), 'uses_target_notes': False}
        return Melody(tuple(ordered), duration)
