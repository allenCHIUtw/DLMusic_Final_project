"""Symbolic per-voice note/CC64/CC121 replay; no synthesizer envelope or acoustic equivalence."""
from collections import defaultdict
from math import inf

from hum2edit.domain import PipelineError


def note_key(note, ppq):
    return (note.track, note.channel, note.pitch, round(note.start*ppq),
            round((note.start+note.duration)*ppq), note.velocity)


def sounding_spans(snapshot):
    """Return note identity -> sounding end ticks, including damper-held EOF voices.

    Note pairing follows the reader's declared track/channel/pitch FIFO policy;
    controllers act globally by channel. CC121 resets the damper and releases
    pedal-held voices, while keys still down wait for their note-off. Other
    unsupported sounding-state controllers are rejected.
    """
    on, off = {}, {}
    ppq = snapshot.ticks_per_beat
    for index, binding in enumerate(snapshot.note_bindings):
        on[(binding.note.track, binding.on_index)] = index
        off[(binding.note.track, binding.off_index)] = index
    events = sorted((e.tick, track, order, e.message()) for track, tr in enumerate(snapshot.tracks)
                    for order, e in enumerate(tr))
    pedal = defaultdict(bool)
    active, ends = {}, {}
    for tick, track, order, msg in events:
        if msg.type == 'control_change':
            if msg.control in (66, 69, 120, 123, 124, 125, 126, 127):
                raise PipelineError(f'Unsupported sounding-state controller CC{msg.control}; cannot validate this MIDI')
            if msg.control in (64, 121):
                pedal[msg.channel] = msg.control == 64 and msg.value >= 64
                if not pedal[msg.channel]:
                    for index, down in list(active.items()):
                        if not down and snapshot.note_bindings[index].note.channel == msg.channel:
                            ends[index] = tick
                            del active[index]
        if (track, order) in on:
            active[on[(track, order)]] = True
        if (track, order) in off:
            index = off[(track, order)]
            if pedal[msg.channel]:
                active[index] = False
            else:
                ends[index] = tick
                active.pop(index, None)
    out = defaultdict(list)
    for index, binding in enumerate(snapshot.note_bindings):
        out[note_key(binding.note, ppq)].append(ends.get(index, inf))
    return dict(out)
