import { encodeMidi, parseMidi } from './midi.js';
import type { Midi } from './types';

type Role = 'MELODY' | 'BRIDGE' | 'PIANO';
const roles: Role[] = ['MELODY', 'BRIDGE', 'PIANO'];
const roleOf = (name = ''): Role | undefined => {
  const normalized = name.trim().toUpperCase();
  return roles.find(role => role === normalized);
};
const vlq = (value: number) => {
  const bytes = [value & 127];
  while ((value = Math.floor(value / 128))) bytes.unshift((value & 127) | 128);
  return bytes;
};
const u32 = (value: number) => [(value >>> 24) & 255, (value >>> 16) & 255, (value >>> 8) & 255, value & 255];
const nameEvent = (name: string) => {
  const text = [...new TextEncoder().encode(name)];
  return [255, 3, ...vlq(text.length), ...text];
};

/** Infer only missing roles; preserve all other MIDI events and their timing. */
export function assignMidiRoles(midi: Midi, forBackend = false): Midi {
  // Work from the actual exported stream, including locally constructed MIDI.
  const bytes = encodeMidi(midi);
  const parsed = parseMidi(bytes.buffer, true);
  const pitchedTracks = [...new Set(parsed.notes.map(note => note.track))];
  if (pitchedTracks.length > 3) throw new Error('自動標註支援 1–3 個有音符的音軌，請先整理 MIDI 音軌。');
  const assigned = new Map<number, Role>();
  const used = new Set<Role>();
  parsed.trackNames?.forEach((name, track) => {
    const role = roleOf(name);
    if (!role) return;
    if (used.has(role)) throw new Error(`音軌角色 ${role} 重複，請先整理 MIDI 音軌。`);
    assigned.set(track, role); used.add(role);
  });
  const means = new Map<number, number>();
  for (const track of pitchedTracks) {
    const notes = parsed.notes.filter(note => note.track === track);
    means.set(track, notes.reduce((sum, note) => sum + note.pitch, 0) / notes.length);
    if (forBackend && new Set(notes.map(note => note.channel)).size > 1) {
      throw new Error('後端要求每個角色軌只有一個 MIDI channel，請先將多 channel 音軌拆開。');
    }
  }
  const missing = pitchedTracks.filter(track => !assigned.has(track))
    .sort((a, b) => means.get(b)! - means.get(a)! || a - b);
  const defaults: Role[] = pitchedTracks.length === 1 ? ['MELODY']
    : pitchedTracks.length === 2 ? ['MELODY', 'PIANO'] : roles;
  const available = [...new Set([...defaults, ...roles])].filter(role => !used.has(role));
  if (missing.length > available.length) throw new Error('角色標註超過三個音軌，請先整理 MIDI 音軌。');
  missing.forEach((track, index) => { assigned.set(track, available[index]); used.add(available[index]); });

  const view = new DataView(bytes.buffer);
  const headerEnd = 8 + view.getUint32(4);
  const output = [...bytes.slice(0, headerEnd)];
  let p = headerEnd;
  let changed = false;
  const readVariable = () => {
    let value = 0, byte: number;
    do { byte = bytes[p++]; value = value * 128 + (byte & 127); } while (byte & 128);
    return value;
  };
  for (let track = 0; track < parsed.trackCount; track++) {
    const end = p + 8 + view.getUint32(p + 4);
    p += 8;
    const name = assigned.get(track);
    if (!name || parsed.trackNames?.[track] === name) {
      for (const byte of bytes.slice(p - 8, end)) output.push(byte);
      p = end; continue;
    }
    changed = true;
    // Insert at tick zero; replace existing names in place to retain delta times.
    const data = [0, ...nameEvent(name)];
    let running = 0;
    while (p < end) {
      const start = p;
      readVariable();
      const eventStart = p;
      let status = bytes[p];
      if (status < 128) status = running;
      else p++;
      let isName = false;
      if (status === 255) {
        isName = bytes[p++] === 3;
        const length = readVariable(); p += length; running = 0;
      } else if (status === 240 || status === 247) {
        const length = readVariable(); p += length; running = 0;
      } else {
        running = status;
        p += (status & 240) === 192 || (status & 240) === 208 ? 1 : 2;
      }
      const event = isName ? [...bytes.slice(start, eventStart), ...nameEvent(name)] : bytes.slice(start, p);
      for (const byte of event) data.push(byte);
    }
    output.push(77, 84, 114, 107, ...u32(data.length));
    for (const byte of data) output.push(byte);
  }
  let count = parsed.trackCount;
  if (forBackend) {
    for (const role of roles.filter(role => !used.has(role))) {
      const data = [0, ...nameEvent(role), 0, 255, 47, 0];
      output.push(77, 84, 114, 107, ...u32(data.length), ...data);
      count++; changed = true;
    }
    if (count > 1) { output[8] = 0; output[9] = 1; }
    output[10] = (count >>> 8) & 255; output[11] = count & 255;
  }
  return changed ? parseMidi(new Uint8Array(output).buffer, true) : midi;
}
