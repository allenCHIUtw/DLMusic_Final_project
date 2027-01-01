// Independent format-1 fixture: role names, separate tracks, and unmodeled metadata.
export function threeRoleMidi(): Uint8Array<ArrayBuffer> {
  const u32 = (n: number) => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
  const tracks = ['MELODY', 'BRIDGE', 'PIANO'].flatMap((name, channel) => {
    const text = [...new TextEncoder().encode(name)];
    const data = [
      0, 255, 3, text.length, ...text,
      0, 255, 1, 4, 116, 101, 115, 116, // text event not modeled by the preview
      0, 0xb0 | channel, 64, 127,
      0, 0x90 | channel, 60 + channel, 90,
      0x83, 0x60, 0x80 | channel, 60 + channel, 17,
      0, 255, 47, 0,
    ];
    return [77, 84, 114, 107, ...u32(data.length), ...data];
  });
  return new Uint8Array([77, 84, 104, 100, 0, 0, 0, 6, 0, 1, 0, 3, 1, 224, ...tracks]);
}
