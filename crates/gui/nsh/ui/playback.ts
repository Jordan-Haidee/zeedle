import { Music } from "zeedle-nsh/native";
import type { LyricItem, PlayMode, SongInfo } from "./types";

export function selectTrack(
  songs: SongInfo[],
  currentPath: string | null,
  mode: PlayMode,
  history: string[],
  historyIndex: number,
  direction: -1 | 1,
) {
  const current = songs.findIndex((song) => song.songPath === currentPath);
  const adjacent = history[historyIndex + direction];
  const neighbor =
    adjacent === undefined ? -1 : songs.findIndex((song) => song.songPath === adjacent);
  const step = Music.selectTrack(songs.length, current, mode, direction > 0, neighbor);
  return { song: songs[step.index] ?? null, retrace: step.retrace, append: step.append };
}

/** Last line at or before the playhead, including ties. Rust sorts the timestamps. */
export function lyricIndexAt(lines: LyricItem[], seconds: number) {
  let start = 0;
  let end = lines.length;
  while (start < end) {
    const mid = Math.floor((start + end) / 2);
    if (lines[mid].time <= seconds) start = mid + 1;
    else end = mid;
  }
  return start - 1;
}
