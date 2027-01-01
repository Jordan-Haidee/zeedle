import { Music } from "zeedle-nsh/native";
import type { LyricItem, PlayMode, SongInfo } from "./types";

/**
 * One step of the shared core selection (Rust `PlaybackSelection`):
 * the queue is `songs` in displayed order, and the Rust state applies
 * the history side effect itself, so the view keeps no history arrays.
 */
export function selectTrack(
  songs: SongInfo[],
  currentPath: string | null,
  mode: PlayMode,
  direction: -1 | 1,
) {
  const index = Music.stepTrack(
    songs.map((song) => song.songPath),
    currentPath ?? "",
    mode,
    direction > 0,
  );
  return { song: index >= 0 ? (songs[index] ?? null) : null };
}

/** Record a directly chosen track in the core selection history. */
export function recordTrack(path: string) {
  Music.recordTrack(path);
}

/** Drop the core selection history (current song replaced by a preview). */
export function resetHistory() {
  Music.resetHistory();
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
