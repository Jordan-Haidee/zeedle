import { expect, test } from "nsh/test";
import { lyricIndexAt, recordTrack, resetHistory, selectTrack } from "./playback";
import type { SongInfo } from "./types";

const songs = ["a", "b", "c"].map((songPath, index) => ({
  id: index,
  songName: songPath,
  singer: "artist",
  duration: "1:00",
  durationSecs: 60,
  songPath,
})) satisfies SongInfo[];

test("ordered navigation follows playlist order and wraps at either end", () => {
  resetHistory();
  expect(selectTrack(songs, "c", "inOrder", 1).song?.songPath).toBe("a");
  expect(selectTrack(songs, "a", "inOrder", -1).song?.songPath).toBe("c");
  expect(selectTrack(songs, null, "inOrder", -1).song?.songPath).toBe("c");
  expect(selectTrack(songs, null, "inOrder", 1).song?.songPath).toBe("a");
});

test("repeat next keeps the current song while previous remains navigable", () => {
  resetHistory();
  recordTrack("a");
  recordTrack("b");
  recordTrack("c");
  expect(selectTrack(songs, "b", "recursive", 1).song?.songPath).toBe("b");
  expect(selectTrack(songs, "b", "recursive", -1).song?.songPath).toBe("a");
});

test("random navigation avoids the current song and follows visited history", () => {
  resetHistory();
  const shuffled = selectTrack(songs, "b", "random", 1);
  expect(shuffled.song?.songPath === "a" || shuffled.song?.songPath === "c").toBe(true);
  resetHistory();
  recordTrack("a");
  recordTrack("b");
  recordTrack("c");
  expect(selectTrack(songs, "c", "random", -1).song?.songPath).toBe("b");
  expect(selectTrack(songs, "b", "random", 1).song?.songPath).toBe("c");
  resetHistory();
  expect(selectTrack(songs, "c", "random", -1).song?.songPath).toBe("b");
});

test("navigation safely handles an empty library and a one-song shuffle", () => {
  resetHistory();
  expect(selectTrack([], null, "inOrder", 1).song).toBe(null);
  expect(selectTrack([], null, "random", -1).song).toBe(null);
  expect(selectTrack(songs.slice(0, 1), "a", "random", 1).song?.songPath).toBe("a");
});

test("lyrics follow seeks across duplicate timestamps and the ends of a track", () => {
  const lines = [1, 2, 2, 5].map((time) => ({ time, duration: 0, text: "line" }));
  expect(lyricIndexAt([], 0)).toBe(-1);
  expect(lyricIndexAt(lines, 0.9)).toBe(-1);
  expect(lyricIndexAt(lines, 2)).toBe(2);
  expect(lyricIndexAt(lines, 8)).toBe(3);
  expect(lyricIndexAt(lines, 1.5)).toBe(0);
});
