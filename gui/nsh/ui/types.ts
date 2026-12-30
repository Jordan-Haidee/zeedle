export type Page = 0 | 1 | 2 | 3 | 4;

/** The field the library is sorted by: the `SongInfo` property that holds it. */
export type SortField = "songName" | "singer" | "durationSecs";

export type { LyricItem, PlayMode, SongInfo } from "zeedle-nsh/native";
