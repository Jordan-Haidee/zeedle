import type { Accessor } from "nsh";
import { Music } from "zeedle-nsh/native";
import type { PlaybackStatus } from "zeedle-nsh/native";

/**
 * What the audio worker reports, as Rust's own signals: reading one in JSX
 * re-renders that binding alone, and nothing polls the worker.
 *
 * The accessors are fetched once, here, because each call to `Music.position()`
 * makes a Rust effect of its own: a component must not make new ones. A
 * component body must read none of them either — see `ui/AppView.tsx`.
 */
type Playback = {
  position: Accessor<number>;
  status: Accessor<PlaybackStatus>;
  spectrum: Accessor<number[]>;
};

/** Position in seconds, the transport, and the 48 spectrum bars. */
export const playback: Playback = {
  position: await Music.position(),
  status: await Music.status(),
  spectrum: await Music.spectrum(),
};
