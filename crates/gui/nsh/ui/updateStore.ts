import type { Accessor } from "nsh";
import { AppConfig } from "zeedle-nsh/native";
import type { UpdateStatus } from "zeedle-nsh/native";

/**
 * What the update checker reports, as Rust's own signal: reading it in JSX
 * re-renders that binding alone, and nothing polls the checker.
 *
 * The accessor is fetched once, here, because each call to
 * `AppConfig.updateStatus()` makes a Rust effect of its own: a component must
 * not make new ones. Fetching it also starts the pump and the throttled
 * automatic check on the Rust side.
 */
type Updates = Accessor<UpdateStatus>;

/** The update status: state, available version, download progress and errors. */
export const updates: Updates = await AppConfig.updateStatus();
