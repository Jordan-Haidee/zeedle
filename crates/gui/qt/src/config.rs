//! Persisted app configuration: the shared schema with this frontend's
//! canonical playback and sort enums from `zeedle_core::config`.

pub use zeedle_core::config::{PlayMode, SortKey};

pub type Config = zeedle_core::config::Settings<PlayMode, SortKey>;
