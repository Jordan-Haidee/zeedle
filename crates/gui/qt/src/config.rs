use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayMode {
    #[default]
    InOrder,
    Recursive,
    Random,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::enum_variant_names)] // Variant names match the shared config schema.
pub enum SortKey {
    #[default]
    BySongName,
    BySinger,
    ByDuration,
}

pub type Config = zeedle_core::config::Settings<PlayMode, SortKey>;

#[cfg(test)]
#[path = "../../config_tests.rs"]
mod config_tests;
