//! Reusable components and the app's own widgets.

pub mod icons;
pub mod playback;
pub mod player;
pub mod sidebar;
pub mod song_list;
pub mod title_bar;
pub mod widgets;

pub use icons::{Lucide, lucide};
pub use widgets::{collate, icon_in_box, time_label};
