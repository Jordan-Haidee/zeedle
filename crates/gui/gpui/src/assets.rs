use std::borrow::Cow;

use gpui_kit::{AssetSource, Result, SharedString, assets::AllAssets, component::Icon};

/// One of the app icons shared by every Zeedle frontend.
///
/// The SVG bytes come from the `zeedle-assets` crate (the former
/// `crates/gui/nsh/ui/icons/` set) and are served below through
/// [`AppAssets`] under `icons/<file>` paths, so GPUI draws exactly the same
/// artwork as the other frontends instead of gpui-kit's bundled icon set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharedIcon {
    ArrowDown,
    ArrowUp,
    Captions,
    CircleHelp,
    ListMusic,
    Moon,
    PanelLeftClose,
    PanelLeftOpen,
    Pause,
    Play,
    Repeat,
    Repeat2,
    Search,
    Settings,
    Shuffle,
    SkipBack,
    SkipForward,
    Sun,
    Volume2,
}

impl SharedIcon {
    /// File name of this icon inside `zeedle-assets`' `icons/` directory.
    pub(crate) const fn file(self) -> &'static str {
        match self {
            Self::ArrowDown => "arrow-down.svg",
            Self::ArrowUp => "arrow-up.svg",
            Self::Captions => "captions.svg",
            Self::CircleHelp => "circle-help.svg",
            Self::ListMusic => "list-music.svg",
            Self::Moon => "moon.svg",
            Self::PanelLeftClose => "panel-left-close.svg",
            Self::PanelLeftOpen => "panel-left-open.svg",
            Self::Pause => "pause.svg",
            Self::Play => "play.svg",
            Self::Repeat => "repeat.svg",
            Self::Repeat2 => "repeat-2.svg",
            Self::Search => "search.svg",
            Self::Settings => "settings.svg",
            Self::Shuffle => "shuffle.svg",
            Self::SkipBack => "skip-back.svg",
            Self::SkipForward => "skip-forward.svg",
            Self::Sun => "sun.svg",
            Self::Volume2 => "volume-2.svg",
        }
    }

    /// Asset path this icon is served under (see [`AppAssets::load`]).
    pub(crate) fn asset_path(self) -> String {
        format!("icons/{}", self.file())
    }

    /// The icon element drawing this shared SVG.
    pub(crate) fn icon(self) -> Icon {
        Icon::default().path(self.asset_path())
    }
}

pub(crate) struct AppAssets;

impl AssetSource for AppAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if path == "cover.png" {
            Ok(Some(Cow::Borrowed(zeedle_assets::COVER_PNG)))
        } else if let Some(file) = path.strip_prefix("icons/")
            && let Some(svg) = zeedle_assets::icon_svg(file)
        {
            // Shared Lucide icons take precedence over gpui-kit's bundled
            // `icons/*` assets under the same paths.
            Ok(Some(Cow::Borrowed(svg.as_bytes())))
        } else {
            AllAssets.load(path)
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut assets = AllAssets.list(path)?;
        for file in zeedle_assets::ICON_FILES {
            let asset_path = SharedString::from(format!("icons/{file}"));
            if asset_path.starts_with(path) && !assets.contains(&asset_path) {
                assets.push(asset_path);
            }
        }
        if "cover.png".starts_with(path) && !assets.iter().any(|asset| asset == "cover.png") {
            assets.push("cover.png".into());
        }
        Ok(assets)
    }
}

#[cfg(test)]
mod tests {
    use gpui_kit::AssetSource;

    use super::{AppAssets, SharedIcon};

    #[test]
    fn shared_icons_are_served_from_the_shared_set() {
        let assets = AppAssets;
        for icon in [
            SharedIcon::Play,
            SharedIcon::Pause,
            SharedIcon::Search,
            SharedIcon::CircleHelp,
            SharedIcon::Volume2,
        ] {
            let loaded = assets.load(&icon.asset_path()).expect("load shared icon");
            let expected = zeedle_assets::icon_svg(icon.file()).expect("shared icon exists");
            assert_eq!(loaded.as_deref(), Some(expected.as_bytes()));
        }
        assert_eq!(
            assets.load("cover.png").expect("load cover").as_deref(),
            Some(zeedle_assets::COVER_PNG)
        );
    }

    #[test]
    fn shared_icon_listing_covers_every_file_once() {
        let assets = AppAssets;
        let listed = assets.list("icons/").expect("list icons");
        for file in zeedle_assets::ICON_FILES {
            let path = format!("icons/{file}");
            assert_eq!(
                listed.iter().filter(|asset| asset.as_ref() == path).count(),
                1,
                "{path} listed exactly once"
            );
        }
    }
}
