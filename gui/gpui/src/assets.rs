use std::borrow::Cow;

use gpui_kit::{AssetSource, Result, SharedString, assets::AllAssets};

pub(crate) struct AppAssets;

impl AssetSource for AppAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if path == "cover.png" {
            Ok(Some(Cow::Borrowed(include_bytes!("../assets/cover.png"))))
        } else {
            AllAssets.load(path)
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut assets = AllAssets.list(path)?;
        if "cover.png".starts_with(path) {
            assets.push("cover.png".into());
        }
        Ok(assets)
    }
}
