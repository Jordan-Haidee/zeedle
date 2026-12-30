fn main() {
    println!("cargo:rerun-if-changed=assets/windows.rc");
    println!("cargo:rerun-if-changed=assets/windows.manifest.xml");
    println!("cargo:rerun-if-changed={}", zeedle_assets::COVER_ICO_PATH);
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // `windows.rc` references `cover.ico` by name; resolve it from the
        // shared zeedle-assets crate instead of a GPUI-local copy.
        let assets_dir = std::path::Path::new(zeedle_assets::COVER_ICO_PATH)
            .parent()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        embed_resource::compile(
            "assets/windows.rc",
            embed_resource::ParamsIncludeDirs([assets_dir.as_str()]),
        )
        .manifest_optional()
        .expect("embed Windows application resources");
    }
}
