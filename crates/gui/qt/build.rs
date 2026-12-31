fn main() {
    println!("cargo:rerun-if-changed={}", zeedle_assets::COVER_ICO_PATH);
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut resources = winresource::WindowsResource::new();
        resources.set_icon(zeedle_assets::COVER_ICO_PATH);
        resources.compile().expect("failed to embed Windows application icon");
    }
}
