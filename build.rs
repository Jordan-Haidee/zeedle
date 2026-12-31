// Shared by the root launchers and the standalone Iced and Rune binaries.
fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed={}", zeedle_assets::COVER_ICO_PATH);
        let mut resource = winresource::WindowsResource::new();
        resource.set_icon(zeedle_assets::COVER_ICO_PATH);
        resource.compile().expect("embed Zeedle application icon");
    }
}
