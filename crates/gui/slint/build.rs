fn main() {
    println!("cargo:rerun-if-changed=ui/");
    println!("cargo:rerun-if-changed=lang/");
    println!("cargo:rerun-if-changed=slint-project.json");
    // Shared logo/icons live in the zeedle-assets crate (crates/gui/assets/).
    println!("cargo:rerun-if-changed={}", zeedle_assets::COVER_SVG_PATH);
    println!("cargo:rerun-if-changed={}", zeedle_assets::ICONS_DIR_PATH);

    let cfg = slint_build::CompilerConfiguration::new()
        .with_style("fluent".into())
        .with_bundled_translations("lang");
    slint_build::compile_with_config(".", cfg).expect("slint build failed");
    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon(zeedle_assets::COVER_ICO_PATH);
        res.compile().expect("can't use this icon!");
    }
}
