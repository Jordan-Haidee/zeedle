//! Windows executable resources: embed the shared `zeedle-assets` icon and version
//! info into the binary with winresource, so the packaged and bare `.exe`
//! both carry the app icon (Explorer, taskbar, shortcuts) without needing
//! an installer to supply one. A no-op on other platforms, and when
//! cross-compiling from a non-Windows host (the release workflow builds
//! Windows binaries on Windows runners).

fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed={}", zeedle_assets::COVER_ICO_PATH);
        println!("cargo:rerun-if-changed=build.rs");
        let mut resource = winresource::WindowsResource::new();
        resource.set_icon(zeedle_assets::COVER_ICO_PATH);
        resource.set("FileDescription", "Zeedle CPUI");
        resource.set("ProductName", "Zeedle CPUI");
        resource.set("FileVersion", concat!(env!("CARGO_PKG_VERSION"), ".0"));
        resource.set("ProductVersion", concat!(env!("CARGO_PKG_VERSION"), ".0"));
        resource.set("OriginalFilename", "zeedle-cpui.exe");
        resource.set("CompanyName", "Jordan-Haidee");
        resource.set("LegalCopyright", "Copyright Jordan-Haidee");
        if let Err(error) = resource.compile() {
            // rc.exe comes from the Windows SDK; a missing tool must fail
            // the build loudly rather than silently ship an icon-less exe.
            panic!("failed to embed Windows resources with winresource: {error}");
        }
    }
}
