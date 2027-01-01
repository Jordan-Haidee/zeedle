pub mod audio;
pub mod config;
pub mod library;
pub mod logger;
pub mod metadata;
pub mod playback;
pub mod spectrum;
pub mod update;

/// Match the AppUserModelID on the installed Windows shortcuts before creating windows.
pub fn set_app_identity(id: &str) {
    #[cfg(windows)]
    {
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn SetCurrentProcessExplicitAppUserModelID(id: *const u16) -> i32;
        }
        let wide: Vec<_> = id.encode_utf16().chain([0]).collect();
        // SAFETY: wide remains a valid NUL-terminated UTF-16 string for the call.
        let result = unsafe { SetCurrentProcessExplicitAppUserModelID(wide.as_ptr()) };
        if result < 0 {
            log::warn!("Failed to set AppUserModelID {id}: {result:#x}");
        }
    }
    #[cfg(not(windows))]
    let _ = id;
}
