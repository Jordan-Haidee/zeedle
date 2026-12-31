//! Windows-specific window cosmetics. Other platforms are no-ops.

/// Request DWM's native rounded-corner treatment for the top-level window.
/// The QML window itself is translucent and its panel has rounded corners, so
/// clipping the OS window with SetWindowRgn is unnecessary (and breaks under
/// DPI scaling).
pub fn round_window(
    title: &str,
    _logical_width: i32,
    _logical_height: i32,
    _radius: i32,
    rounded: bool,
) {
    #[cfg(target_os = "windows")]
    {
        use std::ffi::c_void;

        unsafe extern "system" {
            fn FindWindowW(class: *const u16, window: *const u16) -> *mut c_void;
            fn DwmSetWindowAttribute(
                hwnd: *mut c_void,
                attribute: u32,
                value: *const c_void,
                size: u32,
            ) -> i32;
        }

        let name: Vec<u16> = title.encode_utf16().chain(Some(0)).collect();
        unsafe {
            let hwnd = FindWindowW(std::ptr::null(), name.as_ptr());
            if hwnd.is_null() {
                log::warn!("rounded window: '{title}' not found yet");
                return;
            }
            // DWMWA_WINDOW_CORNER_PREFERENCE = 33:
            // DWMWCP_DONOTROUND = 1, DWMWCP_ROUND = 2
            let preference: i32 = if rounded {
                2
            } else {
                1
            };
            let hr = DwmSetWindowAttribute(
                hwnd,
                33,
                (&raw const preference).cast::<c_void>(),
                std::mem::size_of::<i32>() as u32,
            );
            log::info!("DWM rounded corners applied (hr=0x{hr:x})");
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = (title, rounded);
}

/// Apply the icon embedded in the executable to the frameless top-level window.
pub fn set_window_icon(title: &str) {
    #[cfg(target_os = "windows")]
    {
        use std::ffi::c_void;

        unsafe extern "system" {
            fn FindWindowW(class: *const u16, window: *const u16) -> *mut c_void;
            fn GetModuleHandleW(module: *const u16) -> *mut c_void;
            fn LoadImageW(
                instance: *mut c_void,
                name: *const u16,
                image_type: u32,
                width: i32,
                height: i32,
                flags: u32,
            ) -> *mut c_void;
            fn SendMessageW(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize)
            -> isize;
        }

        let title: Vec<u16> = title.encode_utf16().chain(Some(0)).collect();
        unsafe {
            let hwnd = FindWindowW(std::ptr::null(), title.as_ptr());
            if hwnd.is_null() {
                log::warn!("app icon: window '{title:?}' not found yet");
                return;
            }
            let instance = GetModuleHandleW(std::ptr::null());
            // MAKEINTRESOURCEW(1), matching WindowsResource::set_icon.
            let icon_id = std::ptr::without_provenance::<u16>(1);
            // IMAGE_ICON=1, LR_DEFAULTSIZE | LR_SHARED
            let icon = LoadImageW(instance, icon_id, 1, 0, 0, 0x8000 | 0x40);
            if icon.is_null() {
                log::warn!("app icon: embedded icon resource could not be loaded");
                return;
            }
            // WM_SETICON with ICON_SMALL and ICON_BIG.
            SendMessageW(hwnd, 0x80, 0, icon as isize);
            SendMessageW(hwnd, 0x80, 1, icon as isize);
            log::info!("application window icon applied");
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = title;
}
