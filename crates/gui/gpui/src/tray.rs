use std::{cell::RefCell, io::Cursor, thread::JoinHandle};

use gpui_kit::Window;
use tray_icon::{
    Icon, TrayIcon, TrayIconBuilder, TrayIconEvent,
    menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem},
};

const MENU_SHOW_ID: &str = "zeedle-tray-show";
const MENU_RESCAN_ID: &str = "zeedle-tray-rescan";
const MENU_EXIT_ID: &str = "zeedle-tray-exit";
#[cfg(windows)]
const TRAY_ICON_RESOURCE: u16 = 1;

#[derive(Clone, Debug, Default)]
pub struct TrayLabels {
    pub show_window: String,
    pub rescan_songs: String,
    pub exit: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayCommand {
    ShowWindow,
    RescanSongs,
    Exit,
}

pub struct TrayController {
    commands: async_channel::Receiver<TrayCommand>,
    stop: Option<crossbeam_channel::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

struct TrayState {
    _icon: TrayIcon,
    show_item: MenuItem,
    rescan_item: MenuItem,
    exit_item: MenuItem,
}

thread_local! {
    static TRAY_STATE: RefCell<Option<TrayState>> = const { RefCell::new(None) };
}

impl TrayController {
    pub fn spawn(labels: TrayLabels) -> Result<Self, String> {
        install_tray(build_tray(labels)?)?;
        log::info!("system tray ready");

        let (commands_tx, commands_rx) = async_channel::unbounded();
        let (stop_tx, stop_rx) = crossbeam_channel::bounded(1);
        let tray_events = TrayIconEvent::receiver().clone();
        let menu_events = MenuEvent::receiver().clone();
        let worker = std::thread::Builder::new()
            .name("zeedle-tray-events".into())
            .spawn(move || {
                loop {
                    crossbeam_channel::select! {
                        recv(stop_rx) -> _ => break,
                        recv(tray_events) -> event => match event {
                            Ok(TrayIconEvent::Click {
                                button: tray_icon::MouseButton::Left,
                                button_state: tray_icon::MouseButtonState::Up,
                                ..
                            }) => {
                                let _ = commands_tx.try_send(TrayCommand::ShowWindow);
                            }
                            Ok(_) => {}
                            Err(_) => break,
                        },
                        recv(menu_events) -> event => match event {
                            Ok(event) => {
                                if let Some(command) = tray_command_for_menu_id(&event.id.0) {
                                    let _ = commands_tx.try_send(command);
                                }
                            }
                            Err(_) => break,
                        },
                    }
                }
            })
            .map_err(|error| format!("failed to start system tray event thread: {error}"))?;

        Ok(Self {
            commands: commands_rx,
            stop: Some(stop_tx),
            worker: Some(worker),
        })
    }

    pub fn receiver(&self) -> async_channel::Receiver<TrayCommand> {
        self.commands.clone()
    }

    pub fn set_labels(labels: TrayLabels) {
        let TrayLabels {
            show_window,
            rescan_songs,
            exit,
        } = labels;
        let _ = TRAY_STATE.try_with(|state| {
            if let Some(state) = state.borrow().as_ref() {
                state.show_item.set_text(show_window);
                state.rescan_item.set_text(rescan_songs);
                state.exit_item.set_text(exit);
            }
        });
    }
}

impl Drop for TrayController {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = TRAY_STATE.try_with(|state| {
            state.borrow_mut().take();
        });
    }
}

fn tray_command_for_menu_id(id: &str) -> Option<TrayCommand> {
    match id {
        MENU_SHOW_ID => Some(TrayCommand::ShowWindow),
        MENU_RESCAN_ID => Some(TrayCommand::RescanSongs),
        MENU_EXIT_ID => Some(TrayCommand::Exit),
        _ => None,
    }
}

fn build_tray(labels: TrayLabels) -> Result<TrayState, String> {
    let show_item = MenuItem::with_id(MENU_SHOW_ID, labels.show_window, true, None);
    let rescan_item = MenuItem::with_id(MENU_RESCAN_ID, labels.rescan_songs, true, None);
    let separator = PredefinedMenuItem::separator();
    let exit_item = MenuItem::with_id(MENU_EXIT_ID, labels.exit, true, None);
    let menu = Menu::with_items(&[&show_item, &rescan_item, &separator, &exit_item])
        .map_err(|error| format!("failed to build system tray menu: {error}"))?;

    let icon = load_tray_icon()?;
    let tray = TrayIconBuilder::new()
        .with_id("zeedle")
        .with_icon(icon)
        .with_tooltip("Zeedle GPUI")
        .with_menu(Box::new(menu))
        .with_menu_on_left_click(false)
        .build()
        .map_err(|error| format!("failed to create system tray icon: {error}"))?;

    Ok(TrayState {
        _icon: tray,
        show_item,
        rescan_item,
        exit_item,
    })
}

fn install_tray(state: TrayState) -> Result<(), String> {
    TRAY_STATE
        .try_with(|slot| {
            *slot.borrow_mut() = Some(state);
        })
        .map_err(|_| "system tray must be initialized on the application's main thread".to_owned())
}

fn decode_tray_icon() -> Result<(Vec<u8>, u32, u32), String> {
    let icon = zeedle_assets::TRAY_ICON_PNG;
    let decoder = png::Decoder::new(Cursor::new(icon));
    let mut reader =
        decoder.read_info().map_err(|error| format!("failed to read tray icon PNG: {error}"))?;
    let buffer_size =
        reader.output_buffer_size().ok_or_else(|| "tray icon PNG is too large".to_owned())?;
    let mut buffer = vec![0; buffer_size];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|error| format!("failed to decode tray icon PNG: {error}"))?;
    if info.color_type != png::ColorType::Rgba {
        return Err(format!("tray icon PNG must be RGBA, got {:?}", info.color_type));
    }
    buffer.truncate(info.buffer_size());
    Ok((buffer, info.width, info.height))
}

fn load_tray_icon() -> Result<Icon, String> {
    #[cfg(windows)]
    if let Ok(icon) = Icon::from_resource(TRAY_ICON_RESOURCE, None) {
        return Ok(icon);
    }

    let (rgba, width, height) = decode_tray_icon()?;
    Icon::from_rgba(rgba, width, height)
        .map_err(|error| format!("failed to create tray icon image: {error}"))
}

#[derive(Clone, Copy, Debug)]
pub struct NativeWindow {
    #[cfg(windows)]
    win32: isize,
    #[cfg(target_os = "macos")]
    ns_view: usize,
    #[cfg(all(unix, not(target_os = "macos")))]
    x11: Option<X11Window>,
}

#[cfg(all(unix, not(target_os = "macos")))]
#[derive(Clone, Copy, Debug)]
struct X11Window {
    connection: usize,
    window: u32,
}

#[cfg(windows)]
pub fn native_window_handle(window: &Window) -> Option<NativeWindow> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    let handle = <Window as HasWindowHandle>::window_handle(window).ok()?;
    match handle.as_raw() {
        RawWindowHandle::Win32(handle) => Some(NativeWindow {
            win32: handle.hwnd.get(),
        }),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
pub fn native_window_handle(window: &Window) -> Option<NativeWindow> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    let handle = <Window as HasWindowHandle>::window_handle(window).ok()?;
    match handle.as_raw() {
        RawWindowHandle::AppKit(handle) => Some(NativeWindow {
            ns_view: handle.ns_view.as_ptr() as usize,
        }),
        _ => None,
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
pub fn native_window_handle(window: &Window) -> Option<NativeWindow> {
    use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

    let handle = <Window as HasWindowHandle>::window_handle(window).ok()?;
    let rawhandle = handle.as_raw();
    let display = <Window as HasDisplayHandle>::display_handle(window).ok()?;
    let x11 = match (rawhandle, display.as_raw()) {
        (RawWindowHandle::Xcb(window), RawDisplayHandle::Xcb(display)) => {
            display.connection.map(|connection| X11Window {
                connection: connection.as_ptr() as usize,
                window: window.window.get(),
            })
        }
        _ => None,
    };
    Some(NativeWindow {
        x11,
    })
}

#[cfg(not(any(windows, target_os = "macos", unix)))]
pub fn native_window_handle(_window: &Window) -> Option<NativeWindow> {
    Some(NativeWindow {})
}

pub fn hide_window(native_window: Option<NativeWindow>, window: &mut Window) {
    match native_window {
        Some(native_window) => native_window.hide(window),
        None => window.minimize_window(),
    }
}

pub fn show_window(native_window: Option<NativeWindow>, window: &mut Window) {
    match native_window {
        Some(native_window) => native_window.show(window),
        None => window.activate_window(),
    }
}

#[cfg(windows)]
impl NativeWindow {
    #[allow(clippy::trivially_copy_pass_by_ref)] // Signature mirrors the other platforms.
    fn hide(&self, _window: &mut Window) {
        win32::set_visible(self.win32, false);
    }

    #[allow(clippy::trivially_copy_pass_by_ref)] // Signature mirrors the other platforms.
    fn show(&self, _window: &mut Window) {
        win32::set_visible(self.win32, true);
    }
}

#[cfg(target_os = "macos")]
impl NativeWindow {
    fn hide(&self, _window: &mut Window) {
        use objc2::{msg_send, runtime::AnyObject};

        unsafe {
            let view = self.ns_view as *mut AnyObject;
            let ns_window: *mut AnyObject = msg_send![view, window];
            if !ns_window.is_null() {
                let nil: *mut AnyObject = std::ptr::null_mut();
                let _: () = msg_send![ns_window, orderOut: nil];
            }
        }
    }

    fn show(&self, _window: &mut Window) {
        use objc2::{msg_send, runtime::AnyObject};

        unsafe {
            let view = self.ns_view as *mut AnyObject;
            let ns_window: *mut AnyObject = msg_send![view, window];
            if !ns_window.is_null() {
                let nil: *mut AnyObject = std::ptr::null_mut();
                let _: () = msg_send![ns_window, deminiaturize: nil];
                let _: () = msg_send![ns_window, makeKeyAndOrderFront: nil];
            }
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
impl NativeWindow {
    fn hide(&self, window: &mut Window) {
        if let Some(x11) = self.x11 {
            x11::set_visible(x11, false);
        } else {
            // Wayland has no client-side hide request; minimize is the closest
            // available fallback while the tray icon remains active.
            window.minimize_window();
        }
    }

    fn show(&self, window: &mut Window) {
        if let Some(x11) = self.x11 {
            x11::set_visible(x11, true);
        }
        window.activate_window();
    }
}

#[cfg(not(any(windows, target_os = "macos", unix)))]
impl NativeWindow {
    fn hide(&self, window: &mut Window) {
        window.minimize_window();
    }

    fn show(&self, window: &mut Window) {
        window.activate_window();
    }
}

#[cfg(windows)]
mod win32 {
    use windows_sys::Win32::{
        Foundation::HWND,
        UI::WindowsAndMessaging::{
            IsIconic, SW_HIDE, SW_RESTORE, SW_SHOW, SetForegroundWindow, ShowWindowAsync,
        },
    };

    pub(super) fn set_visible(hwnd: isize, visible: bool) {
        if hwnd == 0 {
            return;
        }
        let hwnd = hwnd as HWND;
        unsafe {
            if visible {
                let command = if IsIconic(hwnd) != 0 {
                    SW_RESTORE
                } else {
                    SW_SHOW
                };
                ShowWindowAsync(hwnd, command);
                SetForegroundWindow(hwnd);
            } else {
                ShowWindowAsync(hwnd, SW_HIDE);
            }
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod x11 {
    use xcb::{XidNew as _, x};

    pub(super) fn set_visible(window: super::X11Window, visible: bool) {
        let Some(connection) =
            std::ptr::NonNull::new(window.connection as *mut xcb::ffi::xcb_connection_t)
        else {
            return;
        };
        // The connection belongs to the windowing backend and outlives the
        // window, so wrap it without taking ownership or disconnecting it.
        let connection = unsafe {
            xcb::Connection::from_raw_conn_and_extensions_no_drop(connection.as_ptr(), &[], &[])
        };
        let window = x::Window::new(window.window);
        if visible {
            let _ = connection.send_request(&x::MapWindow {
                window,
            });
        } else {
            let _ = connection.send_request(&x::UnmapWindow {
                window,
            });
        }
        let _ = connection.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_menu_ids_map_to_commands() {
        assert_eq!(tray_command_for_menu_id(MENU_SHOW_ID), Some(TrayCommand::ShowWindow));
        assert_eq!(tray_command_for_menu_id(MENU_RESCAN_ID), Some(TrayCommand::RescanSongs));
        assert_eq!(tray_command_for_menu_id(MENU_EXIT_ID), Some(TrayCommand::Exit));
        assert_eq!(tray_command_for_menu_id("unrelated"), None);
    }

    #[test]
    fn tray_icon_asset_decodes_to_square_rgba() {
        let (rgba, width, height) = decode_tray_icon().expect("decode tray icon");
        assert_eq!((width, height), (64, 64));
        assert_eq!(rgba.len(), (width * height * 4) as usize);
    }
}
