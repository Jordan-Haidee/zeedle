//! The system tray icon and its menu, built on `tray-icon` and `muda`.
//!
//! The tray is created from the Qt thread (required on macOS, and where the
//! Windows and Linux AppIndicator backends pump the tray's messages). Clicks
//! and menu choices are forwarded to that thread through a `QThreadHandle`,
//! so QML handles them on its next event-loop turn.
//!
//! Labels are passed in already translated: the interface's strings live in
//! `qml/i18n.js`, so the tray does not keep a second translation table.

use std::sync::Arc;

use muda::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{TrayIcon, TrayIconBuilder, TrayIconEvent};

/// What the user asked for from the tray.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayCommand {
    ShowWindow,
    Rescan,
    Exit,
}

impl TrayCommand {
    /// The name carried to QML in the `tray_command` signal.
    pub fn as_str(self) -> &'static str {
        match self {
            TrayCommand::ShowWindow => "show",
            TrayCommand::Rescan => "rescan",
            TrayCommand::Exit => "exit",
        }
    }
}

/// The live tray icon and its menu items.
pub struct Tray {
    _icon: TrayIcon,
    show_item: MenuItem,
    rescan_item: MenuItem,
    exit_item: MenuItem,
}

impl Tray {
    /// Builds the tray icon and menu.
    ///
    /// `dispatch` runs on the tray's event thread and must hand the command
    /// to the Qt thread itself. Returns `None` when the platform refuses the
    /// icon, such as a Linux session without a StatusNotifier host; the app
    /// then runs without a tray.
    pub fn new(
        show: &str,
        rescan: &str,
        exit: &str,
        dispatch: Arc<dyn Fn(TrayCommand) + Send + Sync>,
    ) -> Option<Tray> {
        let icon = icon()?;
        let menu = Menu::new();
        let show_item = MenuItem::new(show, true, None);
        let rescan_item = MenuItem::new(rescan, true, None);
        let exit_item = MenuItem::new(exit, true, None);
        menu.append_items(&[
            &show_item,
            &rescan_item,
            &PredefinedMenuItem::separator(),
            &exit_item,
        ])
        .ok()?;

        let (show_id, rescan_id, exit_id) =
            (show_item.id().clone(), rescan_item.id().clone(), exit_item.id().clone());
        let menu_dispatch = Arc::clone(&dispatch);
        MenuEvent::set_event_handler(Some(Arc::new(move |event: MenuEvent| {
            let command = if event.id == show_id {
                Some(TrayCommand::ShowWindow)
            } else if event.id == rescan_id {
                Some(TrayCommand::Rescan)
            } else if event.id == exit_id {
                Some(TrayCommand::Exit)
            } else {
                None
            };
            if let Some(command) = command {
                menu_dispatch(command);
            }
        })));

        // A left click on the icon shows the window, as in the sibling app.
        TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
            let shows = matches!(
                event,
                TrayIconEvent::Click {
                    button: tray_icon::MouseButton::Left,
                    button_state: tray_icon::MouseButtonState::Up,
                    ..
                } | TrayIconEvent::DoubleClick {
                    button: tray_icon::MouseButton::Left,
                    ..
                }
            );
            if shows {
                dispatch(TrayCommand::ShowWindow);
            }
        }));

        let icon = TrayIconBuilder::new()
            .with_tooltip("Zeedle Qt")
            .with_icon(icon)
            .with_menu(Box::new(menu))
            .build()
            .ok()?;

        Some(Tray {
            _icon: icon,
            show_item,
            rescan_item,
            exit_item,
        })
    }

    /// Relabels the menu after the interface language changed.
    pub fn set_labels(&self, show: &str, rescan: &str, exit: &str) {
        self.show_item.set_text(show);
        self.rescan_item.set_text(rescan);
        self.exit_item.set_text(exit);
    }
}

/// The app icon as RGBA pixels for the tray.
fn icon() -> Option<tray_icon::Icon> {
    const SIZE: u32 = 32;
    // The same icon embedded in the executable's Windows resources.
    let source = image::load_from_memory(include_bytes!("../assets/zeedle.ico")).ok()?;
    let rgba = image::imageops::resize(
        &source.to_rgba8(),
        SIZE,
        SIZE,
        image::imageops::FilterType::Lanczos3,
    );
    tray_icon::Icon::from_rgba(rgba.into_raw(), SIZE, SIZE).ok()
}
