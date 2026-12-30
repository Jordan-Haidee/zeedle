//! The system tray icon and its menu, built on `tray-icon` and `muda`.
//!
//! The icon is created from [`App::update`](cpui::App::update), which runs on
//! the thread with the event loop (required on macOS, and where Windows and the
//! Linux AppIndicator backend pump the tray's messages). Clicks and menu
//! choices are forwarded to a channel and wake the app through
//! [`Waker`](cpui::Waker), so the UI thread handles them on its next update.

use std::sync::{Arc, mpsc};

use cpui::Waker;
use muda::{Menu, MenuEvent, MenuItem};
use tray_icon::{TrayIcon, TrayIconBuilder, TrayIconEvent};

use crate::i18n::{Language, tr};

/// What the user asked for from the tray.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayCommand {
    ShowWindow,
    Rescan,
    Exit,
}

/// The live tray icon, its menu items and the commands they produce.
pub struct Tray {
    _icon: TrayIcon,
    show_item: MenuItem,
    rescan_item: MenuItem,
    exit_item: MenuItem,
    pub events: mpsc::Receiver<TrayCommand>,
}

impl Tray {
    /// Builds the tray icon and menu in `language`.
    ///
    /// Returns `None` when the platform refuses the icon, such as a Linux
    /// session without a StatusNotifier host; the app then runs without a tray.
    pub fn new(language: Language, waker: Waker) -> Option<Tray> {
        let icon = icon()?;
        let menu = Menu::new();
        let show_item = MenuItem::new(tr(language, "Show window"), true, None);
        let rescan_item = MenuItem::new(tr(language, "Rescan songs"), true, None);
        let exit_item = MenuItem::new(tr(language, "Exit"), true, None);
        let separator = muda::PredefinedMenuItem::separator();
        menu.append_items(&[&show_item, &rescan_item, &separator, &exit_item]).ok()?;

        let (sender, events) = mpsc::channel();

        let (show_id, rescan_id, exit_id) =
            (show_item.id().clone(), rescan_item.id().clone(), exit_item.id().clone());
        let menu_sender = sender.clone();
        let menu_waker = waker.clone();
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
                let _ = menu_sender.send(command);
                menu_waker.wake();
            }
        })));

        // A left click on the icon shows the window, as in the reference app.
        let icon_sender = sender;
        let icon_waker = waker;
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
                let _ = icon_sender.send(TrayCommand::ShowWindow);
                icon_waker.wake();
            }
        }));

        let icon = TrayIconBuilder::new()
            .with_tooltip("Zeedle CPUI")
            .with_icon(icon)
            .with_menu(Box::new(menu))
            .build()
            .ok()?;

        Some(Tray {
            _icon: icon,
            show_item,
            rescan_item,
            exit_item,
            events,
        })
    }

    /// Relabels the menu after the app's language changed.
    pub fn set_language(&self, language: Language) {
        self.show_item.set_text(tr(language, "Show window"));
        self.rescan_item.set_text(tr(language, "Rescan songs"));
        self.exit_item.set_text(tr(language, "Exit"));
    }
}

/// The app icon as RGBA pixels for the tray.
fn icon() -> Option<tray_icon::Icon> {
    const SIZE: u32 = 32;
    let cover = cpui::Bitmap::from_png(crate::app::COVER_PNG).ok()?;
    let (width, height) = cover.size();
    let rgba = cpui_render::scale_rgba(cover.rgba(), width, (0, 0, width, height), (SIZE, SIZE));
    tray_icon::Icon::from_rgba(rgba, SIZE, SIZE).ok()
}
