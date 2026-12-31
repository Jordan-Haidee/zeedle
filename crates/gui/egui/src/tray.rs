#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
mod imp {
    use tray_icon::{
        Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent,
        menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem},
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Action {
        Show,
        Rescan,
        Quit,
    }

    pub struct Tray {
        _icon: TrayIcon,
        items: [MenuItem; 3],
    }

    impl Tray {
        pub fn new(show: &str, rescan: &str, exit: &str) -> Option<Self> {
            let rgba = image::ImageReader::new(std::io::Cursor::new(zeedle_assets::TRAY_ICON_PNG))
                .with_guessed_format()
                .ok()?
                .decode()
                .ok()?
                .into_rgba8();
            let (w, h) = rgba.dimensions();
            let icon = Icon::from_rgba(rgba.into_raw(), w, h).ok()?;
            let menu = Menu::new();
            let items = [
                MenuItem::new(show, true, None),
                MenuItem::new(rescan, true, None),
                MenuItem::new(exit, true, None),
            ];
            menu.append_items(&[&items[0], &items[1], &PredefinedMenuItem::separator(), &items[2]])
                .ok()?;
            let icon = TrayIconBuilder::new()
                .with_menu(Box::new(menu))
                .with_tooltip("Zeedle egui")
                .with_icon(icon)
                .build()
                .ok()?;
            Some(Self {
                _icon: icon,
                items,
            })
        }

        pub fn poll(&self) -> Option<Action> {
            if let Ok(event) = MenuEvent::receiver().try_recv() {
                return match self.items.iter().position(|item| item.id() == &event.id) {
                    Some(0) => Some(Action::Show),
                    Some(1) => Some(Action::Rescan),
                    Some(2) => Some(Action::Quit),
                    _ => None,
                };
            }
            while let Ok(event) = TrayIconEvent::receiver().try_recv() {
                if matches!(
                    event,
                    TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    }
                ) {
                    return Some(Action::Show);
                }
            }
            None
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
pub use imp::{Action, Tray};

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
pub struct Tray;
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Show,
    Rescan,
    Quit,
}
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
impl Tray {
    pub fn new(_show: &str, _rescan: &str, _exit: &str) -> Option<Self> {
        None
    }
    pub fn poll(&self) -> Option<Action> {
        None
    }
}
