use tray_icon::{
    Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent,
    menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem},
};

use super::{Message, Player};

pub(super) fn has_events() -> bool {
    !MenuEvent::receiver().is_empty() || !TrayIconEvent::receiver().is_empty()
}

pub(super) struct Tray {
    _icon: TrayIcon,
    items: [MenuItem; 3],
}

impl Tray {
    pub fn new(player: &Player) -> Option<Self> {
        let rgba = image::load_from_memory(zeedle_assets::TRAY_ICON_PNG).ok()?.into_rgba8();
        let icon = Icon::from_rgba(rgba.as_raw().clone(), rgba.width(), rgba.height()).ok()?;
        let menu = Menu::new();
        let items = ["Show window", "Rescan songs", "Exit"]
            .map(|key| MenuItem::new(player.tr(key), true, None));
        menu.append_items(&[&items[0], &items[1], &PredefinedMenuItem::separator(), &items[2]])
            .ok()?;
        let icon = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("Zeedle Iced")
            .with_icon(icon)
            .build()
            .ok()?;
        Some(Self {
            _icon: icon,
            items,
        })
    }

    pub fn poll(&self, player: &Player) -> Option<Message> {
        if let Ok(event) = MenuEvent::receiver().try_recv() {
            return match self.items.iter().position(|item| item.id() == &event.id) {
                Some(0) => Some(Message::Show),
                Some(1) => Some(Message::Folder(Some(player.config.song_dir.clone()))),
                Some(2) => Some(Message::Quit),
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
                return Some(Message::Show);
            }
        }
        None
    }
}
