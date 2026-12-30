//! Small shared helpers for the app's own components.

use cpui::{Color, Style, Ui};

/// Formats seconds as `MM:SS`, as the reference app does.
pub fn time_label(seconds: f32) -> String {
    let value = if seconds.is_finite() {
        seconds.max(0.0).floor() as u64
    } else {
        0
    };
    format!("{:02}:{:02}", value / 60, value % 60)
}

/// Draws `icon` centered in an `width` × `height` box.
pub fn icon_in_box(
    ui: &mut Ui<'_>,
    width: f32,
    height: f32,
    icon: super::Lucide,
    size: f32,
    color: Color,
) {
    ui.container(Style::row().w(width).h(height).justify_center().items_center()).children(|ui| {
        super::lucide(ui, icon, size, color);
    });
}

#[cfg(test)]
mod tests {

    use super::time_label;

    #[test]
    fn time_labels_are_clamped_and_positive() {
        assert_eq!(time_label(0.0), "00:00");
        assert_eq!(time_label(65.9), "01:05");
        assert_eq!(time_label(-4.0), "00:00");
        assert_eq!(time_label(f32::NAN), "00:00");
    }
}
