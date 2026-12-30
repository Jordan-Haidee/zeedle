//! Small shared helpers for the app's own components.

use std::cmp::Ordering;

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

/// Orders text case-insensitively, with digit runs compared as numbers, close to
/// `Intl.Collator(undefined, { sensitivity: "base", numeric: true })`.
pub fn collate(left: &str, right: &str) -> Ordering {
    let mut left = left.chars().peekable();
    let mut right = right.chars().peekable();
    loop {
        let (l, r) = match (left.peek().copied(), right.peek().copied()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(l), Some(r)) => (l, r),
        };
        if l.is_ascii_digit() && r.is_ascii_digit() {
            let mut l_num = String::new();
            while let Some(c) = left.peek().copied().filter(char::is_ascii_digit) {
                l_num.push(c);
                left.next();
            }
            let mut r_num = String::new();
            while let Some(c) = right.peek().copied().filter(char::is_ascii_digit) {
                r_num.push(c);
                right.next();
            }
            let l_trim = l_num.trim_start_matches('0');
            let r_trim = r_num.trim_start_matches('0');
            let order = l_trim.len().cmp(&r_trim.len()).then_with(|| l_trim.cmp(r_trim));
            if order != Ordering::Equal {
                return order;
            }
            continue;
        }
        let order = l.to_lowercase().cmp(r.to_lowercase());
        if order != Ordering::Equal {
            return order;
        }
        left.next();
        right.next();
    }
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
    use std::cmp::Ordering;

    use super::{collate, time_label};

    #[test]
    fn time_labels_are_clamped_and_positive() {
        assert_eq!(time_label(0.0), "00:00");
        assert_eq!(time_label(65.9), "01:05");
        assert_eq!(time_label(-4.0), "00:00");
        assert_eq!(time_label(f32::NAN), "00:00");
    }

    #[test]
    fn collation_ignores_case_and_compares_numbers() {
        assert_eq!(collate("abc", "ABC"), Ordering::Equal);
        assert_eq!(collate("track 2", "track 10"), Ordering::Less);
        assert_eq!(collate("B", "a"), Ordering::Greater);
    }
}
