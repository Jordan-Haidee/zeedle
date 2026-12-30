//! The reference app's Lucide icons, drawn from its own SVG files.
//!
//! Icons come from the shared `zeedle-assets` crate.
//!
//! Each icon is parsed once into path segments in the SVG's 24 × 24 space and
//! stroked through CPUI's vector painter, so it stays sharp at any size and
//! takes the same color as the text around it.

use std::sync::OnceLock;

use cpui::{Color, LineCap, LineJoin, Path, Response, StrokeStyle, Ui};

macro_rules! icons {
    ($($name:ident => $file:literal),* $(,)?) => {
        /// One of the reference app's icons.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Lucide {
            $($name,)*
        }

        impl Lucide {
            /// How many icons there are.
            pub const COUNT: usize = [$(stringify!($name)),*].len();

            /// The SVG source, built into the program.
            pub const fn svg(self) -> &'static str {
                match self {
                    $(Lucide::$name => zeedle_assets::icon_svg($file).expect("shared icon"),)*
                }
            }
        }
    };
}

icons! {
    ArrowDown => "arrow-down.svg",
    ArrowUp => "arrow-up.svg",
    Captions => "captions.svg",
    Check => "check.svg",
    CircleAlert => "circle-alert.svg",
    CircleHelp => "circle-help.svg",
    ListMusic => "list-music.svg",
    Minus => "minus.svg",
    Moon => "moon.svg",
    PanelLeftClose => "panel-left-close.svg",
    PanelLeftOpen => "panel-left-open.svg",
    Pause => "pause.svg",
    Play => "play.svg",
    Repeat => "repeat.svg",
    Repeat2 => "repeat-2.svg",
    Search => "search.svg",
    Settings => "settings.svg",
    Shuffle => "shuffle.svg",
    SkipBack => "skip-back.svg",
    SkipForward => "skip-forward.svg",
    Square => "square.svg",
    Sun => "sun.svg",
    Volume2 => "volume-2.svg",
    X => "x.svg",
}

/// One drawing step of an icon.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Segment {
    Move(f32, f32),
    Line(f32, f32),
    Cubic([f32; 6]),
    Close,
}

static CACHE: [OnceLock<Vec<Segment>>; Lucide::COUNT] = [const { OnceLock::new() }; Lucide::COUNT];

fn segments(icon: Lucide) -> &'static [Segment] {
    CACHE[icon as usize].get_or_init(|| parse_svg(icon.svg()))
}

/// Draws `icon` at `size` × `size` in `color`, ignoring the pointer.
pub fn lucide(ui: &mut Ui<'_>, icon: Lucide, size: f32, color: Color) -> Response {
    ui.canvas(size, size).pointer_events_none().paint(move |painter| {
        let scale = size / 24.0;
        let mut path = Path::new();
        for segment in segments(icon) {
            match *segment {
                Segment::Move(x, y) => {
                    path.move_to(x * scale, y * scale);
                }
                Segment::Line(x, y) => {
                    path.line_to(x * scale, y * scale);
                }
                Segment::Cubic([c1x, c1y, c2x, c2y, x, y]) => {
                    path.cubic_to(
                        c1x * scale,
                        c1y * scale,
                        c2x * scale,
                        c2y * scale,
                        x * scale,
                        y * scale,
                    );
                }
                Segment::Close => {
                    path.close();
                }
            }
        }
        let style = StrokeStyle::new(2.0 * scale).cap(LineCap::Round).join(LineJoin::Round);
        painter.stroke_path(&path, style, color);
    })
}

// ---- SVG parsing -----------------------------------------------------------

#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
}

fn parse_svg(svg: &str) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut rest = svg;
    while let Some(start) = rest.find('<') {
        rest = &rest[start + 1..];
        let Some(end) = rest.find('>') else {
            break;
        };
        let tag = &rest[..end];
        rest = &rest[end + 1..];
        if tag.starts_with('!') || tag.starts_with('?') || tag.starts_with('/') {
            continue;
        }
        let name = tag.split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or("");
        match name {
            "path" => {
                if let Some(d) = attr(tag, "d") {
                    parse_path_data(d, &mut segments);
                }
            }
            "circle" => {
                let (cx, cy, r) =
                    (number_attr(tag, "cx"), number_attr(tag, "cy"), number_attr(tag, "r"));
                push_circle(&mut segments, cx, cy, r);
            }
            "line" => {
                let (x1, y1) = (number_attr(tag, "x1"), number_attr(tag, "y1"));
                let (x2, y2) = (number_attr(tag, "x2"), number_attr(tag, "y2"));
                segments.push(Segment::Move(x1, y1));
                segments.push(Segment::Line(x2, y2));
            }
            "rect" => {
                let x = number_attr(tag, "x");
                let y = number_attr(tag, "y");
                let w = number_attr(tag, "width");
                let h = number_attr(tag, "height");
                let rx = attr(tag, "rx")
                    .map(|value| value.parse::<f32>().unwrap_or(0.0))
                    .or_else(|| attr(tag, "ry").map(|value| value.parse().unwrap_or(0.0)))
                    .unwrap_or(0.0);
                push_rect(&mut segments, x, y, w, h, rx);
            }
            _ => {}
        }
    }
    segments
}

fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = tag;
    while let Some(position) = rest.find(name) {
        let before = rest[..position].chars().next_back();
        let after = rest[position + name.len()..].chars().next();
        let boundary = before.is_none_or(char::is_whitespace);
        if boundary && matches!(after, Some('=')) {
            let value = &rest[position + name.len() + 1..];
            let quote = value.chars().next()?;
            if quote == '"' || quote == '\'' {
                let value = &value[1..];
                return value.find(quote).map(|end| &value[..end]);
            }
        }
        rest = &rest[position + name.len()..];
    }
    None
}

fn number_attr(tag: &str, name: &str) -> f32 {
    attr(tag, name).and_then(|value| value.trim().parse().ok()).unwrap_or(0.0)
}

fn push_circle(segments: &mut Vec<Segment>, cx: f32, cy: f32, r: f32) {
    // Four quarter arcs, each a cubic with the circle's kappa.
    const KAPPA: f32 = 0.552_284_8;
    let k = r * KAPPA;
    segments.push(Segment::Move(cx, cy - r));
    segments.push(Segment::Cubic([cx + k, cy - r, cx + r, cy - k, cx + r, cy]));
    segments.push(Segment::Cubic([cx + r, cy + k, cx + k, cy + r, cx, cy + r]));
    segments.push(Segment::Cubic([cx - k, cy + r, cx - r, cy + k, cx - r, cy]));
    segments.push(Segment::Cubic([cx - r, cy - k, cx - k, cy - r, cx, cy - r]));
    segments.push(Segment::Close);
}

fn push_rect(segments: &mut Vec<Segment>, x: f32, y: f32, w: f32, h: f32, rx: f32) {
    const KAPPA: f32 = 0.552_284_8;
    let rx = rx.min(w / 2.0).min(h / 2.0).max(0.0);
    if rx <= 0.0 {
        segments.push(Segment::Move(x, y));
        segments.push(Segment::Line(x + w, y));
        segments.push(Segment::Line(x + w, y + h));
        segments.push(Segment::Line(x, y + h));
        segments.push(Segment::Close);
        return;
    }
    let k = rx * KAPPA;
    segments.push(Segment::Move(x + rx, y));
    segments.push(Segment::Line(x + w - rx, y));
    segments.push(Segment::Cubic([x + w - rx + k, y, x + w, y + rx - k, x + w, y + rx]));
    segments.push(Segment::Line(x + w, y + h - rx));
    segments.push(Segment::Cubic([
        x + w,
        y + h - rx + k,
        x + w - rx + k,
        y + h,
        x + w - rx,
        y + h,
    ]));
    segments.push(Segment::Line(x + rx, y + h));
    segments.push(Segment::Cubic([x + rx - k, y + h, x, y + h - rx + k, x, y + h - rx]));
    segments.push(Segment::Line(x, y + rx));
    segments.push(Segment::Cubic([x, y + rx - k, x + rx - k, y, x + rx, y]));
    segments.push(Segment::Close);
}

/// Parses an SVG path's `d` attribute, supporting M, L, H, V, C, A and Z in
/// both cases. Arcs become cubic curves.
fn parse_path_data(data: &str, segments: &mut Vec<Segment>) {
    let mut scanner = Scanner {
        chars: data.chars().collect(),
        position: 0,
    };
    let mut command = ' ';
    let mut current = Point {
        x: 0.0,
        y: 0.0,
    };
    let mut start = current;
    while let Some(next) = scanner.peek_command() {
        if next.is_ascii_alphabetic() {
            command = next;
            scanner.position += 1;
        }
        loop {
            let relative = command.is_ascii_lowercase();
            let command_upper = command.to_ascii_uppercase();
            match command_upper {
                'M' => {
                    let Some(x) = scanner.number() else {
                        break;
                    };
                    let Some(y) = scanner.number() else {
                        break;
                    };
                    current = if relative {
                        Point {
                            x: current.x + x,
                            y: current.y + y,
                        }
                    } else {
                        Point {
                            x,
                            y,
                        }
                    };
                    start = current;
                    segments.push(Segment::Move(current.x, current.y));
                    // Further pairs are implicit line-tos.
                    command = if relative {
                        'l'
                    } else {
                        'L'
                    };
                }
                'L' => {
                    let Some(x) = scanner.number() else {
                        break;
                    };
                    let Some(y) = scanner.number() else {
                        break;
                    };
                    current = if relative {
                        Point {
                            x: current.x + x,
                            y: current.y + y,
                        }
                    } else {
                        Point {
                            x,
                            y,
                        }
                    };
                    segments.push(Segment::Line(current.x, current.y));
                }
                'H' => {
                    let Some(x) = scanner.number() else {
                        break;
                    };
                    current.x = if relative {
                        current.x + x
                    } else {
                        x
                    };
                    segments.push(Segment::Line(current.x, current.y));
                }
                'V' => {
                    let Some(y) = scanner.number() else {
                        break;
                    };
                    current.y = if relative {
                        current.y + y
                    } else {
                        y
                    };
                    segments.push(Segment::Line(current.x, current.y));
                }
                'C' => {
                    let Some(c1x) = scanner.number() else {
                        break;
                    };
                    let Some(c1y) = scanner.number() else {
                        break;
                    };
                    let Some(c2x) = scanner.number() else {
                        break;
                    };
                    let Some(c2y) = scanner.number() else {
                        break;
                    };
                    let Some(x) = scanner.number() else {
                        break;
                    };
                    let Some(y) = scanner.number() else {
                        break;
                    };
                    let (c1x, c1y, c2x, c2y, x, y) = if relative {
                        (
                            current.x + c1x,
                            current.y + c1y,
                            current.x + c2x,
                            current.y + c2y,
                            current.x + x,
                            current.y + y,
                        )
                    } else {
                        (c1x, c1y, c2x, c2y, x, y)
                    };
                    segments.push(Segment::Cubic([c1x, c1y, c2x, c2y, x, y]));
                    current = Point {
                        x,
                        y,
                    };
                }
                'A' => {
                    let Some(rx) = scanner.number() else {
                        break;
                    };
                    let Some(ry) = scanner.number() else {
                        break;
                    };
                    let Some(rotation) = scanner.number() else {
                        break;
                    };
                    let Some(large) = scanner.flag() else {
                        break;
                    };
                    let Some(sweep) = scanner.flag() else {
                        break;
                    };
                    let Some(x) = scanner.number() else {
                        break;
                    };
                    let Some(y) = scanner.number() else {
                        break;
                    };
                    let end = if relative {
                        Point {
                            x: current.x + x,
                            y: current.y + y,
                        }
                    } else {
                        Point {
                            x,
                            y,
                        }
                    };
                    push_arc(segments, current, end, rx, ry, rotation, large, sweep);
                    current = end;
                }
                'Z' => {
                    segments.push(Segment::Close);
                    current = start;
                    break;
                }
                _ => break,
            }
            if command_upper == 'Z'
                || scanner.peek_command().is_none_or(|c| c.is_ascii_alphabetic())
            {
                break;
            }
        }
    }
}

struct Scanner {
    chars: Vec<char>,
    position: usize,
}

impl Scanner {
    fn peek_command(&self) -> Option<char> {
        self.chars[self.position..].iter().copied().find(|c| !c.is_whitespace() && *c != ',')
    }

    fn number(&mut self) -> Option<f32> {
        while self.chars.get(self.position).is_some_and(|c| c.is_whitespace() || *c == ',') {
            self.position += 1;
        }
        let start = self.position;
        let mut seen_digit = false;
        if self.chars.get(self.position).is_some_and(|c| matches!(c, '+' | '-')) {
            self.position += 1;
        }
        while self.chars.get(self.position).is_some_and(char::is_ascii_digit) {
            self.position += 1;
            seen_digit = true;
        }
        if self.chars.get(self.position) == Some(&'.') {
            self.position += 1;
            while self.chars.get(self.position).is_some_and(char::is_ascii_digit) {
                self.position += 1;
                seen_digit = true;
            }
        }
        if !seen_digit {
            self.position = start;
            return None;
        }
        if self.chars.get(self.position).is_some_and(|c| matches!(c, 'e' | 'E')) {
            let exponent = self.position;
            self.position += 1;
            if self.chars.get(self.position).is_some_and(|c| matches!(c, '+' | '-')) {
                self.position += 1;
            }
            let mut digits = false;
            while self.chars.get(self.position).is_some_and(char::is_ascii_digit) {
                self.position += 1;
                digits = true;
            }
            if !digits {
                self.position = exponent;
            }
        }
        self.chars[start..self.position].iter().collect::<String>().parse().ok()
    }

    /// The single digit of an arc flag, which may be written without a separator.
    fn flag(&mut self) -> Option<bool> {
        while self.chars.get(self.position).is_some_and(|c| c.is_whitespace() || *c == ',') {
            self.position += 1;
        }
        let flag = match self.chars.get(self.position) {
            Some('0') => false,
            Some('1') => true,
            _ => return None,
        };
        self.position += 1;
        Some(flag)
    }
}

/// An SVG elliptical arc, as the cubics that approximate it.
#[allow(clippy::too_many_arguments)]
fn push_arc(
    segments: &mut Vec<Segment>,
    from: Point,
    to: Point,
    mut rx: f32,
    mut ry: f32,
    rotation: f32,
    large: bool,
    sweep: bool,
) {
    if rx == 0.0 || ry == 0.0 {
        segments.push(Segment::Line(to.x, to.y));
        return;
    }
    rx = rx.abs();
    ry = ry.abs();
    let phi = rotation.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let dx = (from.x - to.x) / 2.0;
    let dy = (from.y - to.y) / 2.0;
    let x1 = cos_phi * dx + sin_phi * dy;
    let y1 = -sin_phi * dx + cos_phi * dy;

    // Scale the radii up if they are too small to span the endpoints.
    let lambda = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry);
    if lambda > 1.0 {
        let scale = lambda.sqrt();
        rx *= scale;
        ry *= scale;
    }

    let numerator = (rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1).max(0.0);
    let denominator = rx * rx * y1 * y1 + ry * ry * x1 * x1;
    let mut coefficient = if denominator > 0.0 {
        (numerator / denominator).sqrt()
    } else {
        0.0
    };
    if large == sweep {
        coefficient = -coefficient;
    }
    let cx1 = coefficient * rx * y1 / ry;
    let cy1 = -coefficient * ry * x1 / rx;
    let cx = cos_phi * cx1 - sin_phi * cy1 + from.x.midpoint(to.x);
    let cy = sin_phi * cx1 + cos_phi * cy1 + from.y.midpoint(to.y);

    let angle = |ux: f32, uy: f32, vx: f32, vy: f32| {
        let dot = ux * vx + uy * vy;
        let len = ((ux * ux + uy * uy) * (vx * vx + vy * vy)).sqrt();
        let mut angle = (dot / len.max(1e-6)).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 {
            angle = -angle;
        }
        angle
    };
    let start_angle = angle(1.0, 0.0, (x1 - cx1) / rx, (y1 - cy1) / ry);
    let mut sweep_angle =
        angle((x1 - cx1) / rx, (y1 - cy1) / ry, (-x1 - cx1) / rx, (-y1 - cy1) / ry);
    if !sweep && sweep_angle > 0.0 {
        sweep_angle -= std::f32::consts::TAU;
    } else if sweep && sweep_angle < 0.0 {
        sweep_angle += std::f32::consts::TAU;
    }

    // At most a quarter turn per cubic.
    let count = (sweep_angle.abs() / std::f32::consts::FRAC_PI_2).ceil().max(1.0) as usize;
    let step = sweep_angle / count as f32;
    let mut angle = start_angle;
    for _ in 0..count {
        let next = angle + step;
        let alpha = 4.0 / 3.0 * (step / 4.0).tan();
        let point = |a: f32| {
            let (sin_a, cos_a) = a.sin_cos();
            let x = rx * cos_a;
            let y = ry * sin_a;
            (cos_phi * x - sin_phi * y + cx, sin_phi * x + cos_phi * y + cy)
        };
        let (x0, y0) = point(angle);
        let (x3, y3) = point(next);
        let (sin_a, cos_a) = angle.sin_cos();
        let (sin_b, cos_b) = next.sin_cos();
        let d0 = (
            -rx * sin_a * cos_phi - ry * cos_a * sin_phi,
            -rx * sin_a * sin_phi + ry * cos_a * cos_phi,
        );
        let d1 = (
            -rx * sin_b * cos_phi - ry * cos_b * sin_phi,
            -rx * sin_b * sin_phi + ry * cos_b * cos_phi,
        );
        segments.push(Segment::Cubic([
            x0 + alpha * d0.0,
            y0 + alpha * d0.1,
            x3 - alpha * d1.0,
            y3 - alpha * d1.1,
            x3,
            y3,
        ]));
        angle = next;
    }
}

#[cfg(test)]
mod tests {
    use super::{Lucide, Segment, parse_svg, segments};

    #[test]
    fn every_icon_parses_to_segments() {
        for icon in [
            Lucide::Play,
            Lucide::Pause,
            Lucide::SkipBack,
            Lucide::SkipForward,
            Lucide::Search,
            Lucide::Settings,
            Lucide::Moon,
            Lucide::Sun,
            Lucide::Captions,
            Lucide::ListMusic,
            Lucide::Repeat,
            Lucide::Repeat2,
            Lucide::Shuffle,
            Lucide::Volume2,
            Lucide::X,
            Lucide::Check,
            Lucide::CircleAlert,
            Lucide::CircleHelp,
            Lucide::Minus,
            Lucide::PanelLeftClose,
            Lucide::PanelLeftOpen,
            Lucide::Square,
            Lucide::ArrowUp,
            Lucide::ArrowDown,
        ] {
            assert!(!segments(icon).is_empty(), "{icon:?} has no segments");
        }
    }

    #[test]
    fn parses_paths_circles_lines_and_rects() {
        let svg = r#"<svg viewBox="0 0 24 24">
            <path d="M12 5v14" />
            <path d="m19 12-7 7-7-7" />
            <circle cx="12" cy="12" r="10" />
            <line x1="12" x2="12" y1="8" y2="12" />
            <rect width="18" height="14" x="3" y="5" rx="2" ry="2" />
        </svg>"#;
        let segments = parse_svg(svg);
        assert!(segments.len() > 20);
        assert!(matches!(segments[0], Segment::Move(12.0, 5.0)));
        assert!(matches!(segments[1], Segment::Line(12.0, 19.0)));
        // The second path is relative and starts with `m`.
        assert!(segments.contains(&Segment::Move(19.0, 12.0)));
        assert!(segments.contains(&Segment::Line(12.0, 19.0)));
        assert!(segments.contains(&Segment::Line(5.0, 12.0)));
        // The circle closes.
        assert_eq!(segments.iter().filter(|s| matches!(s, Segment::Close)).count(), 2);
    }

    #[test]
    fn parses_arcs_into_cubics() {
        let svg = r#"<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />"#;
        let segments = parse_svg(svg);
        assert!(segments.iter().any(|s| matches!(s, Segment::Cubic(_))));
        assert!(matches!(segments.last(), Some(Segment::Close)));
    }
}
