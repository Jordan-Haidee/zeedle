use base64::{Engine as _, engine::general_purpose::STANDARD};

/// The Lucide SVG assets are shared with the original Zeedle UI.
/// Qt's SVG renderer cannot resolve `currentColor`, so tint the markup before
/// handing it to QML as a data URL.
macro_rules! icons {
    ($($name:literal => $path:literal),+ $(,)?) => {
        pub fn tinted(name: &str, color: &str) -> String {
            let svg = match name {
                $($name => include_str!($path),)+
                _ => return String::new(),
            };
            format!(
                "data:image/svg+xml;base64,{}",
                STANDARD.encode(svg.replace("currentColor", color))
            )
        }
    };
}

icons! {
    "arrowDown"   => "icons/arrow-down.svg",
    "arrowUp"     => "icons/arrow-up.svg",
    "captions"    => "icons/captions.svg",
    "check"       => "icons/check.svg",
    "circleAlert" => "icons/circle-alert.svg",
    "circleHelp"  => "icons/circle-help.svg",
    "listMusic"   => "icons/list-music.svg",
    "moon"        => "icons/moon.svg",
    "minus"       => "icons/minus.svg",
    "panelLeftClose" => "icons/panel-left-close.svg",
    "panelLeftOpen"  => "icons/panel-left-open.svg",
    "pause"       => "icons/pause.svg",
    "play"        => "icons/play.svg",
    "repeat"      => "icons/repeat.svg",
    "repeat2"     => "icons/repeat-2.svg",
    "search"      => "icons/search.svg",
    "settings"    => "icons/settings.svg",
    "shuffle"     => "icons/shuffle.svg",
    "skipBack"    => "icons/skip-back.svg",
    "skipForward" => "icons/skip-forward.svg",
    "square"      => "icons/square.svg",
    "sun"         => "icons/sun.svg",
    "volume2"     => "icons/volume-2.svg",
    "x"           => "icons/x.svg",
}
