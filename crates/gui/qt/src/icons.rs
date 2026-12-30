use base64::{Engine as _, engine::general_purpose::STANDARD};

/// The Lucide SVG assets come from the shared `zeedle-assets` crate.
/// Qt's SVG renderer cannot resolve `currentColor`, so tint the markup before
/// handing it to QML as a data URL.
macro_rules! icons {
    ($($name:literal => $path:literal),+ $(,)?) => {
        pub fn tinted(name: &str, color: &str) -> String {
            let svg = match name {
                $( $name => zeedle_assets::icon_svg($path).unwrap_or_default(),)+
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
    "arrowDown"   => "arrow-down.svg",
    "arrowUp"     => "arrow-up.svg",
    "captions"    => "captions.svg",
    "check"       => "check.svg",
    "circleAlert" => "circle-alert.svg",
    "circleHelp"  => "circle-help.svg",
    "listMusic"   => "list-music.svg",
    "moon"        => "moon.svg",
    "minus"       => "minus.svg",
    "panelLeftClose" => "panel-left-close.svg",
    "panelLeftOpen"  => "panel-left-open.svg",
    "pause"       => "pause.svg",
    "play"        => "play.svg",
    "repeat"      => "repeat.svg",
    "repeat2"     => "repeat-2.svg",
    "search"      => "search.svg",
    "settings"    => "settings.svg",
    "shuffle"     => "shuffle.svg",
    "skipBack"    => "skip-back.svg",
    "skipForward" => "skip-forward.svg",
    "square"      => "square.svg",
    "sun"         => "sun.svg",
    "volume2"     => "volume-2.svg",
    "x"           => "x.svg",
}
