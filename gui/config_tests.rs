//! Check each frontend's concrete enum spellings against the shared TOML format.
use super::{Config, PlayMode, SortKey};

#[test]
fn playback_and_sort_enums_match_shared_config() {
    let defaults = Config::default();
    assert_eq!(defaults.play_mode, PlayMode::InOrder);
    assert_eq!(defaults.sort_key, SortKey::BySongName);

    for (play_mode, mode_name, sort_key, sort_name) in [
        (PlayMode::InOrder, "InOrder", SortKey::BySongName, "BySongName"),
        (PlayMode::Recursive, "Recursive", SortKey::BySinger, "BySinger"),
        (PlayMode::Random, "Random", SortKey::ByDuration, "ByDuration"),
    ] {
        let config = Config {
            play_mode,
            sort_key,
            ..Config::default()
        };
        let text = config.to_toml().unwrap();
        assert!(text.contains(&format!(r#"play_mode = "{mode_name}""#)));
        assert!(text.contains(&format!(r#"sort_key = "{sort_name}""#)));
        assert_eq!(Config::from_toml(&text).unwrap(), config);
    }
}
