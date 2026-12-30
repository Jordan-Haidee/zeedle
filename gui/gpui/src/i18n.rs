use std::{collections::HashMap, sync::OnceLock};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Language {
    #[default]
    En,
    Zh,
    Es,
    Fr,
    De,
    Ru,
}

impl Language {
    pub(crate) const ALL: [Self; 6] = [Self::En, Self::Zh, Self::Es, Self::Fr, Self::De, Self::Ru];

    pub(crate) fn from_config(value: &str) -> Self {
        match value {
            "zh" | "zh-CN" => Self::Zh,
            "es" => Self::Es,
            "fr" => Self::Fr,
            "de" => Self::De,
            "ru" => Self::Ru,
            _ => Self::En,
        }
    }

    pub(crate) fn config_value(self) -> &'static str {
        match self {
            Self::En => "",
            Self::Zh => "zh",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::De => "de",
            Self::Ru => "ru",
        }
    }

    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Zh => "zh",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::De => "de",
            Self::Ru => "ru",
        }
    }

    fn locale_key(self) -> &'static str {
        match self {
            Self::Zh => "zh-CN",
            other => other.code(),
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Zh => "中文",
            Self::Es => "Español",
            Self::Fr => "Français",
            Self::De => "Deutsch",
            Self::Ru => "Русский",
        }
    }
}

pub(crate) fn translate(language: Language, key: &str) -> String {
    translations()
        .get(key)
        .and_then(|entry| entry.get(language.locale_key()))
        .cloned()
        .or_else(|| translations().get(key).and_then(|entry| entry.get("en")).cloned())
        .unwrap_or_else(|| key.to_owned())
}

fn translations() -> &'static HashMap<String, HashMap<String, String>> {
    static TRANSLATIONS: OnceLock<HashMap<String, HashMap<String, String>>> = OnceLock::new();
    TRANSLATIONS.get_or_init(|| parse(std::include_str!("../locales/app.yml")))
}

fn parse(text: &str) -> HashMap<String, HashMap<String, String>> {
    let mut result = HashMap::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("_version:") {
            continue;
        }
        if !line.starts_with(' ') && trimmed.ends_with(':') {
            current = Some(unquote(trimmed.trim_end_matches(':')));
            result.entry(current.clone().unwrap_or_default()).or_insert_with(HashMap::new);
            continue;
        }
        let Some((locale, value)) = trimmed.split_once(':') else {
            continue;
        };
        let Some(current) = current.as_ref() else {
            continue;
        };
        result
            .entry(current.clone())
            .or_default()
            .insert(locale.trim().to_owned(), unquote(value.trim()));
    }
    result
}

fn unquote(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .unwrap_or(value)
        .replace("\\\"", "\"")
        .replace("\\\\", "\\")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_reference_keys_and_falls_back_to_english() {
        assert_eq!(translate(Language::Zh, "Gallery"), "曲库");
        assert_eq!(translate(Language::En, "Gallery"), "Gallery");
        assert_eq!(translate(Language::Zh, "not-a-key"), "not-a-key");
    }

    #[test]
    fn parses_reference_language_values() {
        assert_eq!(Language::from_config("zh-CN"), Language::Zh);
        assert_eq!(Language::from_config("zh"), Language::Zh);
        assert_eq!(Language::from_config("fr"), Language::Fr);
        assert_eq!(Language::from_config("unknown"), Language::En);
        assert_eq!(Language::En.config_value(), "");
        assert_eq!(Language::Zh.config_value(), "zh");
    }
}
