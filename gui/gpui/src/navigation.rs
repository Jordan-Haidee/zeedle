#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Page {
    Gallery,
    Search,
    Lyrics,
    Settings,
    About,
}

impl Page {
    pub(crate) fn index(self) -> i32 {
        match self {
            Self::Gallery => 0,
            Self::Search => 1,
            Self::Lyrics => 2,
            Self::Settings => 3,
            Self::About => 4,
        }
    }

    pub(crate) fn from_index(index: i32) -> Self {
        match index {
            1 => Self::Search,
            2 => Self::Lyrics,
            3 => Self::Settings,
            4 => Self::About,
            _ => Self::Gallery,
        }
    }

    pub(crate) fn on_content_double_click(self) -> Option<Self> {
        (self == Self::Lyrics).then_some(Self::Gallery)
    }

    pub(crate) fn shortcut(key: &str, editing: bool) -> Option<Self> {
        if editing {
            return None;
        }
        match key {
            "f1" => Some(Self::Gallery),
            "f2" => Some(Self::Search),
            "f3" => Some(Self::Lyrics),
            "f4" => Some(Self::Settings),
            "f5" => Some(Self::About),
            _ => None,
        }
    }

    #[cfg(any(test, feature = "offscreen"))]
    pub(crate) fn from_function_key(key: u8) -> Option<Self> {
        match key {
            1 => Some(Self::Gallery),
            2 => Some(Self::Search),
            3 => Some(Self::Lyrics),
            4 => Some(Self::Settings),
            5 => Some(Self::About),
            _ => None,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn function_keys_map_to_reference_pages() {
        assert_eq!(Page::from_function_key(1), Some(Page::Gallery));
        assert_eq!(Page::from_function_key(2), Some(Page::Search));
        assert_eq!(Page::from_function_key(3), Some(Page::Lyrics));
        assert_eq!(Page::from_function_key(4), Some(Page::Settings));
        assert_eq!(Page::from_function_key(5), Some(Page::About));
        assert_eq!(Page::from_function_key(6), None);
    }
}

#[cfg(test)]
mod shortcut_tests {
    use super::*;
    #[test]
    fn navigation_shortcuts_are_suppressed_while_editing() {
        assert_eq!(Page::shortcut("f2", false), Some(Page::Search));
        assert_eq!(Page::shortcut("f2", true), None);
        assert_eq!(Page::shortcut("space", false), None);
    }
}

#[cfg(test)]
mod pointer_tests {
    use super::Page;
    #[test]
    fn double_click_navigation_matches_reference() {
        assert_eq!(Page::Lyrics.on_content_double_click(), Some(Page::Gallery));
        assert_eq!(Page::Search.on_content_double_click(), None);
    }
}
