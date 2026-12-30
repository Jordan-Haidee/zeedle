#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SortField {
    Title,
    Artist,
    Duration,
}

pub(crate) struct Sort {
    pub(crate) field: SortField,
    pub(crate) ascending: bool,
}
impl Default for Sort {
    fn default() -> Self {
        Self {
            field: SortField::Title,
            ascending: true,
        }
    }
}
impl Sort {
    pub(crate) fn select(&mut self, field: SortField) {
        if self.field == field {
            self.ascending = !self.ascending;
        } else {
            self.field = field;
            self.ascending = true;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selecting_same_column_reverses_and_new_column_starts_ascending() {
        let mut sort = Sort::default();
        assert_eq!((sort.field, sort.ascending), (SortField::Title, true));
        sort.select(SortField::Title);
        assert_eq!((sort.field, sort.ascending), (SortField::Title, false));
        sort.select(SortField::Artist);
        assert_eq!((sort.field, sort.ascending), (SortField::Artist, true));
    }
}
