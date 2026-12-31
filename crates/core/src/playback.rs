//! Playback decisions for manual navigation and track completion.
//! Indices are relative to the caller's current queue order.
use crate::config::PlayMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum History {
    Append,
    Retrace,
    Keep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub index: usize,
    pub history: History,
}

#[must_use]
pub fn mode(name: &str) -> PlayMode {
    match name {
        "Recursive" | "repeat" | "recursive" => PlayMode::Recursive,
        "Random" | "random" => PlayMode::Random,
        _ => PlayMode::InOrder,
    }
}

/// A missing or invalid neighbor means that the adjacent history entry
/// is unavailable in the current queue.
#[must_use]
pub fn select(
    len: usize,
    current: Option<usize>,
    mode: PlayMode,
    forward: bool,
    neighbor: Option<usize>,
) -> Option<Step> {
    if len == 0 {
        return None;
    }
    let current = current.filter(|&i| i < len);
    if mode == PlayMode::Random
        && let Some(index) = neighbor.filter(|&i| i < len)
    {
        return Some(Step {
            index,
            history: History::Retrace,
        });
    }
    if forward
        && mode == PlayMode::Recursive
        && let Some(index) = current
    {
        return Some(Step {
            index,
            history: History::Keep,
        });
    }
    let index = if !forward {
        current.unwrap_or(0).checked_sub(1).unwrap_or(len - 1)
    } else if mode == PlayMode::Random {
        // Sample a queue with the current slot omitted, without allocating candidates.
        let skip = current.filter(|_| len > 1);
        let pick = fastrand::usize(0..len - usize::from(skip.is_some()));
        pick + usize::from(skip.is_some_and(|i| pick >= i))
    } else {
        current.map_or(0, |i| (i + 1) % len)
    };
    Some(Step {
        index,
        history: History::Append,
    })
}

/// Return the zero-based neighbor when the cursor counts the entries
/// through the current track. Never ask a UI model for an out-of-range row.
#[must_use]
pub fn adjacent_history(len: usize, cursor: usize, forward: bool) -> Option<usize> {
    if forward {
        (cursor < len).then_some(cursor)
    } else {
        cursor.checked_sub(2).filter(|&i| i < len)
    }
}

/// For players with browser-style navigation, all modes follow the
/// timeline first. Previous at its beginning replays the oldest track.
#[must_use]
pub fn select_timeline(
    len: usize,
    current: Option<usize>,
    mode: PlayMode,
    forward: bool,
    neighbor: Option<usize>,
) -> Option<Step> {
    if let Some(index) = neighbor.filter(|&i| i < len) {
        return Some(Step {
            index,
            history: History::Retrace,
        });
    }
    if !forward && let Some(index) = current.filter(|&i| i < len) {
        return Some(Step {
            index,
            history: History::Keep,
        });
    }
    select(len, current, mode, forward, None)
}

/// Track identities survive changes in display order. The cursor counts
/// entries through the current song, with zero denoting empty history.
#[derive(Debug, Clone, Default)]
pub struct PlayHistory<T> {
    entries: Vec<T>,
    cursor: usize,
}

impl<T> PlayHistory<T> {
    pub fn record(&mut self, track: T) {
        self.entries.truncate(self.cursor);
        self.entries.push(track);
        self.cursor = self.entries.len();
    }

    /// Resolve only the adjacent history entry. The caller records an
    /// Append decision when starting playback, just like a direct selection.
    pub fn navigate(
        &mut self,
        len: usize,
        current: Option<usize>,
        mode: PlayMode,
        forward: bool,
        locate: impl FnOnce(&T) -> Option<usize>,
    ) -> Option<Step> {
        let adjacent = adjacent_history(self.entries.len(), self.cursor, forward);
        let neighbor = adjacent
            .filter(|_| mode == PlayMode::Random)
            .and_then(|i| self.entries.get(i))
            .and_then(locate);
        let step = select(len, current, mode, forward, neighbor)?;
        if let Some(i) = adjacent
            && step.history == History::Retrace
        {
            self.cursor = i + 1;
        }
        Some(step)
    }
}

impl<T> From<T> for PlayHistory<T> {
    fn from(track: T) -> Self {
        Self {
            entries: vec![track],
            cursor: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PlayMode::{InOrder, Random, Recursive};

    #[test]
    fn boundaries_and_missing_tracks() {
        for mode in [InOrder, Random, Recursive] {
            for forward in [true, false] {
                assert_eq!(select(0, None, mode, forward, Some(0)), None);
                assert_eq!(select(1, Some(0), mode, forward, None).unwrap().index, 0);
            }
        }
        for current in [None, Some(9)] {
            assert_eq!(select(3, current, InOrder, true, None).unwrap().index, 0);
            assert_eq!(select(3, current, InOrder, false, None).unwrap().index, 2);
            assert_eq!(
                select(3, current, Recursive, true, None),
                Some(Step {
                    index: 0,
                    history: History::Append
                })
            );
        }
        assert_eq!(select(3, Some(2), InOrder, true, Some(1)).unwrap().index, 0);
        assert_eq!(select(3, Some(0), InOrder, false, None).unwrap().index, 2);
    }

    #[test]
    fn history_cursor_at_either_end() {
        assert_eq!(adjacent_history(0, 0, true), None);
        assert_eq!(adjacent_history(3, 1, false), None);
        assert_eq!(adjacent_history(3, 1, true), Some(1));
        assert_eq!(adjacent_history(3, 3, false), Some(1));
        assert_eq!(adjacent_history(3, 3, true), None);
    }

    #[test]
    fn timeline_precedes_mode_and_stops_at_oldest() {
        for mode in [InOrder, Random, Recursive] {
            for forward in [true, false] {
                assert_eq!(
                    select_timeline(3, Some(1), mode, forward, Some(2)),
                    Some(Step {
                        index: 2,
                        history: History::Retrace
                    })
                );
            }
            assert_eq!(
                select_timeline(3, Some(1), mode, false, None),
                Some(Step {
                    index: 1,
                    history: History::Keep
                })
            );
        }
        assert_eq!(
            select_timeline(3, Some(1), Recursive, true, None).unwrap().history,
            History::Keep
        );
        assert_eq!(select_timeline(3, Some(1), InOrder, true, None).unwrap().index, 2);
    }

    #[test]
    fn repeat_only_affects_next() {
        assert_eq!(
            select(3, Some(1), Recursive, true, Some(2)),
            Some(Step {
                index: 1,
                history: History::Keep
            })
        );
        assert_eq!(
            select(3, Some(1), Recursive, false, Some(2)),
            Some(Step {
                index: 0,
                history: History::Append
            })
        );
    }

    #[test]
    fn shuffle_excludes_current_even_with_stale_history() {
        for len in 2..32 {
            for i in 0..len {
                let step = select(len, Some(i), Random, true, Some(len)).unwrap();
                assert!(step.index < len && step.index != i);
                assert_eq!(step.history, History::Append);
            }
        }
    }

    #[test]
    fn retrace_after_reordering_then_branch() {
        let queue = ["c", "b", "a"];
        let mut history = PlayHistory {
            entries: vec!["a", "c", "removed"],
            cursor: 2,
        };
        let mut go = |current, forward| {
            let step = history
                .navigate(3, Some(current), Random, forward, |path| {
                    queue.iter().position(|p| p == path)
                })
                .unwrap();
            (step.index, step.history, history.cursor)
        };
        assert_eq!(go(0, false), (2, History::Retrace, 1));
        assert_eq!(go(2, false), (1, History::Append, 1));
        assert_eq!(go(2, true), (0, History::Retrace, 2));
        assert_eq!(go(0, true).1, History::Append);
        history.record("b");
        assert_eq!(history.entries, ["a", "c", "b"]);
        assert_eq!(history.cursor, 3);
    }
}
