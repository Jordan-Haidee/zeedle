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
    match name.to_ascii_lowercase().as_str() {
        "recursive" | "repeat" => PlayMode::Recursive,
        "random" => PlayMode::Random,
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

/// Track identities survive changes in display order. The cursor counts
/// entries through the current song, with zero denoting empty history.
#[derive(Debug, Clone)]
pub struct PlayHistory<T> {
    entries: Vec<T>,
    cursor: usize,
}

impl<T> Default for PlayHistory<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            cursor: 0,
        }
    }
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

impl<T: PartialEq> PlayHistory<T> {
    /// Remove every entry equal to `track`, shifting the cursor so it
    /// still counts the entries through the same current song.
    pub fn remove(&mut self, track: &T) {
        let through = self.entries[..self.cursor.min(self.entries.len())]
            .iter()
            .filter(|entry| *entry != track)
            .count();
        self.entries.retain(|entry| entry != track);
        self.cursor = through;
    }
}

/// The single playback-selection state shared by every frontend.
///
/// Frontends own their widgets, song types and the audio device; this
/// type owns the queue-independent decisions of what plays next:
///
/// - the queue is the caller's track identities in displayed order;
/// - [`Self::step`] resolves the current track and any retraced history
///   entry in that queue, then applies the history side effect itself:
///   `Append` records (truncating the forward branch), `Retrace` moves
///   the cursor, `Recursive` forward (`Keep`) records nothing;
/// - a directly chosen track is [`Self::record`]ed by the caller;
/// - a restored, paused preview is *not* recorded — it is not a user
///   selection — so after a restart the history starts empty.
///
/// Track completion advances through the same [`Self::step`] with
/// `forward = true` as a manual Next, in every frontend.
#[derive(Debug, Clone)]
pub struct PlaybackSelection<T> {
    history: PlayHistory<T>,
}

impl<T> Default for PlaybackSelection<T> {
    fn default() -> Self {
        Self {
            history: PlayHistory::default(),
        }
    }
}

impl<T> From<T> for PlaybackSelection<T> {
    fn from(track: T) -> Self {
        Self {
            history: PlayHistory::from(track),
        }
    }
}

impl<T> PlaybackSelection<T> {
    /// Build from parts, for adapters that mirror the history in a UI
    /// model (the cursor counts entries through the current song).
    #[must_use]
    pub fn from_parts(entries: Vec<T>, cursor: usize) -> Self {
        let cursor = cursor.min(entries.len());
        Self {
            history: PlayHistory {
                entries,
                cursor,
            },
        }
    }

    /// The history entries and cursor, for adapters mirroring them.
    #[must_use]
    pub fn parts(&self) -> (&[T], usize) {
        (&self.history.entries, self.history.cursor)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.history.entries.is_empty()
    }

    pub fn record(&mut self, track: T) {
        self.history.record(track);
    }

    pub fn reset(&mut self) {
        self.history = PlayHistory::default();
    }
}

impl<T: Clone + PartialEq> PlaybackSelection<T> {
    /// Remove every history entry equal to `track` (e.g. a deleted song),
    /// keeping the cursor on the same current song.
    pub fn remove(&mut self, track: &T) {
        self.history.remove(track);
    }

    /// Choose the track for manual Next/Previous or track completion.
    ///
    /// `queue` holds the track identities in displayed order and
    /// `current` the identity currently loaded (`None`, or an identity
    /// absent from `queue`, means no current track). Returns the index
    /// into `queue` to play, having already applied the history side
    /// effect, so the caller only has to start that track — recording
    /// it again would duplicate the entry.
    pub fn step(
        &mut self,
        queue: &[T],
        current: Option<&T>,
        mode: PlayMode,
        forward: bool,
    ) -> Option<usize> {
        let locate = |track: &T| queue.iter().position(|entry| entry == track);
        let current = current.and_then(locate);
        let step = self.history.navigate(queue.len(), current, mode, forward, locate)?;
        if step.history == History::Append {
            self.history.record(queue[step.index].clone());
        }
        Some(step.index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PlayMode::{InOrder, Random, Recursive};

    #[test]
    fn mode_names_parse_case_insensitively() {
        for name in ["Recursive", "recursive", "RECURSIVE", "repeat", "Repeat", "REPEAT"] {
            assert_eq!(mode(name), Recursive, "{name}");
        }
        for name in ["Random", "random", "RANDOM"] {
            assert_eq!(mode(name), Random, "{name}");
        }
        for name in ["InOrder", "inOrder", "order", ""] {
            assert_eq!(mode(name), InOrder, "{name}");
        }
    }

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
    fn state_step_applies_the_shared_mode_semantics() {
        let queue = ["a", "b", "c"];
        let mut state = PlaybackSelection::default();
        // No current track: Next takes the first, Previous the last.
        assert_eq!(state.step(&queue, None, InOrder, true), Some(0));
        assert_eq!(state.parts(), (["a"].as_slice(), 1));
        assert_eq!(state.step(&queue, Some(&"a"), InOrder, true), Some(1));
        assert_eq!(state.step(&queue, Some(&"b"), InOrder, false), Some(0));
        assert_eq!(state.parts(), (["a", "b", "a"].as_slice(), 3));
        // The sequential InOrder Next appends the following track.
        assert_eq!(state.step(&queue, Some(&"b"), InOrder, true), Some(2));
        // Recursive Next keeps the current track and records nothing,
        // Previous stays sequential.
        assert_eq!(state.step(&queue, Some(&"c"), Recursive, true), Some(2));
        assert_eq!(state.parts().1, 4);
        assert_eq!(state.step(&queue, Some(&"c"), Recursive, false), Some(1));
        assert_eq!(state.parts(), (["a", "b", "a", "c", "b"].as_slice(), 5));
    }

    #[test]
    fn state_step_retraces_only_in_random_and_truncates_on_append() {
        let queue = ["a", "b", "c"];
        let mut state = PlaybackSelection::default();
        for track in ["a", "b", "c"] {
            state.record(track);
        }
        // Random Previous retraces without recording.
        assert_eq!(state.step(&queue, Some(&"c"), Random, false), Some(1));
        assert_eq!(state.parts(), (["a", "b", "c"].as_slice(), 2));
        // Random Next retraces forward again.
        assert_eq!(state.step(&queue, Some(&"b"), Random, true), Some(2));
        assert_eq!(state.parts(), (["a", "b", "c"].as_slice(), 3));
        // Going back in Random, then an InOrder Previous branches: the
        // forward entry is truncated before the pick is recorded.
        assert_eq!(state.step(&queue, Some(&"c"), Random, false), Some(1));
        assert_eq!(state.step(&queue, Some(&"b"), InOrder, false), Some(0));
        assert_eq!(state.parts(), (["a", "b", "a"].as_slice(), 3));
        // Random Next at the head of the timeline picks a fresh track
        // (never the current one) and records it.
        let pick = state.step(&queue, Some(&"a"), Random, true).unwrap();
        assert_ne!(queue[pick], "a");
        assert_eq!(state.parts().0.last(), Some(&queue[pick]));
        // Empty queue and unknown current track are safe.
        assert_eq!(state.step(&[], Some(&"a"), Random, true), None);
        assert_eq!(state.step(&queue, Some(&"gone"), InOrder, true), Some(0));
    }

    #[test]
    fn state_remove_keeps_the_cursor_on_the_current_song() {
        let mut state = PlaybackSelection::from_parts(vec!["a", "b", "c", "d"], 2);
        state.remove(&"c");
        assert_eq!(state.parts(), (["a", "b", "d"].as_slice(), 2));
        state.remove(&"a");
        assert_eq!(state.parts(), (["b", "d"].as_slice(), 1));
        state.remove(&"b");
        assert_eq!(state.parts(), (["d"].as_slice(), 0));
        assert!(!state.is_empty());
        state.reset();
        assert!(state.is_empty());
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
