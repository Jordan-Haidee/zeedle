use std::{
    fs::File,
    io::BufReader,
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use crate::spectrum::{SpectrumChunk, TapSource, default_spectrum, try_start_spectrum_worker};
/// One snapshot of the audio worker.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct PlaybackState {
    pub position: f32,
    pub duration: f32,
    pub paused: bool,
    pub volume: f32,
    pub error: String,
    pub spectrum: Vec<f32>,
    pub completed: u32,
}

impl Default for PlaybackState {
    fn default() -> Self {
        Self {
            position: 0.0,
            duration: 0.0,
            paused: true,
            volume: 1.0,
            error: String::new(),
            spectrum: vec![0.0; crate::spectrum::SPECTRUM_BINS],
            completed: 0,
        }
    }
}

type Waker = Arc<dyn Fn() + Send + Sync>;
use rodio::{Decoder, DeviceSinkBuilder, MixerDeviceSink, Player, Source};

enum Command {
    Load(PathBuf, bool, Option<mpsc::Sender<Option<f32>>>),
    Stop,
    #[allow(dead_code)]
    Toggle,
    SetPaused(bool, mpsc::SyncSender<bool>),
    Seek(f32),
    Volume(f32),
}

struct Backend {
    tx: mpsc::Sender<Command>,
    state: Arc<Mutex<PlaybackState>>,
    spectrum: Arc<Mutex<Vec<f32>>>,
    spectrum_enabled: Arc<AtomicBool>,
    /// The app's waker, so the player panel redraws when the worker's state changes.
    waker: Arc<Mutex<Option<Waker>>>,
}

static BACKEND: OnceLock<Backend> = OnceLock::new();

/// A decoded track waiting for the output device: appended to the player on
/// the first play request. The device (and the spectrum worker) are opened
/// lazily, so an app that is only ever idle-paused neither enumerates audio
/// hardware nor runs a WASAPI stream.
struct Pending {
    source: TapSource<Decoder<BufReader<File>>>,
    seek: Duration,
}

/// The output device and its player, created on first use.
struct AudioOut {
    sink: Option<MixerDeviceSink>,
    player: Option<Player>,
    fft_rx: Option<mpsc::Receiver<SpectrumChunk>>,
    spectrum: Arc<Mutex<Vec<f32>>>,
    spectrum_enabled: Arc<AtomicBool>,
}

impl AudioOut {
    /// Opens the default output device and starts the spectrum
    /// worker; returns the player when the device is available.
    fn ensure(&mut self, state: &Arc<Mutex<PlaybackState>>) -> Option<&Player> {
        if self.player.is_none() {
            if let Some(rx) = self.fft_rx.take() {
                try_start_spectrum_worker(
                    rx,
                    Arc::clone(&self.spectrum),
                    Arc::clone(&self.spectrum_enabled),
                );
            }
            match DeviceSinkBuilder::open_default_sink() {
                Ok(mut sink) => {
                    sink.log_on_drop(false);
                    self.player = Some(Player::connect_new(sink.mixer()));
                    self.sink = Some(sink);
                }
                Err(error) => {
                    log::error!("audio output unavailable: {error}");
                    state.lock().unwrap().error = format!("Audio output unavailable: {error}");
                }
            }
        }
        self.player.as_ref()
    }
}

/// Appends the pending track to the player (opening the device first) and
/// plays it from its seek position. Returns whether the player is playing.
fn start_pending(
    out: &mut AudioOut,
    pending: &mut Option<Pending>,
    state: &Arc<Mutex<PlaybackState>>,
    counted_end: &mut bool,
) -> bool {
    if out.ensure(state).is_none() {
        return false;
    }
    let Some(pending_track) = pending.take() else {
        return out.player.as_ref().is_some_and(|player| !player.is_paused());
    };
    let volume = state.lock().unwrap().volume;
    let player = out.player.as_ref().unwrap();
    player.clear();
    player.pause();
    player.append(pending_track.source);
    // Always seek (even to zero): `get_pos` otherwise keeps reporting the
    // replaced source's position.
    let _ = player.try_seek(pending_track.seek);
    player.set_volume(volume);
    *counted_end = false;
    player.play();
    true
}

#[allow(clippy::collapsible_if)]
fn backend() -> &'static Backend {
    BACKEND.get_or_init(|| {
        let (tx, rx) = mpsc::channel();
        let state = Arc::new(Mutex::new(PlaybackState {
            position: 0.0,
            duration: 0.0,
            paused: true,
            volume: 1.0,
            error: String::new(),
            spectrum: default_spectrum(),
            completed: 0,
        }));
        let spectrum = Arc::new(Mutex::new(default_spectrum()));
        let spectrum_enabled = Arc::new(AtomicBool::new(true));
        let waker: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (fft_tx, fft_rx) = mpsc::sync_channel::<SpectrumChunk>(4);
            let thread_state = Arc::clone(&state);
            let thread_spectrum = Arc::clone(&spectrum);
            let thread_spectrum_enabled = Arc::clone(&spectrum_enabled);
            let thread_waker = Arc::clone(&waker);
            thread::Builder::new()
                .name("zeedle-audio".into())
                .spawn(move || {
                    log::info!("audio backend thread running");
                    let mut out = AudioOut {
                        sink: None,
                        player: None,
                        fft_rx: Some(fft_rx),
                        spectrum: thread_spectrum,
                        spectrum_enabled: Arc::clone(&thread_spectrum_enabled),
                    };
                    let mut pending: Option<Pending> = None;
                    let mut active_duration = 0.0;
                    let mut last_update = Instant::now();
                    // Set once per finished track, so the count moves once.
                    let mut counted_end = false;

                    loop {
                        let mut changed = false;
                        // While paused nothing on the worker side can change:
                        // the position is frozen and the track cannot end.
                        // Block on the channel (commands still wake it at
                        // once) instead of polling every 60 ms.
                        let playing = out
                            .player
                            .as_ref()
                            .is_some_and(|player| !player.is_paused() && !counted_end);
                        let timeout = if playing {
                            Duration::from_millis(60)
                        } else {
                            Duration::from_secs(3600)
                        };
                        match rx.recv_timeout(timeout) {
                            Ok(Command::Load(path, autoplay, reply)) => {
                                log::info!("loading audio file: {}", path.display());
                                let result = File::open(&path)
                                    .map_err(|error| error.to_string())
                                    .and_then(|file| {
                                        Decoder::try_from(file).map_err(|error| error.to_string())
                                    });
                                match result {
                                    Ok(source) => {
                                        active_duration = source
                                            .total_duration()
                                            .map_or(0.0, |d| d.as_secs_f32());
                                        let source = TapSource::new(
                                            source,
                                            fft_tx.clone(),
                                            Arc::clone(&thread_spectrum_enabled),
                                        );
                                        if autoplay || out.player.is_some() {
                                            pending = Some(Pending {
                                                source,
                                                seek: Duration::ZERO,
                                            });
                                            counted_end = false;
                                            if out.ensure(&thread_state).is_some() {
                                                // `get_pos` keeps the position of the
                                                // source this one replaced (a seek
                                                // before a load leaves it part-way in),
                                                // so the new track starts counted from
                                                // zero here.
                                                let player = out.player.as_ref().unwrap();
                                                player.clear();
                                                player.pause();
                                                let track = pending.take().unwrap();
                                                player.append(track.source);
                                                let _ = player.try_seek(Duration::ZERO);
                                                player.set_volume(
                                                    thread_state.lock().unwrap().volume,
                                                );
                                                if autoplay {
                                                    player.play();
                                                }
                                            } else {
                                                counted_end = true;
                                            }
                                        } else {
                                            pending = Some(Pending {
                                                source,
                                                seek: Duration::ZERO,
                                            });
                                            counted_end = true;
                                        }
                                        let mut state = thread_state.lock().unwrap();
                                        state.position = 0.0;
                                        state.duration = active_duration;
                                        state.paused = !autoplay
                                            || out
                                                .player
                                                .as_ref()
                                                .is_none_or(rodio::Player::is_paused);
                                        if autoplay && out.player.is_none() {
                                            continue;
                                        }
                                        state.error.clear();
                                        if let Some(tx) = reply {
                                            let _ = tx.send(Some(active_duration));
                                        }
                                        changed = true;
                                    }
                                    Err(error) => {
                                        log::error!("failed to load {}: {error}", path.display());
                                        thread_state.lock().unwrap().error = error;
                                    }
                                }
                            }
                            Ok(Command::SetPaused(paused, reply)) => {
                                if !paused && pending.is_some() {
                                    start_pending(
                                        &mut out,
                                        &mut pending,
                                        &thread_state,
                                        &mut counted_end,
                                    );
                                }
                                let actual = if let Some(player) = out.player.as_ref() {
                                    if paused {
                                        player.pause();
                                    } else if !player.empty() {
                                        player.play();
                                    }
                                    player.is_paused()
                                } else {
                                    true
                                };
                                thread_state.lock().unwrap().paused = actual;
                                let _ = reply.send(actual);
                                changed = true;
                            }
                            Ok(Command::Toggle) => {
                                if pending.is_some() && out.player.is_none() {
                                    start_pending(
                                        &mut out,
                                        &mut pending,
                                        &thread_state,
                                        &mut counted_end,
                                    );
                                } else if let Some(player) = out.player.as_ref() {
                                    if !player.empty() {
                                        if player.is_paused() {
                                            player.play();
                                        } else {
                                            player.pause();
                                        }
                                    }
                                }
                            }
                            Ok(Command::Stop) => {
                                if let Some(player) = out.player.as_ref() {
                                    player.clear();
                                }
                                pending = None;
                                active_duration = 0.0;
                                counted_end = true;
                                let mut state = thread_state.lock().unwrap();
                                state.position = 0.0;
                                state.duration = 0.0;
                                state.paused = true;
                                changed = true;
                            }
                            Ok(Command::Seek(seconds)) => {
                                if let Some(player) = out.player.as_ref() {
                                    if !player.empty() {
                                        if let Err(error) =
                                            player.try_seek(Duration::from_secs_f32(
                                                seconds.clamp(0.0, active_duration),
                                            ))
                                        {
                                            log::error!("failed to seek to {seconds}s: {error}");
                                            thread_state.lock().unwrap().error = error.to_string();
                                        }
                                        changed = true;
                                    }
                                } else if let Some(track) = pending.as_mut() {
                                    track.seek = Duration::from_secs_f32(
                                        seconds.clamp(0.0, active_duration),
                                    );
                                    thread_state.lock().unwrap().position =
                                        track.seek.as_secs_f32();
                                    changed = true;
                                }
                            }
                            Ok(Command::Volume(volume)) => {
                                if let Some(player) = out.player.as_ref() {
                                    player.set_volume(volume);
                                }
                                thread_state.lock().unwrap().volume = volume;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                        }

                        if changed || last_update.elapsed() >= Duration::from_millis(80) {
                            if let Some(player) = out.player.as_ref() {
                                let mut state = thread_state.lock().unwrap();
                                let before = (state.position, state.paused, state.completed);
                                if !player.empty() {
                                    state.position = player.get_pos().as_secs_f32();
                                    state.paused = player.is_paused();
                                } else if active_duration > 0.0 {
                                    state.position = active_duration;
                                    state.paused = true;
                                    if !counted_end {
                                        counted_end = true;
                                        state.completed = state.completed.wrapping_add(1);
                                    }
                                }
                                changed |=
                                    before != (state.position, state.paused, state.completed);
                            }
                            last_update = Instant::now();
                        }
                        // Redraw the player panel only when it has something new to show:
                        // the position, the pause state or a finished track.
                        if changed {
                            let waker = thread_waker.lock().unwrap().clone();
                            if let Some(waker) = waker {
                                waker();
                            }
                        }
                    }
                })
                .expect("could not start audio worker");
        }
        #[cfg(target_arch = "wasm32")]
        drop(rx);
        Backend {
            tx,
            state,
            spectrum,
            spectrum_enabled,
            waker,
        }
    })
}

/// Hands the audio worker the app's waker, so it can redraw the player panel
/// when the position, pause state or finished track changes.
pub fn set_waker(waker: Waker) {
    *backend().waker.lock().unwrap() = Some(waker);
}

#[must_use]
pub fn set_paused(paused: bool) -> bool {
    let (reply, received) = mpsc::sync_channel(1);
    if backend().tx.send(Command::SetPaused(paused, reply)).is_err() {
        return true;
    }
    received.recv().unwrap_or(true)
}

pub fn play(path: String, autoplay: bool) {
    let _ = backend().tx.send(Command::Load(PathBuf::from(path), autoplay, None));
}

pub fn stop() {
    let _ = backend().tx.send(Command::Stop);
}
#[allow(dead_code)]
pub fn toggle() {
    let _ = backend().tx.send(Command::Toggle);
}
pub fn seek(seconds: f32) {
    if !seconds.is_finite() {
        return;
    }
    let _ = backend().tx.send(Command::Seek(seconds));
}
pub fn set_volume(volume: f32) {
    let _ = backend().tx.send(Command::Volume(volume.clamp(0.0, 1.0)));
}

pub fn set_spectrum_enabled(enabled: bool) {
    let backend = backend();
    backend.spectrum_enabled.store(enabled, Ordering::Relaxed);
    if !enabled {
        *backend.spectrum.lock().unwrap() = default_spectrum();
    }
}

/// Poll track completion without copying the spectrum while the UI is hidden.
#[must_use]
pub fn completion_count() -> u32 {
    backend().state.lock().unwrap().completed
}

/// Copies the worker's state plus the spectrum the FFT worker last wrote
/// into `out`, reusing its existing allocations instead of cloning the
/// error string and spectrum buffer on every frame.
pub fn snapshot_into(out: &mut PlaybackState) {
    let backend = backend();
    {
        let state = backend.state.lock().unwrap();
        out.position = state.position;
        out.duration = state.duration;
        out.paused = state.paused;
        out.volume = state.volume;
        out.completed = state.completed;
        if out.error != state.error {
            out.error.clear();
            out.error.push_str(&state.error);
        }
    }
    let spectrum = backend.spectrum.lock().unwrap();
    if out.spectrum.len() == spectrum.len() {
        out.spectrum.copy_from_slice(&spectrum);
    } else {
        out.spectrum.clone_from(&spectrum);
    }
}

/// The spectrum bars alone, without taking the rest of the state.
#[allow(dead_code)]
#[must_use]
pub fn spectrum_now() -> Vec<f32> {
    backend().spectrum.lock().unwrap().clone()
}

/// Forget the last error the worker reported (the error bar was dismissed).
pub fn clear_error() {
    backend().state.lock().unwrap().error.clear();
}

#[must_use]
pub fn snapshot() -> PlaybackState {
    let mut state = PlaybackState::default();
    snapshot_into(&mut state);
    state
}

/// For background adapters that need the decoded duration before updating their UI.
#[must_use]
pub fn load_blocking(path: String) -> Option<f32> {
    let (tx, rx) = mpsc::channel();
    backend().tx.send(Command::Load(path.into(), true, Some(tx))).ok()?;
    rx.recv().ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paused_load_seek_and_stop_without_an_audio_device() {
        let path = std::env::temp_dir().join(format!("zeedle-{}-silent.wav", std::process::id()));
        // One second of unsigned 8-bit mono silence at 8 kHz.
        let mut wav = b"RIFF".to_vec();
        wav.extend(8036u32.to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend([1, 0, 1, 0]);
        wav.extend(8000u32.to_le_bytes().repeat(2));
        wav.extend([1, 0, 8, 0]);
        wav.extend(b"data");
        wav.extend(8000u32.to_le_bytes());
        wav.extend([128; 8000]);
        std::fs::write(&path, wav).unwrap();
        play(path.to_string_lossy().into_owned(), false);
        seek(0.5);
        set_volume(0.3);
        // The reply is ordered after the preceding commands.
        assert!(set_paused(true));
        let state = snapshot();
        assert_eq!(state.error, "");
        assert_eq!((state.duration, state.position, state.volume), (1.0, 0.5, 0.3));
        stop();
        assert!(set_paused(true));
        assert_eq!(snapshot().duration, 0.0);
        std::fs::remove_file(&path).unwrap();
        assert!(load_blocking(path.to_string_lossy().into_owned()).is_none());
        assert_ne!(snapshot().error, "");
    }
}
