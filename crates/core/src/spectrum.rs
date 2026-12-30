use std::{
    f32::consts::PI,
    num::NonZero,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use rodio::Source;
use rustfft::{FftPlanner, num_complex::Complex};

pub const FFT_SIZE: usize = 256;
pub const SPECTRUM_BINS_PER_CH: usize = 24;
pub const SPECTRUM_BINS: usize = SPECTRUM_BINS_PER_CH * 2;

/// How often a window is analysed. The player panel redraws about every 80 ms
/// while playing, so anything faster is computed and thrown away unseen: nsh
/// ran an FFT for every 256-sample window (about 172 a second at 44.1 kHz).
pub const SPECTRUM_INTERVAL: Duration = Duration::from_millis(80);

#[must_use]
pub fn default_spectrum() -> Vec<f32> {
    vec![0.0; SPECTRUM_BINS]
}

/// One analysed window, sent by the tap to the FFT worker. Fixed-size arrays
/// keep the audio thread from allocating a buffer every few milliseconds.
pub struct SpectrumChunk {
    pub left: [f32; FFT_SIZE],
    pub right: [f32; FFT_SIZE],
}

pub struct TapSource<S> {
    inner: S,
    ch_count: u16,
    frame_index: u16,
    left: [f32; FFT_SIZE],
    right: [f32; FFT_SIZE],
    /// Samples collected towards the next window; one per frame.
    filled: usize,
    /// When the last window was sent, so windows between two analyses are
    /// dropped instead of queued.
    last_sent: Instant,
    tx: mpsc::SyncSender<SpectrumChunk>,
    spectrum_enabled: Arc<AtomicBool>,
}

impl<S> TapSource<S> {
    pub fn new(
        inner: S,
        tx: mpsc::SyncSender<SpectrumChunk>,
        spectrum_enabled: Arc<AtomicBool>,
    ) -> Self
    where
        S: Source<Item = f32>,
    {
        let ch_count = inner.channels().get();
        Self {
            inner,
            ch_count,
            frame_index: 0,
            left: [0.0; FFT_SIZE],
            right: [0.0; FFT_SIZE],
            filled: 0,
            // The first window is analysed at once, so a played song shows its
            // spectrum without waiting for the interval.
            last_sent: Instant::now().checked_sub(SPECTRUM_INTERVAL).unwrap_or_else(Instant::now),
            tx,
            spectrum_enabled,
        }
    }
}

impl<S> Iterator for TapSource<S>
where
    S: Source<Item = f32>,
{
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let sample = self.inner.next()?;
        let channel = self.frame_index;
        self.frame_index += 1;
        if self.frame_index >= self.ch_count {
            self.frame_index = 0;
        }

        if !self.spectrum_enabled.load(Ordering::Relaxed) {
            self.filled = 0;
            return Some(sample);
        }

        // One frame per sample: a mono sample fills both channels, and on a
        // stereo stream the right channel completes the frame.
        if self.ch_count <= 1 {
            self.left[self.filled] = sample;
            self.right[self.filled] = sample;
            self.filled += 1;
        } else if channel == 0 {
            self.left[self.filled] = sample;
        } else if channel == 1 {
            self.right[self.filled] = sample;
            self.filled += 1;
        }

        if self.filled >= FFT_SIZE {
            self.filled = 0;
            let now = Instant::now();
            if now.duration_since(self.last_sent) >= SPECTRUM_INTERVAL {
                self.last_sent = now;
                let _ = self.tx.try_send(SpectrumChunk {
                    left: self.left,
                    right: self.right,
                });
            }
        }

        Some(sample)
    }
}

impl<S> Source for TapSource<S>
where
    S: Source<Item = f32>,
{
    fn current_span_len(&self) -> Option<usize> {
        self.inner.current_span_len()
    }

    fn channels(&self) -> NonZero<u16> {
        self.inner.channels()
    }

    fn sample_rate(&self) -> NonZero<u32> {
        self.inner.sample_rate()
    }

    fn total_duration(&self) -> Option<Duration> {
        self.inner.total_duration()
    }

    fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
        self.frame_index = 0;
        self.filled = 0;
        self.inner.try_seek(pos)
    }
}

pub fn try_start_spectrum_worker(
    rx: mpsc::Receiver<SpectrumChunk>,
    spectrum: Arc<Mutex<Vec<f32>>>,
    spectrum_enabled: Arc<AtomicBool>,
) {
    thread::spawn(move || {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);
        let mut buffer = vec![
            Complex {
                re: 0.0,
                im: 0.0
            };
            FFT_SIZE
        ];
        let mut window = vec![0.0; FFT_SIZE];
        for (i, val) in window.iter_mut().enumerate() {
            *val = 0.5 - 0.5 * (2.0 * PI * i as f32 / (FFT_SIZE as f32)).cos();
        }
        let mut peak = 1e-6f32;
        let mut mags_left = vec![0.0; FFT_SIZE / 2];
        let mut mags_right = vec![0.0; FFT_SIZE / 2];

        while let Ok(mut chunk) = rx.recv() {
            if !spectrum_enabled.load(Ordering::Relaxed) {
                continue;
            }
            // The tap already paces the windows; draining keeps only the
            // newest one if the worker ever falls behind.
            while let Ok(newer) = rx.try_recv() {
                chunk = newer;
            }

            for i in 0..FFT_SIZE {
                buffer[i].re = chunk.left[i] * window[i];
                buffer[i].im = 0.0;
            }
            fft.process(&mut buffer);
            for (i, c) in buffer.iter().take(FFT_SIZE / 2).enumerate() {
                mags_left[i] = (c.re * c.re + c.im * c.im).sqrt();
            }

            for i in 0..FFT_SIZE {
                buffer[i].re = chunk.right[i] * window[i];
                buffer[i].im = 0.0;
            }
            fft.process(&mut buffer);
            for (i, c) in buffer.iter().take(FFT_SIZE / 2).enumerate() {
                mags_right[i] = (c.re * c.re + c.im * c.im).sqrt();
            }

            let mut max_mag = 0.0;
            for m in mags_left.iter().chain(mags_right.iter()) {
                if *m > max_mag {
                    max_mag = *m;
                }
            }
            if max_mag > peak {
                peak = max_mag;
            }
            if peak < 1e-6 {
                peak = 1e-6;
            }

            let bin_size = (mags_left.len() / SPECTRUM_BINS_PER_CH).max(1);
            let mut bars_left = [0.0; SPECTRUM_BINS_PER_CH];
            let mut bars_right = [0.0; SPECTRUM_BINS_PER_CH];
            for (b, bar) in bars_left.iter_mut().enumerate() {
                let start = b * bin_size;
                let end = if b == SPECTRUM_BINS_PER_CH - 1 {
                    mags_left.len()
                } else {
                    (b + 1) * bin_size
                };
                let mut sum = 0.0;
                for mag in mags_left.iter().take(end).skip(start) {
                    sum += mag;
                }
                let avg = sum / (end - start) as f32;
                let norm = (avg / peak).sqrt();
                *bar = norm.clamp(0.0, 1.0);
            }

            for (b, bar) in bars_right.iter_mut().enumerate() {
                let start = b * bin_size;
                let end = if b == SPECTRUM_BINS_PER_CH - 1 {
                    mags_right.len()
                } else {
                    (b + 1) * bin_size
                };
                let mut sum = 0.0;
                for mag in mags_right.iter().take(end).skip(start) {
                    sum += mag;
                }
                let avg = sum / (end - start) as f32;
                let norm = (avg / peak).sqrt();
                *bar = norm.clamp(0.0, 1.0);
            }

            peak *= 0.98;

            // The left channel is mirrored, as nsh draws it: lows at the
            // outside, highs towards the middle.
            let mut bars = [0.0; SPECTRUM_BINS];
            for (i, bar) in bars_left.iter().rev().enumerate() {
                bars[i] = *bar;
            }
            for (i, bar) in bars_right.iter().enumerate() {
                bars[SPECTRUM_BINS_PER_CH + i] = *bar;
            }
            if let Ok(mut guard) = spectrum.lock() {
                guard.copy_from_slice(&bars);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(samples: Vec<f32>) -> rodio::buffer::SamplesBuffer {
        rodio::buffer::SamplesBuffer::new(
            NonZero::new(2).unwrap(),
            NonZero::new(44_100).unwrap(),
            samples,
        )
    }

    #[test]
    fn the_tap_analyses_a_window_at_most_once_per_interval() {
        let (tx, rx) = mpsc::sync_channel(8);
        let enabled = Arc::new(AtomicBool::new(true));
        // Ten seconds of audio consumed far faster than real time: only the
        // first window fits in one interval, so the rest must be dropped.
        let mut tap = TapSource::new(source(vec![0.25; 44_100 * 2 * 10]), tx, enabled);
        for _ in 0..44_100 * 2 * 10 {
            tap.next();
        }
        let mut sent = 0;
        while rx.try_recv().is_ok() {
            sent += 1;
        }
        assert!(sent <= 2, "{sent} windows analysed in well under 80 ms");
    }

    #[test]
    fn a_mono_window_fills_both_channels() {
        let (tx, rx) = mpsc::sync_channel(8);
        let enabled = Arc::new(AtomicBool::new(true));
        let mono = rodio::buffer::SamplesBuffer::new(
            NonZero::new(1).unwrap(),
            NonZero::new(44_100).unwrap(),
            vec![0.5; FFT_SIZE],
        );
        let mut tap = TapSource::new(mono, tx, enabled);
        for _ in 0..FFT_SIZE {
            tap.next();
        }
        let chunk = rx.try_recv().expect("a window");
        assert!(chunk.left.iter().all(|sample| *sample == 0.5));
        assert!(chunk.right.iter().all(|sample| *sample == 0.5));
    }

    #[test]
    fn a_disabled_tap_sends_nothing() {
        let (tx, rx) = mpsc::sync_channel(8);
        let enabled = Arc::new(AtomicBool::new(false));
        let mut tap = TapSource::new(source(vec![0.5; FFT_SIZE * 4]), tx, enabled);
        for _ in 0..FFT_SIZE * 4 {
            tap.next();
        }
        assert!(rx.try_recv().is_err());
    }
}
