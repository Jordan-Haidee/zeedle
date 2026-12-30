use std::{f32::consts::PI, sync::Arc};

use rustfft::{Fft, FftPlanner, num_complex::Complex};
pub(crate) use zeedle_core::spectrum::{
    FFT_SIZE, SPECTRUM_BINS, SPECTRUM_BINS_PER_CH, default_spectrum,
};

/// Offline capture analysis for GPUI screenshots.
pub(crate) struct SpectrumAnalyzer {
    fft: Arc<dyn Fft<f32>>,
    buffer: Vec<Complex<f32>>,
    window: Vec<f32>,
    mags_left: Vec<f32>,
    mags_right: Vec<f32>,
    peak: f32,
}

impl SpectrumAnalyzer {
    pub(crate) fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);
        let mut window = vec![0.0; FFT_SIZE];
        for (i, val) in window.iter_mut().enumerate() {
            *val = 0.5 - 0.5 * (2.0 * PI * i as f32 / (FFT_SIZE as f32)).cos();
        }
        Self {
            fft,
            buffer: vec![
                Complex {
                    re: 0.0,
                    im: 0.0
                };
                FFT_SIZE
            ],
            window,
            mags_left: vec![0.0; FFT_SIZE / 2],
            mags_right: vec![0.0; FFT_SIZE / 2],
            peak: 1e-6,
        }
    }

    fn bars(mags: &[f32], peak: f32) -> Vec<f32> {
        let bin_size = (mags.len() / SPECTRUM_BINS_PER_CH).max(1);
        (0..SPECTRUM_BINS_PER_CH)
            .map(|b| {
                let start = b * bin_size;
                let end = if b == SPECTRUM_BINS_PER_CH - 1 {
                    mags.len()
                } else {
                    (b + 1) * bin_size
                };
                let mut sum = 0.0;
                for mag in mags.iter().take(end).skip(start) {
                    sum += mag;
                }
                let avg = sum / (end - start) as f32;
                (avg / peak).sqrt().clamp(0.0, 1.0)
            })
            .collect()
    }

    pub(crate) fn analyze(&mut self, left: &[f32], right: &[f32]) -> Vec<f32> {
        if left.len() != FFT_SIZE || right.len() != FFT_SIZE {
            return default_spectrum();
        }

        for i in 0..FFT_SIZE {
            self.buffer[i].re = left[i] * self.window[i];
            self.buffer[i].im = 0.0;
        }
        self.fft.process(&mut self.buffer);
        for (i, c) in self.buffer.iter().take(FFT_SIZE / 2).enumerate() {
            self.mags_left[i] = (c.re * c.re + c.im * c.im).sqrt();
        }

        for i in 0..FFT_SIZE {
            self.buffer[i].re = right[i] * self.window[i];
            self.buffer[i].im = 0.0;
        }
        self.fft.process(&mut self.buffer);
        for (i, c) in self.buffer.iter().take(FFT_SIZE / 2).enumerate() {
            self.mags_right[i] = (c.re * c.re + c.im * c.im).sqrt();
        }

        let mut max_mag = 0.0;
        for m in self.mags_left.iter().chain(self.mags_right.iter()) {
            if *m > max_mag {
                max_mag = *m;
            }
        }
        if max_mag > self.peak {
            self.peak = max_mag;
        }
        if self.peak < 1e-6 {
            self.peak = 1e-6;
        }

        let bars_left = Self::bars(&self.mags_left, self.peak);
        let bars_right = Self::bars(&self.mags_right, self.peak);
        self.peak *= 0.98;

        let mut bars = Vec::with_capacity(SPECTRUM_BINS);
        bars.extend(bars_left.into_iter().rev());
        bars.extend(bars_right);
        bars
    }
}
