use std::f32::consts::PI;
use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner};
use tts_core::{TtsError, TtsResult};

const MIN_ENVELOPE: f32 = 1e-12;

pub(crate) struct Istft {
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    window: Vec<f32>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

impl Istft {
    pub(crate) fn new(n_fft: usize, hop_length: usize, win_length: usize) -> TtsResult<Self> {
        if n_fft == 0
            || n_fft % 2 != 0
            || hop_length == 0
            || win_length != n_fft
            || hop_length >= win_length
        {
            return Err(TtsError::config(format!(
                "invalid Silero iSTFT configuration: n_fft={n_fft}, hop={hop_length}, win={win_length}"
            )));
        }
        let window = (0..win_length)
            .map(|index| 0.5 - 0.5 * (2.0 * PI * index as f32 / win_length as f32).cos())
            .collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let inverse = planner.plan_fft_inverse(n_fft);
        Ok(Self {
            n_fft,
            hop_length,
            win_length,
            window,
            inverse,
        })
    }

    pub(crate) fn synthesize(
        &self,
        magnitude: &[f32],
        cosine: &[f32],
        sine: &[f32],
        bins: usize,
        frames: usize,
    ) -> TtsResult<Vec<f32>> {
        let expected_bins = self.n_fft / 2 + 1;
        let elements = bins.checked_mul(frames).ok_or_else(|| {
            TtsError::ResourceExhausted("Silero spectrum size overflows usize".to_string())
        })?;
        if bins != expected_bins
            || frames == 0
            || magnitude.len() != elements
            || cosine.len() != elements
            || sine.len() != elements
        {
            return Err(TtsError::inference(format!(
                "Silero spectrum must have matching [{expected_bins}, frames] tensors; got bins={bins}, frames={frames}, lengths={}/{}/{}",
                magnitude.len(),
                cosine.len(),
                sine.len()
            )));
        }

        let output_size = frames
            .saturating_sub(1)
            .checked_mul(self.hop_length)
            .and_then(|size| size.checked_add(self.win_length))
            .ok_or_else(|| {
                TtsError::ResourceExhausted("Silero iSTFT output size overflows usize".to_string())
            })?;
        let mut output = vec![0.0_f32; output_size];
        let mut envelope = vec![0.0_f32; output_size];
        let mut spectrum = self.inverse.make_input_vec();
        let mut frame_output = self.inverse.make_output_vec();
        let normalization = self.n_fft as f32;

        for frame in 0..frames {
            for (bin, spectrum_value) in spectrum.iter_mut().enumerate().take(bins) {
                let index = bin * frames + frame;
                let magnitude_value = magnitude[index];
                let real = magnitude_value * cosine[index];
                let imaginary = if bin == 0 || bin + 1 == bins {
                    0.0
                } else {
                    magnitude_value * sine[index]
                };
                *spectrum_value = Complex32::new(real, imaginary);
            }
            self.inverse
                .process(&mut spectrum, &mut frame_output)
                .map_err(|error| {
                    TtsError::AudioDecode(format!("Silero inverse FFT failed: {error}"))
                })?;

            let offset = frame * self.hop_length;
            for index in 0..self.win_length {
                let window = self.window[index];
                output[offset + index] += frame_output[index] / normalization * window;
                envelope[offset + index] += window * window;
            }
        }

        let pad = (self.win_length - self.hop_length) / 2;
        let end = output_size.checked_sub(pad).ok_or_else(|| {
            TtsError::AudioDecode("Silero iSTFT crop exceeds the output size".to_string())
        })?;
        if pad >= end {
            return Err(TtsError::AudioDecode(
                "Silero iSTFT produced no samples after cropping".to_string(),
            ));
        }
        let mut waveform = Vec::with_capacity(end - pad);
        for index in pad..end {
            let divisor = envelope[index];
            if !divisor.is_finite() || divisor <= MIN_ENVELOPE {
                return Err(TtsError::AudioDecode(format!(
                    "Silero iSTFT window envelope is invalid at sample {index}: {divisor}"
                )));
            }
            let sample = output[index] / divisor;
            if !sample.is_finite() {
                return Err(TtsError::AudioDecode(format!(
                    "Silero iSTFT produced a non-finite sample at index {index}"
                )));
            }
            waveform.push(sample.clamp(-1.0, 1.0));
        }
        Ok(waveform)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_contains_one_hop_per_spectrum_frame() {
        let istft = Istft::new(8, 2, 8).expect("iSTFT");
        let bins = 5;
        let frames = 4;
        let mut magnitude = vec![0.0; bins * frames];
        let cosine = vec![1.0; bins * frames];
        let sine = vec![0.0; bins * frames];
        for value in magnitude.iter_mut().take(frames) {
            *value = 1.0;
        }

        let waveform = istft
            .synthesize(&magnitude, &cosine, &sine, bins, frames)
            .expect("waveform");
        assert_eq!(waveform.len(), frames * 2);
        assert!(waveform.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn rejects_mismatched_spectrum_shapes() {
        let istft = Istft::new(8, 2, 8).expect("iSTFT");
        assert!(istft.synthesize(&[1.0], &[1.0], &[0.0], 5, 4).is_err());
    }
}
