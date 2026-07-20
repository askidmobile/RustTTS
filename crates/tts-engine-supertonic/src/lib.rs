//! Supertonic 3 text-to-speech engine.
//!
//! The default build provides a descriptive stub. Enable the `ort` feature to
//! run the official four-model Supertonic ONNX pipeline on CPU.

#[cfg(feature = "ort")]
use std::fs::File;
#[cfg(feature = "ort")]
use std::io::{Read, Take};
#[cfg(feature = "ort")]
use std::path::Path;

#[cfg(feature = "ort")]
use serde::de::DeserializeOwned;
#[cfg(feature = "ort")]
use tts_core::{TtsError, TtsResult};

#[cfg(any(feature = "ort", test))]
mod config;
#[cfg(any(feature = "ort", test))]
mod style;
#[cfg(any(feature = "ort", test))]
mod text;

#[cfg(feature = "ort")]
mod real;
#[cfg(not(feature = "ort"))]
mod stub;

#[cfg(feature = "ort")]
pub use real::SupertonicEngine;
#[cfg(not(feature = "ort"))]
pub use stub::SupertonicEngine;

/// Default number of flow-matching denoising steps.
pub const DEFAULT_QUALITY_STEPS: usize = 8;

/// Default speech speed multiplier.
pub const DEFAULT_SPEED: f32 = 1.05;

/// Minimum accepted number of denoising steps.
pub const MIN_QUALITY_STEPS: usize = 1;

/// Maximum accepted number of denoising steps.
pub const MAX_QUALITY_STEPS: usize = 100;

/// Minimum accepted speech speed multiplier.
pub const MIN_SPEED: f32 = 0.7;

/// Maximum accepted speech speed multiplier.
pub const MAX_SPEED: f32 = 2.0;

pub(crate) const DEFAULT_SPEAKERS: [&str; 10] =
    ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"];

#[cfg(feature = "ort")]
pub(crate) fn load_bounded_json<T: DeserializeOwned>(
    path: &Path,
    label: &str,
    max_bytes: usize,
) -> TtsResult<T> {
    let file = File::open(path).map_err(|source| TtsError::ModelLoad {
        path: path.to_path_buf(),
        source,
    })?;
    let metadata = file.metadata().map_err(TtsError::Io)?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(TtsError::config(format!(
            "Supertonic {label} must be a non-empty regular file: {}",
            path.display()
        )));
    }
    if metadata.len() > max_bytes as u64 {
        return Err(TtsError::config(format!(
            "Supertonic {label} exceeds the {max_bytes}-byte limit: {}",
            path.display()
        )));
    }

    let read_limit = max_bytes.checked_add(1).ok_or_else(|| {
        TtsError::ResourceExhausted("JSON read limit overflows usize".to_string())
    })?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(read_limit).map_err(|error| {
        TtsError::ResourceExhausted(format!(
            "failed to reserve memory for Supertonic {label}: {error}"
        ))
    })?;
    let mut reader: Take<File> = file.take(read_limit as u64);
    reader.read_to_end(&mut bytes).map_err(TtsError::Io)?;
    if bytes.len() > max_bytes {
        return Err(TtsError::config(format!(
            "Supertonic {label} exceeds the {max_bytes}-byte limit: {}",
            path.display()
        )));
    }

    serde_json::from_slice(&bytes).map_err(|error| {
        TtsError::Serialization(format!(
            "invalid Supertonic {label} {}: {error}",
            path.display()
        ))
    })
}

#[cfg(any(feature = "ort", test))]
pub(crate) fn validate_synthesis_parameters(
    speed: f32,
    quality_steps: usize,
) -> tts_core::TtsResult<()> {
    if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err(tts_core::TtsError::invalid_input(format!(
            "Supertonic speed must be finite and in {MIN_SPEED}..={MAX_SPEED}, got {speed}"
        )));
    }
    if !(MIN_QUALITY_STEPS..=MAX_QUALITY_STEPS).contains(&quality_steps) {
        return Err(tts_core::TtsError::invalid_input(format!(
            "Supertonic quality_steps must be in {MIN_QUALITY_STEPS}..={MAX_QUALITY_STEPS}, got {quality_steps}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_speed_and_quality_steps() {
        assert!(validate_synthesis_parameters(DEFAULT_SPEED, DEFAULT_QUALITY_STEPS).is_ok());
        assert!(validate_synthesis_parameters(MIN_SPEED, MIN_QUALITY_STEPS).is_ok());
        assert!(validate_synthesis_parameters(MAX_SPEED, MAX_QUALITY_STEPS).is_ok());

        assert!(validate_synthesis_parameters(f32::NAN, DEFAULT_QUALITY_STEPS).is_err());
        assert!(validate_synthesis_parameters(MIN_SPEED - 0.01, DEFAULT_QUALITY_STEPS).is_err());
        assert!(validate_synthesis_parameters(DEFAULT_SPEED, 0).is_err());
        assert!(validate_synthesis_parameters(DEFAULT_SPEED, MAX_QUALITY_STEPS + 1).is_err());
    }
}
