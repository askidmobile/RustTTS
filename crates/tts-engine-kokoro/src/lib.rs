//! Kokoro-82M text-to-speech engine.
//!
//! The default build provides a descriptive stub. Enable the `ort` feature to
//! run the Kokoro v1.0 ONNX graph on CPU. Text is phonemized through the Rust
//! eSpeak NG binding; Python and Torch are not runtime dependencies.

#[cfg(feature = "ort")]
mod real;
#[cfg(not(feature = "ort"))]
mod stub;
#[cfg(any(feature = "ort", test))]
mod text;
#[cfg(any(feature = "ort", test))]
mod vocab;
#[cfg(feature = "ort")]
mod voices;

#[cfg(feature = "ort")]
pub use real::KokoroEngine;
#[cfg(not(feature = "ort"))]
pub use stub::KokoroEngine;

/// Kokoro v1.0 native sample rate.
pub const SAMPLE_RATE: u32 = 24_000;

/// Default speech speed multiplier.
pub const DEFAULT_SPEED: f32 = 1.0;

/// Minimum accepted speech speed multiplier.
pub const MIN_SPEED: f32 = 0.5;

/// Maximum accepted speech speed multiplier.
pub const MAX_SPEED: f32 = 2.0;

/// Default American English voice.
pub const DEFAULT_SPEAKER: &str = "af_heart";

/// Validate engine-specific synthesis controls.
#[cfg(any(feature = "ort", test))]
pub(crate) fn validate_synthesis_parameters(speed: f32) -> tts_core::TtsResult<()> {
    if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err(tts_core::TtsError::invalid_input(format!(
            "Kokoro speed must be finite and in {MIN_SPEED}..={MAX_SPEED}, got {speed}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_speed() {
        assert!(validate_synthesis_parameters(DEFAULT_SPEED).is_ok());
        assert!(validate_synthesis_parameters(MIN_SPEED).is_ok());
        assert!(validate_synthesis_parameters(MAX_SPEED).is_ok());

        assert!(validate_synthesis_parameters(f32::NAN).is_err());
        assert!(validate_synthesis_parameters(MIN_SPEED - 0.01).is_err());
        assert!(validate_synthesis_parameters(MAX_SPEED + 0.01).is_err());
    }
}
