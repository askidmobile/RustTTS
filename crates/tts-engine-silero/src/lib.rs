//! Silero V5 CIS Base TTS engine.
//!
//! The shipped Rust runtime uses five ONNX graphs and a native Rust iSTFT. The
//! PyTorch source model is required only by the offline conversion tool:
//! ```bash
//! uv run tools/silero/download_and_convert.py
//! ```

#[cfg(feature = "ort")]
mod config;

#[cfg(feature = "ort")]
mod istft;

#[cfg(feature = "ort")]
mod real;

#[cfg(feature = "ort")]
mod text;

#[cfg(not(feature = "ort"))]
mod stub;

#[cfg(feature = "ort")]
pub use real::SileroEngine;

#[cfg(not(feature = "ort"))]
pub use stub::SileroEngine;
