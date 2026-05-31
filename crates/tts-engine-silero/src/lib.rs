//! Silero TTS engine.
//!
//! Для использования требуется установить `ort` (ONNX Runtime):
//! ```bash
//! cargo run --features ort -- synth --engine silero ...
//! ```
//!
//! Модель скачивается через:
//! ```bash
//! python3 tools/silero/download_and_convert.py
//! ```

#[cfg(feature = "ort")]
mod real;

#[cfg(not(feature = "ort"))]
mod stub;

#[cfg(feature = "ort")]
pub use real::SileroEngine;

#[cfg(not(feature = "ort"))]
pub use stub::SileroEngine;
