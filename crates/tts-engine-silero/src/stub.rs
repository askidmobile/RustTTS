use std::path::Path;

use tts_core::{AudioChunk, EngineKind, Lang, SynthesisOptions, TtsEngine, TtsError, TtsResult};

/// Silero metadata-only engine used when ONNX support is disabled.
pub struct SileroEngine;

impl SileroEngine {
    /// Create an unloaded Silero engine.
    pub fn new() -> Self {
        Self
    }
}

impl Default for SileroEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine for SileroEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Silero
    }
    fn name(&self) -> &'static str {
        "Silero V5 CIS Base"
    }
    fn load(
        &mut self,
        _model_dir: &Path,
        _tokenizer_dir: &Path,
        _codec_dir: Option<&Path>,
        _device_hint: &str,
    ) -> TtsResult<()> {
        Err(TtsError::inference(
            "Silero V5 CIS Base ONNX support is disabled; enable `tts-engine-silero/ort` (or runtime feature `silero`)",
        ))
    }
    fn synthesize(&self, _opts: SynthesisOptions) -> TtsResult<AudioChunk> {
        Err(TtsError::inference(
            "Silero V5 CIS Base ONNX support is disabled",
        ))
    }
    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru]
    }
    fn supported_speakers(&self) -> Vec<String> {
        Vec::new()
    }
    fn is_loaded(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_silero_metadata_without_onnx() {
        let engine = SileroEngine::new();
        assert_eq!(engine.kind(), EngineKind::Silero);
        assert_eq!(engine.supported_languages(), vec![Lang::Ru]);
        assert!(!engine.is_loaded());
    }
}
