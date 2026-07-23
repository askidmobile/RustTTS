//! Kokoro engine stub used when ONNX support is not compiled in.

use std::path::Path;

use tts_core::{AudioChunk, EngineKind, Lang, SynthesisOptions, TtsEngine, TtsError, TtsResult};

/// Placeholder engine that reports how to enable Kokoro support.
pub struct KokoroEngine;

impl KokoroEngine {
    /// Create an unloaded placeholder engine.
    pub fn new() -> Self {
        Self
    }
}

impl Default for KokoroEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine for KokoroEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Kokoro
    }

    fn name(&self) -> &'static str {
        "Kokoro-82M"
    }

    fn load(
        &mut self,
        _model_dir: &Path,
        _tokenizer_dir: &Path,
        _codec_dir: Option<&Path>,
        _device_hint: &str,
    ) -> TtsResult<()> {
        Err(feature_error())
    }

    fn synthesize(&self, _options: SynthesisOptions) -> TtsResult<AudioChunk> {
        Err(feature_error())
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru, Lang::En]
    }

    fn supported_speakers(&self) -> Vec<String> {
        Vec::new()
    }

    fn is_loaded(&self) -> bool {
        false
    }
}

fn feature_error() -> TtsError {
    TtsError::config("Kokoro ONNX support is disabled; enable the runtime `kokoro` feature")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_reports_feature_and_engine_metadata() {
        let mut engine = KokoroEngine::new();
        assert_eq!(engine.kind(), EngineKind::Kokoro);
        assert_eq!(engine.supported_languages(), vec![Lang::Ru, Lang::En]);
        assert!(!engine.is_loaded());

        let error = engine
            .load(Path::new("."), Path::new("."), None, "cpu")
            .expect_err("stub load must fail");
        assert!(error.to_string().contains("runtime `kokoro` feature"));
    }
}
