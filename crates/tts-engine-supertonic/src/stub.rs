use std::path::Path;

use tts_core::{AudioChunk, EngineKind, Lang, SynthesisOptions, TtsEngine, TtsError, TtsResult};

use crate::DEFAULT_SPEAKERS;

/// Supertonic engine placeholder for builds without ONNX Runtime support.
pub struct SupertonicEngine;

impl SupertonicEngine {
    /// Create an unloaded placeholder engine.
    pub fn new() -> Self {
        Self
    }
}

impl Default for SupertonicEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine for SupertonicEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Supertonic3
    }

    fn name(&self) -> &'static str {
        "Supertonic 3"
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
        vec![Lang::Ru, Lang::En, Lang::Mixed]
    }

    fn supported_speakers(&self) -> Vec<String> {
        DEFAULT_SPEAKERS.iter().map(ToString::to_string).collect()
    }

    fn is_loaded(&self) -> bool {
        false
    }
}

fn feature_error() -> TtsError {
    TtsError::config(
        "Supertonic 3 ONNX support is disabled; enable `tts-engine-supertonic/ort` (or runtime feature `supertonic`)",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_reports_feature_and_engine_metadata() {
        let mut engine = SupertonicEngine::new();
        assert_eq!(engine.kind(), EngineKind::Supertonic3);
        assert!(!engine.is_loaded());
        assert_eq!(
            engine.supported_languages(),
            vec![Lang::Ru, Lang::En, Lang::Mixed]
        );
        let error = engine
            .load(Path::new("."), Path::new("."), None, "cpu")
            .expect_err("stub load must fail");
        assert!(error.to_string().contains("tts-engine-supertonic/ort"));
    }
}
