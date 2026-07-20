//! Supertonic 3 engine stub used when ONNX support is not compiled in.

use std::path::Path;

use tts_core::{EngineKind, Lang, SynthesisOptions, TtsEngine, TtsError, TtsResult};

/// Placeholder engine that reports how to enable Supertonic 3 support.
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
        Err(TtsError::inference(
            "Supertonic 3 requires the `supertonic` feature. Rebuild with `--features supertonic`."
                .to_string(),
        ))
    }

    fn synthesize(&self, _options: SynthesisOptions) -> TtsResult<tts_core::AudioChunk> {
        Err(TtsError::inference(
            "Supertonic 3 support is not compiled in".to_string(),
        ))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru, Lang::En, Lang::Mixed]
    }

    fn supported_speakers(&self) -> Vec<String> {
        ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"]
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    fn is_loaded(&self) -> bool {
        false
    }
}
