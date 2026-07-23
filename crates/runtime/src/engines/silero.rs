//! Silero V5 CIS Base stub used when the `silero` feature is disabled.

use std::path::Path;

use tts_core::{EngineKind, Lang, SynthesisOptions, TtsEngine, TtsResult};

pub struct SileroEngine {
    loaded: bool,
}

impl SileroEngine {
    pub fn new() -> Self {
        Self { loaded: false }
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
        Err(tts_core::TtsError::inference(
            "Silero V5 CIS Base requires the `silero` feature. Rebuild with `--features silero`."
                .to_string(),
        ))
    }

    fn synthesize(&self, _options: SynthesisOptions) -> TtsResult<tts_core::AudioChunk> {
        Err(tts_core::TtsError::inference(
            "Silero V5 CIS Base requires the `silero` feature.".to_string(),
        ))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru]
    }

    fn supported_speakers(&self) -> Vec<String> {
        Vec::new()
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }
}
