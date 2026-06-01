use std::path::Path;
use tts_core::{EngineKind, Lang, SynthesisOptions, TtsEngine, TtsResult};

pub struct SileroEngine;

impl SileroEngine {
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
        "Silero TTS"
    }
    fn load(
        &mut self,
        _model_dir: &Path,
        _tokenizer_dir: &Path,
        _codec_dir: Option<&Path>,
        _device_hint: &str,
    ) -> TtsResult<()> {
        Err(tts_core::TtsError::inference(
            "Silero TTS requires the `ort` feature. Build with --features ort.".to_string(),
        ))
    }
    fn synthesize(&self, _opts: SynthesisOptions) -> TtsResult<tts_core::AudioChunk> {
        Err(tts_core::TtsError::inference(
            "Not implemented without the `ort` feature.".to_string(),
        ))
    }
    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru, Lang::En]
    }
    fn supported_speakers(&self) -> Vec<String> {
        vec!["default".to_string()]
    }
    fn is_loaded(&self) -> bool {
        false
    }
}
