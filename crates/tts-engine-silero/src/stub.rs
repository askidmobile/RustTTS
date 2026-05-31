use std::path::Path;
use tts_core::{EngineKind, Lang, SynthesisOptions, TtsEngine, TtsResult};

pub struct SileroEngine;

impl SileroEngine {
    pub fn new() -> Self {
        Self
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
            "Silero TTS требует feature `ort`. Соберите с --features ort".to_string(),
        ))
    }
    fn synthesize(&self, _opts: SynthesisOptions) -> TtsResult<tts_core::AudioChunk> {
        Err(tts_core::TtsError::inference(
            "Не реализован без feature ort".to_string(),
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
