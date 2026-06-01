//! XTTS v2 engine (stub — запланирован).
//!
//! Реализация через candle (уже в зависимостях).
//! Требует: XTTS v2 weights (около 1.2B параметров).
//! Поддерживает: 17 языков, клонирование голоса по 3-сек аудио.

use std::path::Path;

use tts_core::{EngineKind, Lang, SynthesisOptions, TtsEngine, TtsResult};

pub struct XTTSEngine {
    loaded: bool,
}

impl XTTSEngine {
    pub fn new() -> Self {
        Self { loaded: false }
    }
}

impl Default for XTTSEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine for XTTSEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::XTTSv2
    }
    fn name(&self) -> &'static str {
        "XTTS v2"
    }

    fn load(
        &mut self,
        _model_dir: &Path,
        _tokenizer_dir: &Path,
        _codec_dir: Option<&Path>,
        _device_hint: &str,
    ) -> TtsResult<()> {
        Err(tts_core::TtsError::inference(
            "XTTS v2 is not yet implemented. Planned for future releases.".to_string(),
        ))
    }

    fn synthesize(&self, _options: SynthesisOptions) -> TtsResult<tts_core::AudioChunk> {
        Err(tts_core::TtsError::inference(
            "XTTS v2 is not yet implemented.".to_string(),
        ))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru, Lang::En, Lang::Mixed]
    }

    fn supported_speakers(&self) -> Vec<String> {
        vec![]
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }
}
