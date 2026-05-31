//! Silero TTS engine (stub — запланирован).
//!
//! Реализация через ONNX Runtime (creat `ort` или `tract`).
//! Модели: silero-vad.onnx, silero-tts.onnx
//! Поддерживает: RU, EN, DE, ES, FR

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
            "Silero TTS ещё не реализован. Запланирован в следующих релизах.".to_string(),
        ))
    }

    fn synthesize(&self, _options: SynthesisOptions) -> TtsResult<tts_core::AudioChunk> {
        Err(tts_core::TtsError::inference(
            "Silero TTS ещё не реализован.".to_string(),
        ))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru, Lang::En]
    }

    fn supported_speakers(&self) -> Vec<String> {
        vec!["default".to_string()]
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }
}
