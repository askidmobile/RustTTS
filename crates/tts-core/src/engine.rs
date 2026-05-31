//! TTS engine trait — абстракция для разных TTS движков.
//!
//! Позволяет подключать Qwen3-TTS, Silero TTS, XTTS v2 и другие
//! через единый интерфейс.

use crate::error::TtsResult;
use crate::types::{AudioChunk, Lang};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Тип движка.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EngineKind {
    /// Qwen3-TTS — текущий основной движок.
    Qwen3,
    /// Silero TTS — через ONNX Runtime.
    Silero,
    /// XTTS v2 — через candle (планируется).
    XTTSv2,
}

impl EngineKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Qwen3 => "Qwen3-TTS",
            Self::Silero => "Silero TTS",
            Self::XTTSv2 => "XTTS v2",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            Self::Qwen3 => "CustomVoice, 16 codebooks, high quality",
            Self::Silero => "ONNX-based, lightweight, good RU/EN",
            Self::XTTSv2 => "Multi-voice, multi-language",
        }
    }

    pub fn all() -> Vec<Self> {
        vec![Self::Qwen3, Self::Silero, Self::XTTSv2]
    }
}

/// Опции синтеза для любого движка.
#[derive(Debug, Clone)]
pub struct SynthesisOptions {
    pub text: String,
    pub speaker: Option<String>,
    pub language: Option<Lang>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub max_tokens: Option<usize>,
}

impl SynthesisOptions {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            speaker: None,
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: None,
        }
    }

    pub fn with_speaker(mut self, speaker: impl Into<String>) -> Self {
        self.speaker = Some(speaker.into());
        self
    }

    pub fn with_language(mut self, lang: Lang) -> Self {
        self.language = Some(lang);
        self
    }
}

/// Информация о состоянии движка.
#[derive(Debug, Clone, Serialize)]
pub struct EngineInfo {
    pub kind: EngineKind,
    pub loaded: bool,
    pub speakers: Vec<String>,
    pub languages: Vec<String>,
}

/// Единый трейт для всех TTS движков.
///
/// Каждый движок реализует этот трейт, после чего может быть
/// использован в `runtime::TtsPipeline` без изменений в UI.
pub trait TtsEngine: Send + Sync {
    /// Вернуть тип движка.
    fn kind(&self) -> EngineKind;

    /// Человеко-читаемое название.
    fn name(&self) -> &'static str;

    /// Загрузить модель из директории.
    fn load(
        &mut self,
        model_dir: &Path,
        tokenizer_dir: &Path,
        codec_dir: Option<&Path>,
        device_hint: &str,
    ) -> TtsResult<()>;

    /// Базовый синтез текста в аудио.
    fn synthesize(&self, options: SynthesisOptions) -> TtsResult<AudioChunk>;

    /// Получить список поддерживаемых языков.
    fn supported_languages(&self) -> Vec<Lang>;

    /// Получить список доступных спикеров.
    fn supported_speakers(&self) -> Vec<String>;

    /// Проверить, загружен ли движок.
    fn is_loaded(&self) -> bool;
}

/// Утилита для перебора доступных движков.
pub fn list_available_engines() -> Vec<EngineKind> {
    EngineKind::all()
}
