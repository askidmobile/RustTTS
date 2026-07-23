//! Shared abstraction for pluggable TTS engines.
//!
//! Supports Qwen3-TTS, Supertonic 3, Kokoro, Silero TTS, XTTS v2, and other engines
//! through one interface.

use crate::error::TtsResult;
use crate::types::{AudioChunk, Lang};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Тип движка.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EngineKind {
    /// Qwen3-TTS — текущий основной движок.
    Qwen3,
    /// Supertonic 3 compact multilingual ONNX engine.
    Supertonic3,
    /// Kokoro-82M compact preset-voice ONNX engine.
    Kokoro,
    /// Silero V5 CIS Base — preset Russian voices through ONNX Runtime.
    Silero,
    /// XTTS v2 — через candle (планируется).
    XTTSv2,
}

impl EngineKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Qwen3 => "Qwen3-TTS",
            Self::Supertonic3 => "Supertonic 3",
            Self::Kokoro => "Kokoro-82M",
            Self::Silero => "Silero V5 CIS Base",
            Self::XTTSv2 => "XTTS v2",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            Self::Qwen3 => "CustomVoice, 16 codebooks, high quality",
            Self::Supertonic3 => "Fast on-device ONNX synthesis; RU/EN integration",
            Self::Kokoro => {
                "Fast 24 kHz ONNX synthesis with English voices and experimental Russian"
            }
            Self::Silero => "Fast 48 kHz ONNX synthesis with 29 Russian preset voices",
            Self::XTTSv2 => "Multi-voice, multi-language",
        }
    }

    pub fn all() -> Vec<Self> {
        vec![
            Self::Qwen3,
            Self::Supertonic3,
            Self::Kokoro,
            Self::Silero,
            Self::XTTSv2,
        ]
    }
}

/// Опции синтеза для любого движка.
#[derive(Debug, Clone)]
pub struct SynthesisOptions {
    /// Input text to synthesize.
    pub text: String,
    /// Voice or speaker name supported by the selected engine.
    pub speaker: Option<String>,
    /// Language hint for synthesis.
    pub language: Option<Lang>,
    /// Sampling temperature for autoregressive engines.
    pub temperature: Option<f32>,
    /// Top-k sampling limit for autoregressive engines.
    pub top_k: Option<usize>,
    /// Top-p sampling threshold for autoregressive engines.
    pub top_p: Option<f32>,
    /// Repetition penalty for autoregressive engines.
    pub repetition_penalty: Option<f32>,
    /// Maximum generated token count for autoregressive engines.
    pub max_tokens: Option<usize>,
    /// Engine-specific quality or denoising step count.
    pub quality_steps: Option<usize>,
    /// Speech speed multiplier.
    pub speed: Option<f32>,
    /// Random seed for engines with stochastic generation.
    pub seed: Option<u64>,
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
            quality_steps: None,
            speed: None,
            seed: None,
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

    /// Set the engine-specific quality or denoising step count.
    pub fn with_quality_steps(mut self, quality_steps: usize) -> Self {
        self.quality_steps = Some(quality_steps);
        self
    }

    /// Set the speech speed multiplier.
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = Some(speed);
        self
    }

    /// Set the random seed for reproducible synthesis.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_list_includes_supertonic3() {
        assert!(EngineKind::all().contains(&EngineKind::Supertonic3));
        assert_eq!(EngineKind::Supertonic3.name(), "Supertonic 3");
    }

    #[test]
    fn engine_list_includes_kokoro() {
        assert!(EngineKind::all().contains(&EngineKind::Kokoro));
        assert_eq!(EngineKind::Kokoro.name(), "Kokoro-82M");
    }

    #[test]
    fn engine_list_includes_silero() {
        assert!(EngineKind::all().contains(&EngineKind::Silero));
        assert_eq!(EngineKind::Silero.name(), "Silero V5 CIS Base");
    }

    #[test]
    fn synthesis_options_support_flow_matching_controls() {
        let options = SynthesisOptions::new("Hello")
            .with_quality_steps(8)
            .with_speed(1.05)
            .with_seed(42);

        assert_eq!(options.quality_steps, Some(8));
        assert_eq!(options.speed, Some(1.05));
        assert_eq!(options.seed, Some(42));
    }
}
