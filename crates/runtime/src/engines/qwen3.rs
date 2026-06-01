//! Qwen3-TTS engine — текущий основной движок.

use std::path::Path;
use std::sync::Arc;

use tracing::{info, instrument};

use tts_core::{EngineKind, Lang, SynthesisOptions, TtsEngine, TtsResult};

use crate::device::{DevicePreference, device_name, select_device};
use crate::pipeline::TtsPipeline;

const DEFAULT_SPEAKERS: &[&str] = &[
    "serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan",
];

/// Qwen3-TTS engine.
pub struct Qwen3Engine {
    pipeline: Option<Arc<TtsPipeline>>,
    speakers: Vec<String>,
    languages: Vec<Lang>,
}

impl Qwen3Engine {
    pub fn new() -> Self {
        Self {
            pipeline: None,
            speakers: DEFAULT_SPEAKERS.iter().map(|s| s.to_string()).collect(),
            languages: vec![Lang::Ru, Lang::En, Lang::Mixed],
        }
    }
}

impl Default for Qwen3Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine for Qwen3Engine {
    fn kind(&self) -> EngineKind {
        EngineKind::Qwen3
    }

    fn name(&self) -> &'static str {
        "Qwen3-TTS"
    }

    #[instrument(skip(self))]
    fn load(
        &mut self,
        model_dir: &Path,
        tokenizer_dir: &Path,
        codec_dir: Option<&Path>,
        device_hint: &str,
    ) -> TtsResult<()> {
        let preference = match device_hint.to_lowercase().as_str() {
            "cpu" => DevicePreference::Cpu,
            "metal" => DevicePreference::Metal,
            "cuda" => DevicePreference::Cuda,
            _ => DevicePreference::Auto,
        };
        let device = select_device(preference)
            .map_err(|e| tts_core::TtsError::inference(format!("device selection failed: {e}")))?;

        let codec_dir = match codec_dir {
            Some(dir) => dir.to_path_buf(),
            None => {
                let parent = model_dir.parent().ok_or_else(|| {
                    tts_core::TtsError::inference(format!(
                        "Cannot determine parent directory for model_dir: {}",
                        model_dir.display()
                    ))
                })?;
                parent.join("qwen3-tts-tokenizer")
            }
        };

        // Use F32 by default (F16 path has dtype issues in debug logging)
        let dtype = None;

        let pipeline = TtsPipeline::from_pretrained_with_dtype(
            model_dir,
            tokenizer_dir,
            &codec_dir,
            &device,
            dtype,
        )
        .map_err(|e| tts_core::TtsError::inference(format!("pipeline load failed: {e}")))?;

        self.pipeline = Some(Arc::new(pipeline));
        info!("Qwen3 engine loaded on {}", device_name(&device));
        Ok(())
    }

    #[instrument(skip(self))]
    fn synthesize(&self, options: SynthesisOptions) -> TtsResult<tts_core::AudioChunk> {
        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| tts_core::TtsError::inference("engine not loaded".to_string()))?;

        // Apply sampling parameters if provided
        if let Some(temp) = options.temperature {
            pipeline.set_sampling(
                temp,
                options.top_k.unwrap_or(50),
                options.top_p.unwrap_or(1.0),
                options.repetition_penalty.unwrap_or(1.05),
            );
        }

        pipeline.synthesize_with_speaker(
            &options.text,
            options.language,
            options.speaker.as_deref(),
        )
    }

    fn supported_languages(&self) -> Vec<Lang> {
        self.languages.clone()
    }

    fn supported_speakers(&self) -> Vec<String> {
        self.speakers.clone()
    }

    fn is_loaded(&self) -> bool {
        self.pipeline.is_some()
    }
}
