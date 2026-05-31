//! Real Silero TTS implementation using ONNX Runtime.

use std::path::Path;
use std::sync::OnceLock;

use tracing::info;
use tts_core::{AudioChunk, EngineKind, Lang, SynthesisOptions, TtsEngine, TtsResult};

static ORT_ENV: OnceLock<ort::Environment> = OnceLock::new();

fn get_ort_env() -> &'static ort::Environment {
    ORT_ENV.get_or_init(|| {
        ort::Environment::builder()
            .with_name("Silero TTS")
            .build()
            .expect("Failed to create ONNX Runtime environment")
    })
}

pub struct SileroEngine {
    session: Option<ort::Session>,
    sample_rate: u32,
    languages: Vec<Lang>,
}

impl SileroEngine {
    pub fn new() -> Self {
        Self {
            session: None,
            sample_rate: 24000,
            languages: vec![Lang::Ru, Lang::En],
        }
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
        model_dir: &Path,
        _tokenizer_dir: &Path,
        _codec_dir: Option<&Path>,
        _device_hint: &str,
    ) -> TtsResult<()> {
        let model_path = model_dir.join("silero-tts-ru.onnx");
        if !model_path.exists() {
            return Err(tts_core::TtsError::inference(format!(
                "Silero model not found: {}.\nDownload: python3 tools/silero/download_and_convert.py",
                model_path.display()
            )));
        }

        let env = get_ort_env();
        let session = ort::SessionBuilder::new(env.as_ref())
            .map_err(|e| tts_core::TtsError::inference(format!("ORT init: {e}")))?
            .with_model_from_file(&model_path)
            .map_err(|e| tts_core::TtsError::inference(format!("Model load: {e}")))?;

        self.session = Some(session);
        info!("Silero TTS loaded: {}", model_path.display());
        Ok(())
    }

    fn synthesize(&self, options: SynthesisOptions) -> TtsResult<AudioChunk> {
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| tts_core::TtsError::inference("Silero not loaded".to_string()))?;

        let text = &options.text;
        let sid = 0i64;

        let input = ort::Value::from_string(text)
            .map_err(|e| tts_core::TtsError::inference(format!("Input: {e}")))?;
        let lengths = ort::Value::from_tensor(&[text.len() as i64])
            .map_err(|e| tts_core::TtsError::inference(format!("Lengths: {e}")))?;
        let speaker = ort::Value::from_tensor(&[sid])
            .map_err(|e| tts_core::TtsError::inference(format!("Speaker: {e}")))?;

        let outputs = session
            .run(ort::inputs![input, lengths, speaker])
            .map_err(|e| tts_core::TtsError::inference(format!("Inference: {e}")))?;

        let audio = outputs["audio"]
            .try_extract_tensor::<f32>()
            .map_err(|e| tts_core::TtsError::inference(format!("Output: {e}")))?;

        let pcm: Vec<f32> = audio.iter().copied().collect();
        let max = pcm.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
        let scale = if max > 1.0 { 1.0 / max } else { 1.0 };
        let pcm: Vec<f32> = pcm.iter().map(|&s| (s * scale).clamp(-1.0, 1.0)).collect();

        let ms = (pcm.len() as f64 / self.sample_rate as f64 * 1000.0) as u64;
        Ok(AudioChunk::new(pcm, self.sample_rate, 0, ms))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        self.languages.clone()
    }
    fn supported_speakers(&self) -> Vec<String> {
        vec!["default".to_string()]
    }
    fn is_loaded(&self) -> bool {
        self.session.is_some()
    }
}
