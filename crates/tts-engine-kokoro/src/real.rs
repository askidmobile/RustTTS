use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use tracing::{debug, info, warn};
use tts_core::{AudioChunk, EngineKind, Lang, SynthesisOptions, TtsEngine, TtsError, TtsResult};

use crate::text::prepare_token_chunks;
use crate::vocab::Vocab;
use crate::voices::VoiceCatalog;
use crate::{DEFAULT_SPEED, SAMPLE_RATE, validate_synthesis_parameters};

const MODEL_CANDIDATES: [&str; 5] = [
    "kokoro-v1.0.onnx",
    "kokoro-v1.0.int8.onnx",
    "kokoro-v1.0.fp16.onnx",
    "model.onnx",
    "kokoro.onnx",
];
const VOICE_CANDIDATES: [&str; 2] = ["voices-v1.0.bin", "voices.bin"];
const MAX_MODEL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_INPUT_CHARS: usize = 100_000;
const MAX_CHUNK_SAMPLES: usize = SAMPLE_RATE as usize * 120;
const MAX_TOTAL_SAMPLES: usize = 100_000_000;
const SILENCE_BETWEEN_CHUNKS_SAMPLES: usize = SAMPLE_RATE as usize * 120 / 1_000;
const TRIM_FRAME_LENGTH: usize = 2_048;
const TRIM_HOP_LENGTH: usize = 512;
const TRIM_THRESHOLD_RATIO: f32 = 0.001;
const TRIM_PADDING_SAMPLES: usize = SAMPLE_RATE as usize * 20 / 1_000;

/// CPU ONNX implementation of the Kokoro-82M engine.
pub struct KokoroEngine {
    model: Option<Mutex<Model>>,
    speakers: Vec<String>,
}

struct Model {
    session: Session,
    voices: VoiceCatalog,
    vocab: Vocab,
}

struct AssetLayout {
    model_path: PathBuf,
    voices_path: PathBuf,
}

impl KokoroEngine {
    /// Create an unloaded Kokoro engine.
    pub fn new() -> Self {
        Self {
            model: None,
            speakers: Vec::new(),
        }
    }
}

impl Default for KokoroEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine for KokoroEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Kokoro
    }

    fn name(&self) -> &'static str {
        "Kokoro-82M"
    }

    fn load(
        &mut self,
        model_dir: &Path,
        _tokenizer_dir: &Path,
        _codec_dir: Option<&Path>,
        device_hint: &str,
    ) -> TtsResult<()> {
        validate_cpu_device(device_hint)?;
        let layout = resolve_asset_layout(model_dir)?;
        validate_model_file(&layout.model_path)?;

        let voices = VoiceCatalog::load(&layout.voices_path)?;
        let speakers = voices.names().to_vec();
        let vocab = Vocab::load_embedded()?;

        // Initialize the bundled G2P path before paying the cost of ONNX loading.
        prepare_token_chunks("Kokoro", Lang::En, "af_heart", &vocab)?;
        let session = load_session(&layout.model_path)?;

        self.model = Some(Mutex::new(Model {
            session,
            voices,
            vocab,
        }));
        self.speakers = speakers;

        info!(
            model = %layout.model_path.display(),
            voices = %layout.voices_path.display(),
            speakers = self.speakers.len(),
            sample_rate = SAMPLE_RATE,
            "Kokoro CPU engine loaded"
        );
        Ok(())
    }

    fn synthesize(&self, options: SynthesisOptions) -> TtsResult<AudioChunk> {
        reject_unsupported_controls(&options)?;
        let speed = options.speed.unwrap_or(DEFAULT_SPEED);
        validate_synthesis_parameters(speed)?;

        let text = options.text.trim();
        if text.is_empty() {
            return Err(TtsError::invalid_input("Kokoro text must not be empty"));
        }
        let input_chars = text.chars().count();
        if input_chars > MAX_INPUT_CHARS {
            return Err(TtsError::invalid_input(format!(
                "Kokoro input is too long: {input_chars} characters; maximum is {MAX_INPUT_CHARS}"
            )));
        }
        let language = options.language.unwrap_or(Lang::En);
        if language == Lang::Mixed {
            return Err(TtsError::invalid_input(
                "Kokoro does not support mixed-language auto-detection",
            ));
        }
        if language == Lang::Ru {
            warn!(
                "Kokoro v1.0 was not trained for Russian; using experimental eSpeak phonemes with an English voice"
            );
        }

        let model = self
            .model
            .as_ref()
            .ok_or_else(|| TtsError::inference("Kokoro engine is not loaded"))?;
        let mut model = model
            .lock()
            .map_err(|_| TtsError::internal("Kokoro model mutex is poisoned"))?;
        let speaker = model
            .voices
            .resolve_name(options.speaker.as_deref())?
            .to_string();
        let chunks = prepare_token_chunks(text, language, &speaker, &model.vocab)?;

        let mut pcm = Vec::new();
        for (index, tokens) in chunks.iter().enumerate() {
            let style = model.voices.style_for_tokens(&speaker, tokens.len())?;
            let raw_audio = model.infer_chunk(tokens, style, speed)?;
            let audio = trim_silence(raw_audio);
            if audio.is_empty() {
                return Err(TtsError::AudioDecode(format!(
                    "Kokoro produced only silence for chunk {}",
                    index + 1
                )));
            }
            if index != 0 {
                extend_checked(
                    &mut pcm,
                    std::iter::repeat_n(0.0, SILENCE_BETWEEN_CHUNKS_SAMPLES),
                )?;
            }
            extend_checked(&mut pcm, audio)?;
        }
        if pcm.is_empty() {
            return Err(TtsError::AudioDecode(
                "Kokoro produced an empty waveform".to_string(),
            ));
        }

        let end_ms = pcm.len() as f32 / SAMPLE_RATE as f32 * 1_000.0;
        debug!(
            chunks = chunks.len(),
            samples = pcm.len(),
            speaker,
            language = %language,
            speed,
            "Kokoro synthesis completed"
        );
        Ok(AudioChunk::new(pcm, SAMPLE_RATE, 0.0, end_ms))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru, Lang::En]
    }

    fn supported_speakers(&self) -> Vec<String> {
        self.speakers.clone()
    }

    fn is_loaded(&self) -> bool {
        self.model.is_some()
    }
}

impl Model {
    fn infer_chunk(&mut self, tokens: &[i64], style: Vec<f32>, speed: f32) -> TtsResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(TtsError::tokenization(
                "Kokoro cannot infer an empty token sequence",
            ));
        }
        let mut padded_tokens = Vec::new();
        padded_tokens
            .try_reserve_exact(tokens.len().saturating_add(2))
            .map_err(|error| {
                TtsError::ResourceExhausted(format!(
                    "failed to reserve Kokoro token tensor: {error}"
                ))
            })?;
        padded_tokens.push(0);
        padded_tokens.extend_from_slice(tokens);
        padded_tokens.push(0);

        let token_count = padded_tokens.len();
        let tokens_tensor = Tensor::from_array(([1, token_count], padded_tokens))
            .map_err(|error| ort_inference_error("create tokens tensor", error))?;
        let style_tensor = Tensor::from_array(([1, style.len()], style))
            .map_err(|error| ort_inference_error("create style tensor", error))?;
        let speed_tensor = Tensor::from_array(([1], vec![speed]))
            .map_err(|error| ort_inference_error("create speed tensor", error))?;

        let outputs = self
            .session
            .run(ort::inputs! {
                "tokens" => &tokens_tensor,
                "style" => &style_tensor,
                "speed" => &speed_tensor,
            })
            .map_err(|error| ort_inference_error("model inference", error))?;
        let output = ["audio", "waveform", "waveforms"]
            .iter()
            .find_map(|name| outputs.get(*name))
            .ok_or_else(|| {
                TtsError::inference(
                    "Kokoro ONNX graph did not return `audio`, `waveform`, or `waveforms`",
                )
            })?;
        let (shape, values) = output.try_extract_tensor::<f32>().map_err(|error| {
            TtsError::inference(format!("Kokoro audio output is not an f32 tensor: {error}"))
        })?;
        validate_audio_shape(shape, values.len())?;
        if values.is_empty() || values.len() > MAX_CHUNK_SAMPLES {
            return Err(TtsError::inference(format!(
                "Kokoro returned {} samples; expected 1..={MAX_CHUNK_SAMPLES}",
                values.len()
            )));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(TtsError::inference(
                "Kokoro audio output contains a non-finite value",
            ));
        }

        Ok(values
            .iter()
            .map(|sample| sample.clamp(-1.0, 1.0))
            .collect())
    }
}

fn reject_unsupported_controls(options: &SynthesisOptions) -> TtsResult<()> {
    let unsupported = [
        (options.temperature.is_some(), "temperature"),
        (options.top_k.is_some(), "top_k"),
        (options.top_p.is_some(), "top_p"),
        (options.repetition_penalty.is_some(), "repetition_penalty"),
        (options.max_tokens.is_some(), "max_tokens"),
        (options.quality_steps.is_some(), "quality_steps"),
        (options.seed.is_some(), "seed"),
    ]
    .into_iter()
    .filter_map(|(is_set, name)| is_set.then_some(name))
    .collect::<Vec<_>>();
    if !unsupported.is_empty() {
        return Err(TtsError::invalid_input(format!(
            "Kokoro does not support synthesis controls: {}",
            unsupported.join(", ")
        )));
    }
    Ok(())
}

fn validate_cpu_device(device_hint: &str) -> TtsResult<()> {
    match device_hint.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "cpu" => Ok(()),
        unsupported => Err(TtsError::config(format!(
            "Kokoro ONNX currently supports CPU inference only; got device `{unsupported}`"
        ))),
    }
}

fn resolve_asset_layout(model_dir: &Path) -> TtsResult<AssetLayout> {
    let (model_path, root) = if model_dir.is_file() {
        let parent = model_dir.parent().ok_or_else(|| {
            TtsError::config(format!(
                "Kokoro model file has no parent directory: {}",
                model_dir.display()
            ))
        })?;
        (model_dir.to_path_buf(), parent)
    } else if model_dir.is_dir() {
        let model_path = MODEL_CANDIDATES
            .iter()
            .map(|name| model_dir.join(name))
            .find(|path| path.is_file())
            .ok_or_else(|| {
                TtsError::config(format!(
                    "Kokoro model directory {} contains none of: {}",
                    model_dir.display(),
                    MODEL_CANDIDATES.join(", ")
                ))
            })?;
        (model_path, model_dir)
    } else {
        return Err(TtsError::config(format!(
            "Kokoro model path does not exist: {}",
            model_dir.display()
        )));
    };

    let voices_path = VOICE_CANDIDATES
        .iter()
        .map(|name| root.join(name))
        .find(|path| path.is_file())
        .ok_or_else(|| {
            TtsError::config(format!(
                "Kokoro voice archive not found in {}; expected {}",
                root.display(),
                VOICE_CANDIDATES.join(" or ")
            ))
        })?;
    Ok(AssetLayout {
        model_path,
        voices_path,
    })
}

fn validate_model_file(path: &Path) -> TtsResult<()> {
    let metadata = fs::metadata(path).map_err(|source| TtsError::ModelLoad {
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(TtsError::config(format!(
            "Kokoro model must be a non-empty regular file: {}",
            path.display()
        )));
    }
    if metadata.len() > MAX_MODEL_BYTES {
        return Err(TtsError::config(format!(
            "Kokoro model exceeds {MAX_MODEL_BYTES} bytes: {}",
            path.display()
        )));
    }
    Ok(())
}

fn load_session(path: &Path) -> TtsResult<Session> {
    Session::builder()
        .map_err(|error| ort_load_error(path, "create session builder", error))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|error| ort_load_error(path, "configure graph optimization", error.into()))?
        .commit_from_file(path)
        .map_err(|error| ort_load_error(path, "load ONNX graph", error))
}

fn validate_audio_shape(shape: &[i64], value_count: usize) -> TtsResult<()> {
    if shape.is_empty() || shape.len() > 3 {
        return Err(TtsError::inference(format!(
            "Kokoro audio output must have rank 1..=3, got {shape:?}"
        )));
    }
    let mut expected = 1_usize;
    for dimension in shape {
        let dimension = usize::try_from(*dimension).map_err(|_| {
            TtsError::inference(format!("Kokoro audio output has invalid shape {shape:?}"))
        })?;
        expected = expected.checked_mul(dimension).ok_or_else(|| {
            TtsError::ResourceExhausted("Kokoro audio shape overflows usize".to_string())
        })?;
    }
    if expected != value_count {
        return Err(TtsError::inference(format!(
            "Kokoro audio shape {shape:?} contains {expected} elements, but tensor exposes {value_count}"
        )));
    }
    if shape.len() > 1
        && shape[..shape.len() - 1]
            .iter()
            .any(|dimension| *dimension != 1)
    {
        return Err(TtsError::inference(format!(
            "Kokoro audio output leading dimensions must be 1, got {shape:?}"
        )));
    }
    Ok(())
}

fn trim_silence(samples: Vec<f32>) -> Vec<f32> {
    if samples.len() < TRIM_FRAME_LENGTH {
        return samples;
    }

    let mut rms_values = Vec::new();
    let mut offset = 0;
    while offset < samples.len() {
        let end = offset.saturating_add(TRIM_FRAME_LENGTH).min(samples.len());
        let frame = &samples[offset..end];
        let mean_square =
            frame.iter().map(|sample| sample * sample).sum::<f32>() / frame.len() as f32;
        rms_values.push(mean_square.sqrt());
        if end == samples.len() {
            break;
        }
        offset = offset.saturating_add(TRIM_HOP_LENGTH);
    }

    let peak = rms_values.iter().copied().fold(0.0_f32, f32::max);
    if peak <= f32::EPSILON {
        return Vec::new();
    }
    let threshold = peak * TRIM_THRESHOLD_RATIO;
    let Some(first) = rms_values.iter().position(|value| *value > threshold) else {
        return Vec::new();
    };
    let last = rms_values
        .iter()
        .rposition(|value| *value > threshold)
        .unwrap_or(first);
    let start = first
        .saturating_mul(TRIM_HOP_LENGTH)
        .saturating_sub(TRIM_PADDING_SAMPLES);
    let end = (last + 1)
        .saturating_mul(TRIM_HOP_LENGTH)
        .saturating_add(TRIM_FRAME_LENGTH)
        .saturating_add(TRIM_PADDING_SAMPLES)
        .min(samples.len());
    samples[start..end].to_vec()
}

fn extend_checked<I>(target: &mut Vec<f32>, values: I) -> TtsResult<()>
where
    I: IntoIterator<Item = f32>,
    I::IntoIter: ExactSizeIterator,
{
    let values = values.into_iter();
    let additional = values.len();
    let new_len = target
        .len()
        .checked_add(additional)
        .ok_or_else(|| TtsError::ResourceExhausted("audio length overflows usize".to_string()))?;
    if new_len > MAX_TOTAL_SAMPLES {
        return Err(TtsError::ResourceExhausted(format!(
            "Kokoro output would exceed {MAX_TOTAL_SAMPLES} samples"
        )));
    }
    target.try_reserve(additional).map_err(|error| {
        TtsError::ResourceExhausted(format!(
            "failed to reserve memory for Kokoro audio: {error}"
        ))
    })?;
    target.extend(values);
    Ok(())
}

fn ort_load_error(path: &Path, operation: &str, error: ort::Error) -> TtsError {
    TtsError::inference(format!(
        "failed to {operation} for Kokoro model {}: {error}",
        path.display()
    ))
}

fn ort_inference_error(operation: &str, error: ort::Error) -> TtsError {
    TtsError::inference(format!("Kokoro {operation} failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_cpu_devices() {
        assert!(validate_cpu_device("cpu").is_ok());
        assert!(validate_cpu_device("AUTO").is_ok());
        assert!(validate_cpu_device("metal").is_err());
        assert!(validate_cpu_device("cuda").is_err());
    }

    #[test]
    fn validates_supported_audio_shapes() {
        assert!(validate_audio_shape(&[24_000], 24_000).is_ok());
        assert!(validate_audio_shape(&[1, 24_000], 24_000).is_ok());
        assert!(validate_audio_shape(&[1, 1, 24_000], 24_000).is_ok());
        assert!(validate_audio_shape(&[2, 24_000], 48_000).is_err());
        assert!(validate_audio_shape(&[-1, 24_000], 24_000).is_err());
    }

    #[test]
    fn trims_silence_while_retaining_signal() {
        let mut samples = vec![0.0; 4_096];
        samples.extend(std::iter::repeat_n(0.25, 8_192));
        samples.extend(std::iter::repeat_n(0.0, 4_096));

        let trimmed = trim_silence(samples);
        assert!(!trimmed.is_empty());
        assert!(trimmed.len() < 16_384);
        assert!(trimmed.iter().any(|sample| *sample == 0.25));
    }
}
