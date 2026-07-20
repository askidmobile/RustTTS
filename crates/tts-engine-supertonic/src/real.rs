use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use tracing::{debug, info};
use tts_core::{AudioChunk, EngineKind, Lang, SynthesisOptions, TtsEngine, TtsError, TtsResult};

use crate::config::Config;
use crate::style::{STYLE_DP_SHAPE, STYLE_TTL_SHAPE, VoiceCatalog, VoiceStyle};
use crate::text::{MAX_CHUNK_CHARS, chunk_text, preprocess_text};
use crate::{
    DEFAULT_QUALITY_STEPS, DEFAULT_SPEAKERS, DEFAULT_SPEED, load_bounded_json,
    validate_synthesis_parameters,
};

const MODEL_FILES: [&str; 4] = [
    "duration_predictor.onnx",
    "text_encoder.onnx",
    "vector_estimator.onnx",
    "vocoder.onnx",
];
const SILENCE_BETWEEN_CHUNKS_SECONDS: f32 = 0.3;
const MAX_INPUT_CHARS: usize = 100_000;
const MAX_CHUNK_DURATION_SECONDS: f32 = 120.0;
const MAX_LATENT_ELEMENTS: usize = 248_112;
const MAX_CHUNK_OUTPUT_SAMPLES: usize = 5_293_056;
const MAX_TOTAL_SAMPLES: usize = 100_000_000;
const MAX_INDEXER_JSON_BYTES: usize = 4 * 1024 * 1024;
const MIN_INDEXER_ENTRIES: usize = 256;
const MAX_INDEXER_ENTRIES: usize = 0x11_0000;
const MAX_TOKEN_ID: i64 = 1_000_000;

/// CPU ONNX implementation of the Supertonic 3 engine.
pub struct SupertonicEngine {
    model: Option<Mutex<Model>>,
    speakers: Vec<String>,
}

struct Model {
    config: Config,
    text_processor: UnicodeProcessor,
    voices: VoiceCatalog,
    duration_predictor: Session,
    text_encoder: Session,
    vector_estimator: Session,
    vocoder: Session,
}

struct UnicodeProcessor {
    indexer: Vec<i64>,
}

struct PreparedText {
    ids: Vec<i64>,
    mask: Vec<f32>,
    length: usize,
}

struct AssetLayout {
    onnx_dir: PathBuf,
    voice_styles_dir: PathBuf,
}

impl SupertonicEngine {
    /// Create an unloaded Supertonic 3 engine.
    pub fn new() -> Self {
        Self {
            model: None,
            speakers: DEFAULT_SPEAKERS.iter().map(ToString::to_string).collect(),
        }
    }
}

impl Default for SupertonicEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine for SupertonicEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Supertonic3
    }

    fn name(&self) -> &'static str {
        "Supertonic 3"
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
        validate_model_files(&layout.onnx_dir)?;

        let config = Config::load(&layout.onnx_dir.join("tts.json"))?;
        let text_processor = UnicodeProcessor::load(&layout.onnx_dir.join("unicode_indexer.json"))?;
        let voices = VoiceCatalog::load(&layout.voice_styles_dir)?;
        let speakers = voices.names().to_vec();

        let duration_predictor = load_session(&layout.onnx_dir.join(MODEL_FILES[0]))?;
        let text_encoder = load_session(&layout.onnx_dir.join(MODEL_FILES[1]))?;
        let vector_estimator = load_session(&layout.onnx_dir.join(MODEL_FILES[2]))?;
        let vocoder = load_session(&layout.onnx_dir.join(MODEL_FILES[3]))?;

        self.model = Some(Mutex::new(Model {
            config,
            text_processor,
            voices,
            duration_predictor,
            text_encoder,
            vector_estimator,
            vocoder,
        }));
        self.speakers = speakers;

        info!(
            onnx_dir = %layout.onnx_dir.display(),
            voice_styles_dir = %layout.voice_styles_dir.display(),
            speakers = self.speakers.len(),
            "Supertonic 3 CPU engine loaded"
        );
        Ok(())
    }

    fn synthesize(&self, options: SynthesisOptions) -> TtsResult<AudioChunk> {
        let speed = options.speed.unwrap_or(DEFAULT_SPEED);
        let quality_steps = options.quality_steps.unwrap_or(DEFAULT_QUALITY_STEPS);
        validate_synthesis_parameters(speed, quality_steps)?;

        let text = options.text.trim();
        if text.is_empty() {
            return Err(TtsError::invalid_input("Supertonic text must not be empty"));
        }
        let input_chars = text.chars().count();
        if input_chars > MAX_INPUT_CHARS {
            return Err(TtsError::invalid_input(format!(
                "Supertonic input is too long: {input_chars} characters; maximum is {MAX_INPUT_CHARS}"
            )));
        }

        let language = language_tag(options.language.unwrap_or(Lang::Mixed));
        let chunks = chunk_text(text, MAX_CHUNK_CHARS);
        if chunks.is_empty() {
            return Err(TtsError::invalid_input(
                "Supertonic text did not contain a synthesizable chunk",
            ));
        }

        let model = self
            .model
            .as_ref()
            .ok_or_else(|| TtsError::inference("Supertonic 3 engine is not loaded"))?;
        let mut model = model
            .lock()
            .map_err(|_| TtsError::internal("Supertonic model mutex is poisoned"))?;
        let style = model.voices.resolve(options.speaker.as_deref())?.clone();
        let sample_rate = model.config.ae.sample_rate;
        let silence_samples =
            (SILENCE_BETWEEN_CHUNKS_SECONDS * sample_rate as f32).round() as usize;
        let mut rng = match options.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        let mut pcm = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let audio =
                model.infer_chunk(chunk, language, &style, quality_steps, speed, &mut rng)?;
            if index != 0 {
                extend_checked(&mut pcm, std::iter::repeat_n(0.0, silence_samples))?;
            }
            extend_checked(&mut pcm, audio)?;
        }
        if pcm.is_empty() {
            return Err(TtsError::AudioDecode(
                "Supertonic produced an empty waveform".to_string(),
            ));
        }

        let end_ms = pcm.len() as f32 / sample_rate as f32 * 1_000.0;
        debug!(
            chunks = chunks.len(),
            samples = pcm.len(),
            sample_rate,
            speed,
            quality_steps,
            "Supertonic synthesis completed"
        );
        Ok(AudioChunk::new(pcm, sample_rate, 0.0, end_ms))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru, Lang::En, Lang::Mixed]
    }

    fn supported_speakers(&self) -> Vec<String> {
        self.speakers.clone()
    }

    fn is_loaded(&self) -> bool {
        self.model.is_some()
    }
}

impl Model {
    fn infer_chunk(
        &mut self,
        text: &str,
        language: &str,
        style: &VoiceStyle,
        quality_steps: usize,
        speed: f32,
        rng: &mut StdRng,
    ) -> TtsResult<Vec<f32>> {
        let prepared = self.text_processor.prepare(text, language)?;
        let ids = Tensor::from_array(([1, prepared.length], prepared.ids))
            .map_err(|error| ort_inference_error("create text_ids tensor", error))?;
        let text_mask = Tensor::from_array(([1, 1, prepared.length], prepared.mask))
            .map_err(|error| ort_inference_error("create text_mask tensor", error))?;
        let style_dp = Tensor::from_array((STYLE_DP_SHAPE, style.dp.clone()))
            .map_err(|error| ort_inference_error("create style_dp tensor", error))?;
        let style_ttl = Tensor::from_array((STYLE_TTL_SHAPE, style.ttl.clone()))
            .map_err(|error| ort_inference_error("create style_ttl tensor", error))?;

        let predicted_duration = {
            let outputs = self
                .duration_predictor
                .run(ort::inputs! {
                    "text_ids" => &ids,
                    "style_dp" => &style_dp,
                    "text_mask" => &text_mask,
                })
                .map_err(|error| ort_inference_error("duration predictor", error))?;
            let (_, values) = extract_f32_output(&outputs, "duration")?;
            if values.len() != 1 {
                return Err(TtsError::inference(format!(
                    "Supertonic duration predictor returned {} values for one text",
                    values.len()
                )));
            }
            values[0]
        };
        if !predicted_duration.is_finite() || predicted_duration <= 0.0 {
            return Err(TtsError::inference(format!(
                "Supertonic duration predictor returned invalid duration {predicted_duration}"
            )));
        }
        let duration = predicted_duration / speed;
        if !duration.is_finite() || duration <= 0.0 || duration > MAX_CHUNK_DURATION_SECONDS {
            return Err(TtsError::inference(format!(
                "Supertonic adjusted chunk duration must be in 0..={MAX_CHUNK_DURATION_SECONDS} seconds, got {duration}"
            )));
        }

        let (text_embedding_shape, text_embedding) = {
            let outputs = self
                .text_encoder
                .run(ort::inputs! {
                    "text_ids" => &ids,
                    "style_ttl" => &style_ttl,
                    "text_mask" => &text_mask,
                })
                .map_err(|error| ort_inference_error("text encoder", error))?;
            extract_f32_output(&outputs, "text_emb")?
        };
        let text_embedding_shape = validated_shape(&text_embedding_shape, 3, "text_emb")?;
        validate_finite(&text_embedding, "text_emb")?;
        let text_embedding_tensor = Tensor::from_array((text_embedding_shape, text_embedding))
            .map_err(|error| ort_inference_error("create text_emb tensor", error))?;

        let sample_count = (duration * self.config.ae.sample_rate as f32).floor() as usize;
        if sample_count == 0 {
            return Err(TtsError::inference(
                "Supertonic duration produced zero output samples",
            ));
        }
        let latent_len = sample_count.div_ceil(self.config.chunk_size());
        let latent_channels = self.config.latent_channels();
        let latent_elements = latent_channels.checked_mul(latent_len).ok_or_else(|| {
            TtsError::ResourceExhausted("latent tensor size overflows usize".to_string())
        })?;
        if latent_elements > MAX_LATENT_ELEMENTS {
            return Err(TtsError::ResourceExhausted(format!(
                "Supertonic latent tensor requires {latent_elements} elements; maximum is {MAX_LATENT_ELEMENTS}"
            )));
        }
        let padded_sample_count = latent_len
            .checked_mul(self.config.chunk_size())
            .ok_or_else(|| {
                TtsError::ResourceExhausted("vocoder output size overflows usize".to_string())
            })?;
        if padded_sample_count > MAX_CHUNK_OUTPUT_SAMPLES {
            return Err(TtsError::ResourceExhausted(format!(
                "Supertonic vocoder output requires {padded_sample_count} samples; maximum is {MAX_CHUNK_OUTPUT_SAMPLES}"
            )));
        }

        let mut noisy_latent: Vec<f32> = Vec::new();
        noisy_latent
            .try_reserve_exact(latent_elements)
            .map_err(|error| {
                TtsError::ResourceExhausted(format!(
                    "failed to reserve memory for Supertonic latent tensor: {error}"
                ))
            })?;
        noisy_latent.extend((0..latent_elements).map(|_| -> f32 { StandardNormal.sample(rng) }));
        let latent_mask = Tensor::from_array(([1, 1, latent_len], vec![1.0_f32; latent_len]))
            .map_err(|error| ort_inference_error("create latent_mask tensor", error))?;
        let total_step = Tensor::from_array(([1], vec![quality_steps as f32]))
            .map_err(|error| ort_inference_error("create total_step tensor", error))?;

        for step in 0..quality_steps {
            let noisy_latent_tensor =
                Tensor::from_array(([1, latent_channels, latent_len], noisy_latent))
                    .map_err(|error| ort_inference_error("create noisy_latent tensor", error))?;
            let current_step = Tensor::from_array(([1], vec![step as f32]))
                .map_err(|error| ort_inference_error("create current_step tensor", error))?;
            let outputs = self
                .vector_estimator
                .run(ort::inputs! {
                    "noisy_latent" => &noisy_latent_tensor,
                    "text_emb" => &text_embedding_tensor,
                    "style_ttl" => &style_ttl,
                    "latent_mask" => &latent_mask,
                    "text_mask" => &text_mask,
                    "current_step" => &current_step,
                    "total_step" => &total_step,
                })
                .map_err(|error| {
                    ort_inference_error(&format!("vector estimator step {step}"), error)
                })?;
            let (shape, values) = extract_f32_output(&outputs, "denoised_latent")?;
            let shape = validated_shape(&shape, 3, "denoised_latent")?;
            if shape != [1, latent_channels, latent_len] {
                return Err(TtsError::inference(format!(
                    "Supertonic denoised_latent shape mismatch: expected {:?}, got {shape:?}",
                    [1, latent_channels, latent_len]
                )));
            }
            validate_finite(&values, "denoised_latent")?;
            noisy_latent = values;
        }

        let latent = Tensor::from_array(([1, latent_channels, latent_len], noisy_latent))
            .map_err(|error| ort_inference_error("create final latent tensor", error))?;
        let outputs = self
            .vocoder
            .run(ort::inputs! { "latent" => &latent })
            .map_err(|error| ort_inference_error("vocoder", error))?;
        let output = outputs.get("wav_tts").ok_or_else(|| {
            TtsError::inference("Supertonic ONNX graph did not return required output `wav_tts`")
        })?;
        let (raw_shape, values) = output.try_extract_tensor::<f32>().map_err(|error| {
            TtsError::inference(format!(
                "Supertonic output `wav_tts` is not an f32 tensor: {error}"
            ))
        })?;
        let raw_shape = raw_shape.to_vec();
        let shape = validated_shape(&raw_shape, 2, "wav_tts")?;
        if shape != [1, padded_sample_count] {
            return Err(TtsError::inference(format!(
                "Supertonic wav_tts shape mismatch: expected {:?}, got {shape:?}",
                [1, padded_sample_count]
            )));
        }
        if values.len() != padded_sample_count {
            return Err(TtsError::inference(format!(
                "Supertonic wav_tts data length mismatch: expected {padded_sample_count}, got {}",
                values.len()
            )));
        }
        validate_finite(values, "wav_tts")?;
        let mut waveform = Vec::new();
        waveform.try_reserve_exact(sample_count).map_err(|error| {
            TtsError::ResourceExhausted(format!(
                "failed to reserve memory for Supertonic waveform: {error}"
            ))
        })?;
        waveform.extend_from_slice(&values[..sample_count]);
        for sample in &mut waveform {
            *sample = sample.clamp(-1.0, 1.0);
        }
        Ok(waveform)
    }
}

impl UnicodeProcessor {
    fn load(path: &Path) -> TtsResult<Self> {
        let indexer: Vec<i64> = load_bounded_json(path, "Unicode indexer", MAX_INDEXER_JSON_BYTES)?;
        if !(MIN_INDEXER_ENTRIES..=MAX_INDEXER_ENTRIES).contains(&indexer.len()) {
            return Err(TtsError::config(format!(
                "Supertonic Unicode indexer length must be in {MIN_INDEXER_ENTRIES}..={MAX_INDEXER_ENTRIES}, got {}",
                indexer.len()
            )));
        }
        if indexer
            .iter()
            .any(|token| !(-1..=MAX_TOKEN_ID).contains(token))
        {
            return Err(TtsError::config(format!(
                "Supertonic Unicode indexer entries must be in -1..={MAX_TOKEN_ID}"
            )));
        }
        Ok(Self { indexer })
    }

    fn prepare(&self, text: &str, language: &str) -> TtsResult<PreparedText> {
        let processed = preprocess_text(text, language)?;
        let ids: Vec<i64> = processed
            .chars()
            .map(|character| self.indexer.get(character as usize).copied().unwrap_or(-1))
            .collect();
        if ids.is_empty() {
            return Err(TtsError::Tokenization(
                "Supertonic preprocessing returned no Unicode IDs".to_string(),
            ));
        }
        let length = ids.len();
        Ok(PreparedText {
            ids,
            mask: vec![1.0; length],
            length,
        })
    }
}

fn validate_cpu_device(device_hint: &str) -> TtsResult<()> {
    match device_hint.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "cpu" => Ok(()),
        unsupported => Err(TtsError::config(format!(
            "Supertonic 3 currently supports CPU inference only; got device `{unsupported}`"
        ))),
    }
}

fn language_tag(language: Lang) -> &'static str {
    match language {
        Lang::Ru => "ru",
        Lang::En => "en",
        Lang::Mixed => "na",
    }
}

fn resolve_asset_layout(model_dir: &Path) -> TtsResult<AssetLayout> {
    if !model_dir.is_dir() {
        return Err(TtsError::config(format!(
            "Supertonic model directory does not exist or is not a directory: {}",
            model_dir.display()
        )));
    }

    let (onnx_dir, root_layout) = if looks_like_onnx_dir(model_dir) {
        (model_dir.to_path_buf(), false)
    } else if looks_like_onnx_dir(&model_dir.join("onnx")) {
        (model_dir.join("onnx"), true)
    } else {
        return Err(TtsError::config(format!(
            "{} is neither a Supertonic ONNX directory nor an HF asset root containing onnx/",
            model_dir.display()
        )));
    };

    let voice_candidates = if root_layout {
        vec![model_dir.join("voice_styles")]
    } else {
        let mut candidates = vec![model_dir.join("voice_styles")];
        if let Some(parent) = model_dir.parent() {
            candidates.push(parent.join("voice_styles"));
        }
        candidates
    };
    let voice_styles_dir = voice_candidates
        .iter()
        .find(|candidate| candidate.is_dir())
        .cloned()
        .ok_or_else(|| {
            TtsError::config(format!(
                "Supertonic voice_styles directory not found; checked {}",
                voice_candidates
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;

    Ok(AssetLayout {
        onnx_dir,
        voice_styles_dir,
    })
}

fn looks_like_onnx_dir(path: &Path) -> bool {
    path.join("tts.json").is_file() && path.join("unicode_indexer.json").is_file()
}

fn validate_model_files(onnx_dir: &Path) -> TtsResult<()> {
    for file_name in MODEL_FILES {
        let path = onnx_dir.join(file_name);
        let metadata = fs::metadata(&path).map_err(|source| TtsError::ModelLoad {
            path: path.clone(),
            source,
        })?;
        if !metadata.is_file() || metadata.len() == 0 {
            return Err(TtsError::config(format!(
                "Supertonic model asset is not a non-empty file: {}",
                path.display()
            )));
        }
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

fn extract_f32_output(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
) -> TtsResult<(Vec<i64>, Vec<f32>)> {
    let output = outputs.get(name).ok_or_else(|| {
        TtsError::inference(format!(
            "Supertonic ONNX graph did not return required output `{name}`"
        ))
    })?;
    let (shape, values) = output.try_extract_tensor::<f32>().map_err(|error| {
        TtsError::inference(format!(
            "Supertonic output `{name}` is not an f32 tensor: {error}"
        ))
    })?;
    Ok((shape.to_vec(), values.to_vec()))
}

fn validated_shape(shape: &[i64], rank: usize, name: &str) -> TtsResult<Vec<usize>> {
    if shape.len() != rank {
        return Err(TtsError::inference(format!(
            "Supertonic output `{name}` must have rank {rank}, got shape {shape:?}"
        )));
    }
    shape
        .iter()
        .map(|dimension| {
            usize::try_from(*dimension).map_err(|_| {
                TtsError::inference(format!(
                    "Supertonic output `{name}` has invalid shape {shape:?}"
                ))
            })
        })
        .map(|result| {
            result.and_then(|dimension| {
                if dimension == 0 {
                    Err(TtsError::inference(format!(
                        "Supertonic output `{name}` has zero-sized shape {shape:?}"
                    )))
                } else {
                    Ok(dimension)
                }
            })
        })
        .collect()
}

fn validate_finite(values: &[f32], name: &str) -> TtsResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(TtsError::inference(format!(
            "Supertonic output `{name}` contains a non-finite value"
        )));
    }
    Ok(())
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
            "Supertonic output would exceed {MAX_TOTAL_SAMPLES} samples"
        )));
    }
    target.try_reserve(additional).map_err(|error| {
        TtsError::ResourceExhausted(format!(
            "failed to reserve memory for Supertonic audio: {error}"
        ))
    })?;
    target.extend(values);
    Ok(())
}

fn ort_load_error(path: &Path, operation: &str, error: ort::Error) -> TtsError {
    TtsError::inference(format!(
        "failed to {operation} for Supertonic model {}: {error}",
        path.display()
    ))
}

fn ort_inference_error(operation: &str, error: ort::Error) -> TtsError {
    TtsError::inference(format!("Supertonic {operation} failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_workspace_languages_to_supertonic_tags() {
        assert_eq!(language_tag(Lang::Ru), "ru");
        assert_eq!(language_tag(Lang::En), "en");
        assert_eq!(language_tag(Lang::Mixed), "na");
    }

    #[test]
    fn rejects_non_cpu_device_hints() {
        assert!(validate_cpu_device("cpu").is_ok());
        assert!(validate_cpu_device("AUTO").is_ok());
        assert!(validate_cpu_device("").is_ok());
        assert!(validate_cpu_device("cuda").is_err());
        assert!(validate_cpu_device("metal").is_err());
    }

    #[test]
    fn validates_onnx_output_shapes() {
        assert_eq!(
            validated_shape(&[1, 144, 20], 3, "latent").expect("shape"),
            vec![1, 144, 20]
        );
        assert!(validated_shape(&[1, -1, 20], 3, "latent").is_err());
        assert!(validated_shape(&[1, 20], 3, "latent").is_err());
    }
}
