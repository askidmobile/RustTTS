use std::fs;
use std::path::Path;
use std::sync::Mutex;

use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use tracing::{debug, info};
use tts_core::{AudioChunk, EngineKind, Lang, SynthesisOptions, TtsEngine, TtsError, TtsResult};

use crate::config::{CONFIG_FILE, Config, MODEL_FILES};
use crate::istft::Istft;
use crate::text::Tokenizer;

const DEFAULT_SPEED: f32 = 1.0;
const MIN_SPEED: f32 = 0.5;
const MAX_SPEED: f32 = 2.0;
const ENCODER_CHANNELS: usize = 128;
const MEL_CHANNELS: usize = 192;
const MAX_MODEL_FRAMES: usize = 5_000;
const MAX_INPUT_CHARS: usize = 100_000;
const MAX_MODEL_FILE_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_TOTAL_SAMPLES: usize = 100_000_000;
const SILENCE_BETWEEN_CHUNKS_SECONDS: f32 = 0.2;

/// CPU ONNX implementation of Silero V5 CIS Base.
pub struct SileroEngine {
    model: Option<Mutex<Model>>,
    speakers: Vec<String>,
}

struct Model {
    config: Config,
    tokenizer: Tokenizer,
    duration_predictor: Session,
    pitch_predictor: Session,
    mel_encoder: Session,
    mel_decoder: Session,
    vocoder: Session,
    istft: Istft,
}

impl SileroEngine {
    /// Create an unloaded Silero engine.
    pub fn new() -> Self {
        Self {
            model: None,
            speakers: Vec::new(),
        }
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
        "Silero V5 CIS Base"
    }

    fn load(
        &mut self,
        model_dir: &Path,
        _tokenizer_dir: &Path,
        _codec_dir: Option<&Path>,
        device_hint: &str,
    ) -> TtsResult<()> {
        validate_cpu_device(device_hint)?;
        validate_model_dir(model_dir)?;

        let config = Config::load(model_dir)?;
        let tokenizer = Tokenizer::new(&config.symbols, config.bos_id, config.eos_id)?;
        let speakers = config.russian_speakers();
        let istft = Istft::new(config.n_fft, config.hop_length, config.win_length)?;
        let duration_predictor = load_session(&model_dir.join(MODEL_FILES[0]))?;
        let pitch_predictor = load_session(&model_dir.join(MODEL_FILES[1]))?;
        let mel_encoder = load_session(&model_dir.join(MODEL_FILES[2]))?;
        let mel_decoder = load_session(&model_dir.join(MODEL_FILES[3]))?;
        let vocoder = load_session(&model_dir.join(MODEL_FILES[4]))?;

        let sample_rate = config.sample_rate;
        let default_speaker = config.default_speaker.clone();
        self.model = Some(Mutex::new(Model {
            config,
            tokenizer,
            duration_predictor,
            pitch_predictor,
            mel_encoder,
            mel_decoder,
            vocoder,
            istft,
        }));
        self.speakers = speakers;

        info!(
            model_dir = %model_dir.display(),
            speakers = self.speakers.len(),
            default_speaker,
            sample_rate,
            "Silero V5 CIS Base CPU engine loaded"
        );
        Ok(())
    }

    fn synthesize(&self, options: SynthesisOptions) -> TtsResult<AudioChunk> {
        reject_unsupported_controls(&options)?;
        let speed = options.speed.unwrap_or(DEFAULT_SPEED);
        validate_speed(speed)?;
        if options.language.unwrap_or(Lang::Ru) != Lang::Ru {
            return Err(TtsError::invalid_input(
                "Silero V5 CIS Base is currently integrated for Russian (`--lang ru`) only",
            ));
        }

        let text = options.text.trim();
        if text.is_empty() {
            return Err(TtsError::invalid_input("Silero text must not be empty"));
        }
        let input_chars = text.chars().count();
        if input_chars > MAX_INPUT_CHARS {
            return Err(TtsError::invalid_input(format!(
                "Silero input is too long: {input_chars} characters; maximum is {MAX_INPUT_CHARS}"
            )));
        }

        let model = self
            .model
            .as_ref()
            .ok_or_else(|| TtsError::inference("Silero engine is not loaded"))?;
        let mut model = model
            .lock()
            .map_err(|_| TtsError::internal("Silero model mutex is poisoned"))?;
        let (speaker, speaker_id) = model
            .config
            .resolve_russian_speaker(options.speaker.as_deref())?;
        let chunks = model.tokenizer.prepare_chunks(text)?;
        let sample_rate = model.config.sample_rate;
        let silence_samples =
            (SILENCE_BETWEEN_CHUNKS_SECONDS * sample_rate as f32).round() as usize;

        let mut pcm = Vec::new();
        for (index, tokens) in chunks.iter().enumerate() {
            let audio = model.infer_chunk(tokens, speaker_id, speed)?;
            if index != 0 {
                extend_checked(&mut pcm, std::iter::repeat_n(0.0, silence_samples))?;
            }
            extend_checked(&mut pcm, audio)?;
        }
        if pcm.is_empty() {
            return Err(TtsError::AudioDecode(
                "Silero produced an empty waveform".to_string(),
            ));
        }

        let end_ms = pcm.len() as f32 / sample_rate as f32 * 1_000.0;
        debug!(
            chunks = chunks.len(),
            samples = pcm.len(),
            sample_rate,
            speaker,
            speed,
            "Silero synthesis completed"
        );
        Ok(AudioChunk::new(pcm, sample_rate, 0.0, end_ms))
    }

    fn supported_languages(&self) -> Vec<Lang> {
        vec![Lang::Ru]
    }

    fn supported_speakers(&self) -> Vec<String> {
        self.speakers.clone()
    }

    fn is_loaded(&self) -> bool {
        self.model.is_some()
    }
}

impl Model {
    fn infer_chunk(&mut self, tokens: &[i64], speaker_id: i64, speed: f32) -> TtsResult<Vec<f32>> {
        if tokens.len() < 2 {
            return Err(TtsError::tokenization(
                "Silero token sequence must include BOS and EOS",
            ));
        }
        let text_length = tokens.len();
        let token_tensor = Tensor::from_array(([1, text_length], tokens.to_vec()))
            .map_err(|error| ort_inference_error("create tokens tensor", error))?;
        let speaker_tensor = Tensor::from_array(([1], vec![speaker_id]))
            .map_err(|error| ort_inference_error("create speaker tensor", error))?;

        let duration_outputs = self
            .duration_predictor
            .run(ort::inputs! {
                "tokens" => &token_tensor,
                "speaker_id" => &speaker_tensor,
            })
            .map_err(|error| ort_inference_error("duration predictor", error))?;
        let (duration_shape, log_durations) =
            extract_f32_output(&duration_outputs, "log_durations")?;
        expect_shape(&duration_shape, &[1, text_length], "log_durations")?;
        validate_finite(&log_durations, "log_durations")?;
        let repetitions = durations_to_repetitions(&log_durations, speed)?;
        let frame_count = repetitions.iter().try_fold(0_usize, |total, duration| {
            total.checked_add(*duration).ok_or_else(|| {
                TtsError::ResourceExhausted("Silero frame count overflows usize".to_string())
            })
        })?;
        if frame_count == 0 || frame_count > MAX_MODEL_FRAMES {
            return Err(TtsError::ResourceExhausted(format!(
                "Silero predicted {frame_count} acoustic frames; expected 1..={MAX_MODEL_FRAMES}"
            )));
        }

        let pitch_outputs = self
            .pitch_predictor
            .run(ort::inputs! {
                "tokens" => &token_tensor,
                "speaker_id" => &speaker_tensor,
            })
            .map_err(|error| ort_inference_error("pitch predictor", error))?;
        let (pitch_shape, pitch) = extract_f32_output(&pitch_outputs, "pitch")?;
        expect_shape(&pitch_shape, &[1, 1, text_length], "pitch")?;
        validate_finite(&pitch, "pitch")?;
        let pitch_tensor = Tensor::from_array(([1, 1, text_length], pitch))
            .map_err(|error| ort_inference_error("create pitch tensor", error))?;

        let encoder_outputs = self
            .mel_encoder
            .run(ort::inputs! {
                "tokens" => &token_tensor,
                "speaker_id" => &speaker_tensor,
                "pitch" => &pitch_tensor,
            })
            .map_err(|error| ort_inference_error("mel encoder", error))?;
        let (encoded_shape, encoded) = extract_f32_output(&encoder_outputs, "encoded")?;
        let (pitch_embedding_shape, pitch_embedding) =
            extract_f32_output(&encoder_outputs, "pitch_embedding")?;
        expect_shape(
            &encoded_shape,
            &[1, text_length, ENCODER_CHANNELS],
            "encoded",
        )?;
        expect_shape(
            &pitch_embedding_shape,
            &[1, text_length, ENCODER_CHANNELS],
            "pitch_embedding",
        )?;
        validate_finite(&encoded, "encoded")?;
        validate_finite(&pitch_embedding, "pitch_embedding")?;

        let expanded =
            expand_encoder_outputs(&encoded, &pitch_embedding, &repetitions, frame_count)?;
        let expanded_tensor = Tensor::from_array(([1, frame_count, ENCODER_CHANNELS], expanded))
            .map_err(|error| ort_inference_error("create expanded tensor", error))?;
        let decoder_outputs = self
            .mel_decoder
            .run(ort::inputs! { "expanded" => &expanded_tensor })
            .map_err(|error| ort_inference_error("mel decoder", error))?;
        let (mel_shape, mel) = extract_f32_output(&decoder_outputs, "mel")?;
        expect_shape(&mel_shape, &[1, MEL_CHANNELS, frame_count], "mel")?;
        validate_finite(&mel, "mel")?;
        let mel_tensor = Tensor::from_array(([1, MEL_CHANNELS, frame_count], mel))
            .map_err(|error| ort_inference_error("create mel tensor", error))?;

        let vocoder_outputs = self
            .vocoder
            .run(ort::inputs! { "mel" => &mel_tensor })
            .map_err(|error| ort_inference_error("vocoder", error))?;
        let (magnitude_shape, magnitude) = extract_f32_output(&vocoder_outputs, "magnitude")?;
        let (cosine_shape, cosine) = extract_f32_output(&vocoder_outputs, "cosine")?;
        let (sine_shape, sine) = extract_f32_output(&vocoder_outputs, "sine")?;
        let bins = self.config.n_fft / 2 + 1;
        let expected_spectrum_shape = [1, bins, frame_count];
        expect_shape(&magnitude_shape, &expected_spectrum_shape, "magnitude")?;
        expect_shape(&cosine_shape, &expected_spectrum_shape, "cosine")?;
        expect_shape(&sine_shape, &expected_spectrum_shape, "sine")?;
        validate_finite(&magnitude, "magnitude")?;
        validate_finite(&cosine, "cosine")?;
        validate_finite(&sine, "sine")?;

        let waveform = self
            .istft
            .synthesize(&magnitude, &cosine, &sine, bins, frame_count)?;
        let expected_samples =
            frame_count
                .checked_mul(self.config.hop_length)
                .ok_or_else(|| {
                    TtsError::ResourceExhausted("Silero sample count overflows usize".to_string())
                })?;
        if waveform.len() != expected_samples {
            return Err(TtsError::AudioDecode(format!(
                "Silero iSTFT returned {} samples; expected {expected_samples}",
                waveform.len()
            )));
        }
        Ok(waveform)
    }
}

fn durations_to_repetitions(log_durations: &[f32], speed: f32) -> TtsResult<Vec<usize>> {
    let mut result = Vec::with_capacity(log_durations.len());
    for (index, value) in log_durations.iter().copied().enumerate() {
        let predicted = ((value / speed).exp() - 1.0).round();
        if !predicted.is_finite() {
            return Err(TtsError::inference(format!(
                "Silero duration for token {index} is non-finite"
            )));
        }
        let predicted = predicted.max(0.0);
        let predicted = if index == 0 {
            predicted.min(5.0)
        } else {
            predicted
        };
        if predicted > MAX_MODEL_FRAMES as f32 {
            return Err(TtsError::ResourceExhausted(format!(
                "Silero duration for token {index} exceeds {MAX_MODEL_FRAMES} frames"
            )));
        }
        result.push(predicted as usize);
    }
    Ok(result)
}

fn expand_encoder_outputs(
    encoded: &[f32],
    pitch_embedding: &[f32],
    repetitions: &[usize],
    frame_count: usize,
) -> TtsResult<Vec<f32>> {
    let expected_input = repetitions
        .len()
        .checked_mul(ENCODER_CHANNELS)
        .ok_or_else(|| {
            TtsError::ResourceExhausted("Silero encoder size overflows usize".to_string())
        })?;
    if encoded.len() != expected_input || pitch_embedding.len() != expected_input {
        return Err(TtsError::inference(format!(
            "Silero encoder tensors must contain {expected_input} values, got {}/{}",
            encoded.len(),
            pitch_embedding.len()
        )));
    }
    let output_elements = frame_count.checked_mul(ENCODER_CHANNELS).ok_or_else(|| {
        TtsError::ResourceExhausted("Silero expanded tensor size overflows usize".to_string())
    })?;
    let mut expanded = Vec::new();
    expanded
        .try_reserve_exact(output_elements)
        .map_err(|error| {
            TtsError::ResourceExhausted(format!(
                "failed to reserve memory for Silero expanded tensor: {error}"
            ))
        })?;
    for (token, repetition) in repetitions.iter().copied().enumerate() {
        let start = token * ENCODER_CHANNELS;
        for _ in 0..repetition {
            expanded.extend(
                (0..ENCODER_CHANNELS)
                    .map(|channel| encoded[start + channel] + pitch_embedding[start + channel]),
            );
        }
    }
    if expanded.len() != output_elements {
        return Err(TtsError::internal(format!(
            "Silero length regulator produced {} values; expected {output_elements}",
            expanded.len()
        )));
    }
    Ok(expanded)
}

fn validate_speed(speed: f32) -> TtsResult<()> {
    if speed.is_finite() && (MIN_SPEED..=MAX_SPEED).contains(&speed) {
        Ok(())
    } else {
        Err(TtsError::invalid_input(format!(
            "Silero speed must be finite and in {MIN_SPEED}..={MAX_SPEED}, got {speed}"
        )))
    }
}

fn reject_unsupported_controls(options: &SynthesisOptions) -> TtsResult<()> {
    if options.temperature.is_some()
        || options.top_k.is_some()
        || options.top_p.is_some()
        || options.repetition_penalty.is_some()
        || options.max_tokens.is_some()
        || options.quality_steps.is_some()
        || options.seed.is_some()
    {
        return Err(TtsError::invalid_input(
            "Silero is deterministic and does not support sampling, token-limit, quality-step, or seed controls",
        ));
    }
    Ok(())
}

fn validate_cpu_device(device_hint: &str) -> TtsResult<()> {
    match device_hint.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "cpu" => Ok(()),
        unsupported => Err(TtsError::config(format!(
            "Silero ONNX currently supports CPU inference only; got device `{unsupported}`"
        ))),
    }
}

fn validate_model_dir(model_dir: &Path) -> TtsResult<()> {
    if !model_dir.is_dir() {
        return Err(TtsError::config(format!(
            "Silero model directory does not exist or is not a directory: {}",
            model_dir.display()
        )));
    }
    for file_name in MODEL_FILES.into_iter().chain([CONFIG_FILE, "LICENSE"]) {
        let path = model_dir.join(file_name);
        let metadata = fs::metadata(&path).map_err(|source| TtsError::ModelLoad {
            path: path.clone(),
            source,
        })?;
        if !metadata.is_file() || metadata.len() == 0 {
            return Err(TtsError::config(format!(
                "Silero model asset must be a non-empty regular file: {}",
                path.display()
            )));
        }
        if metadata.len() > MAX_MODEL_FILE_BYTES {
            return Err(TtsError::config(format!(
                "Silero model asset exceeds {MAX_MODEL_FILE_BYTES} bytes: {}",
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
            "Silero ONNX graph did not return required output `{name}`"
        ))
    })?;
    let (shape, values) = output.try_extract_tensor::<f32>().map_err(|error| {
        TtsError::inference(format!(
            "Silero output `{name}` is not an f32 tensor: {error}"
        ))
    })?;
    Ok((shape.to_vec(), values.to_vec()))
}

fn expect_shape(shape: &[i64], expected: &[usize], name: &str) -> TtsResult<()> {
    let converted: Vec<usize> = shape
        .iter()
        .map(|dimension| {
            usize::try_from(*dimension).map_err(|_| {
                TtsError::inference(format!(
                    "Silero output `{name}` has invalid shape {shape:?}"
                ))
            })
        })
        .collect::<TtsResult<_>>()?;
    if converted != expected {
        return Err(TtsError::inference(format!(
            "Silero output `{name}` shape mismatch: expected {expected:?}, got {converted:?}"
        )));
    }
    Ok(())
}

fn validate_finite(values: &[f32], name: &str) -> TtsResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(TtsError::inference(format!(
            "Silero output `{name}` contains a non-finite value"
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
            "Silero output would exceed {MAX_TOTAL_SAMPLES} samples"
        )));
    }
    target.try_reserve(additional).map_err(|error| {
        TtsError::ResourceExhausted(format!(
            "failed to reserve memory for Silero audio: {error}"
        ))
    })?;
    target.extend(values);
    Ok(())
}

fn ort_load_error(path: &Path, operation: &str, error: ort::Error) -> TtsError {
    TtsError::inference(format!(
        "failed to {operation} for Silero model {}: {error}",
        path.display()
    ))
}

fn ort_inference_error(operation: &str, error: ort::Error) -> TtsError {
    TtsError::inference(format!("Silero {operation} failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_log_durations_like_the_reference_model() {
        let repetitions =
            durations_to_repetitions(&[(6.0_f32).ln(), (3.0_f32).ln()], 1.0).expect("durations");
        assert_eq!(repetitions, vec![5, 2]);
    }

    #[test]
    fn length_regulator_combines_pitch_and_encoder_rows() {
        let encoded = vec![1.0; ENCODER_CHANNELS * 2];
        let pitch = vec![2.0; ENCODER_CHANNELS * 2];
        let expanded = expand_encoder_outputs(&encoded, &pitch, &[1, 2], 3).expect("expanded");
        assert_eq!(expanded.len(), ENCODER_CHANNELS * 3);
        assert!(expanded.iter().all(|value| *value == 3.0));
    }

    #[test]
    fn validates_speed_and_cpu_device() {
        assert!(validate_speed(1.0).is_ok());
        assert!(validate_speed(0.1).is_err());
        assert!(validate_cpu_device("AUTO").is_ok());
        assert!(validate_cpu_device("metal").is_err());
    }
}
