//! Synthesis command implementation.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use tracing::{debug, info};

use audio_codec_12hz::wav::{DEFAULT_FADE_IN_MS, apply_fade_in, write_wav};
use runtime::{
    TtsPipeline,
    device::{DevicePreference, select_device},
};
use tts_core::{EngineKind, Lang, SynthesisOptions, TtsEngine};

use crate::EngineArg;

/// Options for synthesis command.
pub struct SynthOptions {
    pub engine: EngineArg,
    pub input: String,
    pub output: PathBuf,
    pub lang: String,
    /// Speaker name for CustomVoice models (e.g., "vivian", "ryan").
    pub speaker: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub codec_dir: Option<PathBuf>,
    /// Legacy model config path (reserved for future use).
    #[allow(dead_code)]
    pub model_config: Option<PathBuf>,
    /// Random seed for engines that support stochastic generation.
    pub seed: Option<u64>,
    /// Use multi-codebook decoding (all 16 codebooks via CodePredictor).
    pub multi_codebook: bool,
    /// Device preference (Auto, Cpu, Metal, Cuda).
    pub device_preference: DevicePreference,
    /// Sampling temperature (0.0-2.0, default 0.9). Lower = more deterministic.
    pub temperature: Option<f32>,
    /// Top-k sampling (0 = disabled, default 50). Limits vocabulary choices.
    pub top_k: Option<usize>,
    /// Top-p nucleus sampling (0.0-1.0, default 1.0). Probability threshold.
    pub top_p: Option<f32>,
    /// Repetition penalty (1.0-2.0, default 1.05). Discourages repetition.
    pub repetition_penalty: Option<f32>,
    /// Data type for model (auto, f32, f16). f16 recommended for Metal GPU.
    pub dtype: Option<String>,
    /// Quality or denoising steps for engines that support it.
    pub steps: Option<usize>,
    /// Speech speed multiplier for engines that support it.
    pub speed: Option<f32>,
}

/// Create the Qwen3 pipeline based on options.
fn create_qwen_pipeline(options: &SynthOptions) -> Result<TtsPipeline> {
    if let Some(ref model_dir) = options.model_dir {
        info!(model_dir = %model_dir.display(), "Loading pretrained model");

        // Use model_dir for both talker and tokenizer
        let tokenizer_dir = model_dir;

        // Codec dir - use provided or default
        let codec_dir = options.codec_dir.clone().unwrap_or_else(|| {
            // 1. Try finding speech_tokenizer inside model_dir (bundled codec)
            let bundled = model_dir.join("speech_tokenizer");
            if bundled.exists() {
                debug!(path = %bundled.display(), "Found bundled speech_tokenizer");
                return bundled;
            }

            // 2. Try to find codec in parent directory
            model_dir
                .parent()
                .map(|p| p.join("qwen3-tts-tokenizer"))
                .unwrap_or_else(|| PathBuf::from("models/qwen3-tts-tokenizer"))
        });

        // Ensure model weights exist (safetensors or GGUF)
        let has_safetensors = model_dir.join("model.safetensors").exists();
        let has_gguf = std::fs::read_dir(model_dir)
            .map(|mut entries| {
                entries.any(|e| {
                    e.map(|e| {
                        let path = e.path();
                        path.extension().is_some_and(|ext| ext == "gguf")
                            && path
                                .file_name()
                                .is_some_and(|n| n.to_string_lossy().starts_with("model"))
                    })
                    .unwrap_or(false)
                })
            })
            .unwrap_or(false);

        if !has_safetensors && !has_gguf {
            bail!(
                "Acoustic model weights (model.safetensors or model*.gguf) not found in directory: {}",
                model_dir.display()
            );
        }

        let device = select_device(options.device_preference)?;

        // Determine dtype: auto = f16 on Metal, f32 otherwise
        let dtype = match options.dtype.as_deref() {
            Some("f16") => Some(candle_core::DType::F16),
            Some("f32") => Some(candle_core::DType::F32),
            _ => None, // auto
        };
        // Auto-select: use F16 on Metal
        let dtype = dtype.or_else(|| device.is_metal().then_some(candle_core::DType::F16));

        let pipeline = TtsPipeline::from_pretrained_with_dtype(
            model_dir,
            tokenizer_dir,
            &codec_dir,
            &device,
            dtype,
        )?;

        // Apply sampling parameters if provided
        let temp = options.temperature.unwrap_or(0.9).clamp(0.0, 2.0);
        let top_k = options.top_k.unwrap_or(50).clamp(0, 1000);
        let top_p = options.top_p.unwrap_or(1.0).clamp(0.0, 1.0);
        let rep_pen = options.repetition_penalty.unwrap_or(1.05).clamp(1.0, 2.0);
        pipeline.set_sampling(temp, top_k, top_p, rep_pen);

        Ok(pipeline)
    } else {
        info!("Using mock pipeline (no --model-dir specified)");
        Ok(TtsPipeline::new_mock()?)
    }
}

fn validate_qwen_options(options: &SynthOptions) -> Result<()> {
    if options.steps.is_some() {
        bail!("--steps is only supported by the Supertonic 3 engine");
    }
    if options.speed.is_some() {
        bail!("--speed is only supported by the Supertonic 3, Kokoro, and Silero engines");
    }
    Ok(())
}

fn load_supertonic(options: &SynthOptions) -> Result<Box<dyn TtsEngine>> {
    let model_dir = options
        .model_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("Supertonic 3 requires --model-dir"))?;

    if options.codec_dir.is_some() {
        bail!("--codec-dir is only supported by the Qwen3 engine");
    }
    if options.multi_codebook {
        bail!("--multi-codebook is only supported by the Qwen3 engine");
    }
    if options.temperature.is_some()
        || options.top_k.is_some()
        || options.top_p.is_some()
        || options.repetition_penalty.is_some()
    {
        bail!(
            "sampling flags --temperature, --top-k, --top-p, and --repetition-penalty are only supported by the Qwen3 engine"
        );
    }
    if options.dtype.is_some() {
        bail!("--dtype is only supported by the Qwen3 engine");
    }
    if !matches!(
        options.device_preference,
        DevicePreference::Auto | DevicePreference::Cpu
    ) {
        bail!("the official Supertonic 3 Rust path currently supports CPU only");
    }

    let mut engine = runtime::engines::create_engine(EngineKind::Supertonic3);
    engine.load(model_dir, model_dir, None, "cpu")?;

    Ok(engine)
}

fn supertonic_synthesis_options(
    options: &SynthOptions,
    text: &str,
    lang: Lang,
) -> SynthesisOptions {
    let mut synthesis = SynthesisOptions::new(text).with_language(lang);
    if let Some(speaker) = options.speaker.as_deref() {
        synthesis = synthesis.with_speaker(speaker);
    }
    if let Some(steps) = options.steps {
        synthesis = synthesis.with_quality_steps(steps);
    }
    if let Some(speed) = options.speed {
        synthesis = synthesis.with_speed(speed);
    }
    if let Some(seed) = options.seed {
        synthesis = synthesis.with_seed(seed);
    }

    synthesis
}

fn load_kokoro(options: &SynthOptions) -> Result<Box<dyn TtsEngine>> {
    let model_dir = options
        .model_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("Kokoro requires --model-dir"))?;

    if options.codec_dir.is_some() {
        bail!("--codec-dir is only supported by the Qwen3 engine");
    }
    if options.multi_codebook {
        bail!("--multi-codebook is only supported by the Qwen3 engine");
    }
    if options.temperature.is_some()
        || options.top_k.is_some()
        || options.top_p.is_some()
        || options.repetition_penalty.is_some()
    {
        bail!(
            "sampling flags --temperature, --top-k, --top-p, and --repetition-penalty are only supported by the Qwen3 engine"
        );
    }
    if options.dtype.is_some() {
        bail!("--dtype is only supported by the Qwen3 engine");
    }
    if options.steps.is_some() {
        bail!("--steps is only supported by the Supertonic 3 engine");
    }
    if options.seed.is_some() {
        bail!("--seed is not supported by the deterministic Kokoro engine");
    }
    if !matches!(
        options.device_preference,
        DevicePreference::Auto | DevicePreference::Cpu
    ) {
        bail!("the Kokoro ONNX path currently supports CPU only");
    }

    let mut engine = runtime::engines::create_engine(EngineKind::Kokoro);
    engine.load(model_dir, model_dir, None, "cpu")?;
    Ok(engine)
}

fn kokoro_synthesis_options(options: &SynthOptions, text: &str, lang: Lang) -> SynthesisOptions {
    let mut synthesis = SynthesisOptions::new(text).with_language(lang);
    if let Some(speaker) = options.speaker.as_deref() {
        synthesis = synthesis.with_speaker(speaker);
    }
    if let Some(speed) = options.speed {
        synthesis = synthesis.with_speed(speed);
    }
    synthesis
}

fn load_silero(options: &SynthOptions) -> Result<Box<dyn TtsEngine>> {
    let model_dir = options
        .model_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("Silero V5 CIS Base requires --model-dir"))?;

    if options.codec_dir.is_some() {
        bail!("--codec-dir is only supported by the Qwen3 engine");
    }
    if options.multi_codebook {
        bail!("--multi-codebook is only supported by the Qwen3 engine");
    }
    if options.temperature.is_some()
        || options.top_k.is_some()
        || options.top_p.is_some()
        || options.repetition_penalty.is_some()
    {
        bail!(
            "sampling flags --temperature, --top-k, --top-p, and --repetition-penalty are only supported by the Qwen3 engine"
        );
    }
    if options.dtype.is_some() {
        bail!("--dtype is only supported by the Qwen3 engine");
    }
    if options.steps.is_some() {
        bail!("--steps is only supported by the Supertonic 3 engine");
    }
    if options.seed.is_some() {
        bail!("--seed is not supported by the deterministic Silero engine");
    }
    if !matches!(
        options.device_preference,
        DevicePreference::Auto | DevicePreference::Cpu
    ) {
        bail!("the Silero ONNX path currently supports CPU only");
    }

    let mut engine = runtime::engines::create_engine(EngineKind::Silero);
    engine.load(model_dir, model_dir, None, "cpu")?;
    Ok(engine)
}

fn silero_synthesis_options(options: &SynthOptions, text: &str, lang: Lang) -> SynthesisOptions {
    let mut synthesis = SynthesisOptions::new(text).with_language(lang);
    if let Some(speaker) = options.speaker.as_deref() {
        synthesis = synthesis.with_speaker(speaker);
    }
    if let Some(speed) = options.speed {
        synthesis = synthesis.with_speed(speed);
    }
    synthesis
}

/// Run the synthesis command.
pub async fn run(options: SynthOptions) -> Result<()> {
    let start = Instant::now();

    // Parse language
    let lang = match options.lang.to_lowercase().as_str() {
        "ru" => Lang::Ru,
        "en" => Lang::En,
        "mixed" => Lang::Mixed,
        _ => bail!(
            "unknown language: {}, expected: ru, en, or mixed",
            options.lang
        ),
    };

    // Get input text
    let text = if let Some(path) = options.input.strip_prefix('@') {
        info!(path = path, "Reading text from file");
        std::fs::read_to_string(path)?
    } else {
        options.input.clone()
    };

    if text.trim().is_empty() {
        bail!("input text is empty");
    }

    info!(
        engine = ?options.engine,
        text_len = text.len(),
        lang = %lang,
        output = %options.output.display(),
        speaker = ?options.speaker,
        multi_codebook = options.multi_codebook,
        "Starting synthesis"
    );

    let load_start = Instant::now();
    let (mut audio, synth_duration) = match options.engine {
        EngineArg::Qwen3 => {
            validate_qwen_options(&options)?;
            let pipeline = create_qwen_pipeline(&options)?;
            let synth_start = Instant::now();
            let audio = if options.multi_codebook {
                info!("Using multi-codebook decoding (all 16 codebooks)");
                pipeline.synthesize_with_multi_codebook(
                    &text,
                    Some(lang),
                    options.speaker.as_deref(),
                )?
            } else {
                pipeline.synthesize_with_speaker(&text, Some(lang), options.speaker.as_deref())?
            };
            (audio, synth_start.elapsed())
        }
        EngineArg::Supertonic3 => {
            let engine = load_supertonic(&options)?;
            let synthesis = supertonic_synthesis_options(&options, &text, lang);
            let synth_start = Instant::now();
            let audio = engine.synthesize(synthesis)?;
            (audio, synth_start.elapsed())
        }
        EngineArg::Kokoro => {
            let engine = load_kokoro(&options)?;
            let synthesis = kokoro_synthesis_options(&options, &text, lang);
            let synth_start = Instant::now();
            let audio = engine.synthesize(synthesis)?;
            (audio, synth_start.elapsed())
        }
        EngineArg::Silero => {
            let engine = load_silero(&options)?;
            let synthesis = silero_synthesis_options(&options, &text, lang);
            let synth_start = Instant::now();
            let audio = engine.synthesize(synthesis)?;
            (audio, synth_start.elapsed())
        }
    };
    let load_and_synth_duration = load_start.elapsed();
    let load_duration = load_and_synth_duration.saturating_sub(synth_duration);

    debug!(
        samples = audio.num_samples(),
        sample_rate = audio.sample_rate,
        duration_ms = audio.duration_ms(),
        synth_ms = synth_duration.as_millis(),
        "Synthesis completed"
    );

    // Apply fade-in to remove initial artifacts
    apply_fade_in(
        Arc::make_mut(&mut audio.pcm),
        DEFAULT_FADE_IN_MS,
        audio.sample_rate,
    );

    // Calculate real-time factor
    let audio_duration_sec = audio.duration_ms() / 1000.0;
    let process_sec = synth_duration.as_secs_f32();
    let rtf = if audio_duration_sec > 0.0 {
        process_sec / audio_duration_sec
    } else {
        0.0
    };

    // Write to WAV file
    write_wav(&options.output, &audio)?;

    let total_duration = start.elapsed();

    // Print summary
    println!("Synthesis complete!");
    println!();
    println!("Input:     {} chars", text.len());
    println!("Engine:    {:?}", options.engine);
    println!("Language:  {}", lang);
    println!("Output:    {}", options.output.display());
    println!();
    println!("Audio:");
    println!("  Duration:    {:.2} sec", audio_duration_sec);
    println!("  Samples:     {}", audio.num_samples());
    println!("  Sample rate: {} Hz", audio.sample_rate);
    println!();
    println!("Performance:");
    println!("  Model load:  {:.1} ms", load_duration.as_millis());
    println!("  Synthesis:   {:.1} ms", synth_duration.as_millis());
    println!("  Total:       {:.1} ms", total_duration.as_millis());
    println!("  RTF:         {:.3}x", rtf);

    if rtf < 1.0 {
        println!("  Status:      Faster than real-time!");
    } else {
        println!("  Status:      Slower than real-time");
    }

    info!(
        output = %options.output.display(),
        duration_ms = audio.duration_ms(),
        rtf = rtf,
        "Synthesis saved to file"
    );

    Ok(())
}

/// Run streaming synthesis command.
pub async fn run_streaming(options: SynthOptions) -> Result<()> {
    let start = Instant::now();

    if matches!(
        options.engine,
        EngineArg::Supertonic3 | EngineArg::Kokoro | EngineArg::Silero
    ) {
        bail!(
            "{:?} currently supports long-form chunking, not true streaming; remove --streaming",
            options.engine
        );
    }
    validate_qwen_options(&options)?;

    // Parse language
    let lang = match options.lang.to_lowercase().as_str() {
        "ru" => Lang::Ru,
        "en" => Lang::En,
        "mixed" => Lang::Mixed,
        _ => bail!("unknown language: {}", options.lang),
    };

    // Get input text
    let text = if let Some(path) = options.input.strip_prefix('@') {
        std::fs::read_to_string(path)?
    } else {
        options.input.clone()
    };

    if text.trim().is_empty() {
        bail!("input text is empty");
    }

    info!(
        text_len = text.len(),
        output = %options.output.display(),
        "Starting streaming synthesis"
    );

    // Create pipeline and streaming session
    let pipeline = create_qwen_pipeline(&options)?;
    let mut session = pipeline.streaming_session()?;

    session.set_text(&text, Some(lang))?;

    // Collect all audio chunks
    let mut all_samples: Vec<f32> = Vec::new();
    let mut chunk_count = 0;

    while let Some(chunk) = session.next_chunk()? {
        chunk_count += 1;
        all_samples.extend_from_slice(&chunk.pcm);

        debug!(
            chunk = chunk_count,
            samples = chunk.num_samples(),
            total_samples = all_samples.len(),
            "Received chunk"
        );

        if session.is_finished() {
            break;
        }
    }

    // Apply fade-in to remove initial artifacts
    apply_fade_in(&mut all_samples, DEFAULT_FADE_IN_MS, 24000);

    // Write combined audio to WAV
    let audio = tts_core::AudioChunk::new(all_samples, 24000, 0.0, 0.0);
    write_wav(&options.output, &audio)?;

    let total_duration = start.elapsed();

    println!("Streaming synthesis complete!");
    println!("  Chunks:      {}", chunk_count);
    println!("  Samples:     {}", audio.num_samples());
    println!("  Total time:  {:.1} ms", total_duration.as_millis());
    println!("  Output:      {}", options.output.display());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn make_options(input: &str, output: PathBuf, lang: &str) -> SynthOptions {
        SynthOptions {
            engine: EngineArg::Qwen3,
            input: input.to_string(),
            output,
            lang: lang.to_string(),
            speaker: None,
            model_dir: None,
            codec_dir: None,
            model_config: None,
            seed: None,
            multi_codebook: false,
            device_preference: DevicePreference::Auto,
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            dtype: None,
            steps: None,
            speed: None,
        }
    }

    #[tokio::test]
    async fn test_synth_basic() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("test.wav");

        let options = make_options("Hello world", output.clone(), "en");
        let result = run(options).await;

        assert!(result.is_ok());
        assert!(output.exists());
    }

    #[tokio::test]
    async fn test_synth_russian() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("test_ru.wav");

        let options = make_options("Привет мир", output.clone(), "ru");
        let result = run(options).await;

        assert!(result.is_ok());
        assert!(output.exists());
    }

    #[tokio::test]
    async fn test_synth_empty_error() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("test.wav");

        let options = make_options("", output, "en");
        let result = run(options).await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_synth_invalid_lang() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("test.wav");

        let options = make_options("Test", output, "invalid");
        let result = run(options).await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_streaming_synth() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("stream.wav");

        let options = make_options("Test streaming", output.clone(), "en");
        let result = run_streaming(options).await;

        assert!(result.is_ok());
        assert!(output.exists());
    }

    #[tokio::test]
    async fn test_supertonic_streaming_is_rejected() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("stream.wav");
        let mut options = make_options("Test streaming", output, "en");
        options.engine = EngineArg::Supertonic3;

        let error = run_streaming(options).await.unwrap_err();

        assert!(error.to_string().contains("not true streaming"));
    }

    #[tokio::test]
    async fn test_kokoro_streaming_is_rejected() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("stream.wav");
        let mut options = make_options("Test streaming", output, "en");
        options.engine = EngineArg::Kokoro;

        let error = run_streaming(options).await.unwrap_err();

        assert!(error.to_string().contains("not true streaming"));
        assert!(error.to_string().contains("Kokoro"));
    }

    #[tokio::test]
    async fn test_silero_streaming_is_rejected() {
        let dir = tempdir().unwrap();
        let output = dir.path().join("stream.wav");
        let mut options = make_options("Тест", output, "ru");
        options.engine = EngineArg::Silero;

        let error = run_streaming(options).await.unwrap_err();

        assert!(error.to_string().contains("not true streaming"));
        assert!(error.to_string().contains("Silero"));
    }
}
