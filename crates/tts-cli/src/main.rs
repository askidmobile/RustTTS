//! Qwen3-TTS command-line interface.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use tracing::info;

mod commands;

/// Qwen3-TTS Rust Engine CLI
#[derive(Debug, Parser)]
#[command(name = "tts")]
#[command(author, version, about, long_about = None)]
struct Cli {
    /// Log level
    #[arg(short, long, default_value = "info", global = true)]
    log_level: String,

    /// Log format (json or text)
    #[arg(long, default_value = "text", global = true)]
    log_format: LogFormatArg,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum LogFormatArg {
    Json,
    Text,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum EngineArg {
    /// Qwen3-TTS autoregressive engine.
    Qwen3,
    /// Supertonic 3 ONNX engine.
    #[value(name = "supertonic3", alias = "supertonic-3")]
    Supertonic3,
    /// Kokoro-82M ONNX engine.
    #[value(name = "kokoro", alias = "kokoro-82m")]
    Kokoro,
    /// Silero V5 CIS Base ONNX engine.
    #[value(name = "silero", alias = "silero-v5")]
    Silero,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Synthesize text to audio
    Synth {
        /// TTS engine to use
        #[arg(long, value_enum, default_value = "qwen3")]
        engine: EngineArg,

        /// Input text or file path (use @file.txt for file input)
        #[arg(short, long)]
        input: String,

        /// Output file path (WAV format)
        #[arg(short, long)]
        output: PathBuf,

        /// Language hint (ru, en, or mixed)
        #[arg(long, default_value = "ru")]
        lang: String,

        /// Speaker or voice name (Qwen: vivian; Supertonic: F1; Kokoro: af_heart; Silero: ru_alexandr)
        #[arg(short, long)]
        speaker: Option<String>,

        /// Path to pretrained model directory (e.g., models/qwen3-tts-0.6b)
        #[arg(long)]
        model_dir: Option<PathBuf>,

        /// Path to audio codec directory (defaults to models/qwen3-tts-tokenizer)
        #[arg(long)]
        codec_dir: Option<PathBuf>,

        /// Model configuration file (legacy)
        #[arg(short, long)]
        model_config: Option<PathBuf>,

        /// Random seed for engines that support stochastic generation
        #[arg(long)]
        seed: Option<u64>,

        /// Use streaming mode
        #[arg(long)]
        streaming: bool,

        /// Use multi-codebook decoding (all 16 codebooks via CodePredictor)
        /// May improve audio quality compared to single-codebook (zeroth) decoding
        #[arg(long)]
        multi_codebook: bool,

        /// Device to use (auto, cpu, cuda, metal)
        #[arg(long, default_value = "auto")]
        device: String,

        /// Sampling temperature (0.0-2.0, default 0.9). Lower = more deterministic, flatter intonation.
        #[arg(long)]
        temperature: Option<f32>,

        /// Top-k sampling (0 = disabled, default 50). Limits vocabulary choices.
        #[arg(long)]
        top_k: Option<usize>,

        /// Top-p nucleus sampling (0.0-1.0, default 1.0). Probability threshold.
        #[arg(long)]
        top_p: Option<f32>,

        /// Repetition penalty (1.0-2.0, default 1.05). Discourages repetition.
        #[arg(long)]
        repetition_penalty: Option<f32>,

        /// Model data type (auto, f32, f16). f16 recommended for Metal GPU.
        #[arg(long)]
        dtype: Option<String>,

        /// Quality or denoising steps (Supertonic 3 only: 8 by default)
        #[arg(long)]
        steps: Option<usize>,

        /// Speech speed multiplier (Supertonic: 0.7-2.0; Kokoro/Silero: 0.5-2.0)
        #[arg(long)]
        speed: Option<f32>,
    },

    /// Normalize text without synthesis (dry run)
    Normalize {
        /// Input text
        #[arg(short, long)]
        input: String,

        /// Language hint (ru, en, or mixed)
        #[arg(long, default_value = "ru")]
        lang: String,
    },

    /// Tokenize text (dry run)
    Tokenize {
        /// Input text
        #[arg(short, long)]
        input: String,

        /// Tokenizer model path
        #[arg(short, long)]
        tokenizer: PathBuf,
    },

    /// Run local benchmark
    Bench {
        /// Model configuration file
        #[arg(short, long)]
        model_config: PathBuf,

        /// Number of iterations
        #[arg(short, long, default_value = "10")]
        iterations: usize,

        /// Test text
        #[arg(short, long, default_value = "Привет, мир!")]
        text: String,
    },

    /// Show version and configuration info
    Info,

    /// Quantize a model to GGUF
    Quantize {
        /// Input model file or directory
        #[arg(short, long)]
        input: PathBuf,

        /// Output GGUF file path
        #[arg(short, long)]
        output: PathBuf,

        /// Quantization type (q4_0)
        #[arg(long, default_value = "q4_0")]
        qtype: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Initialize logging
    let format = match cli.log_format {
        LogFormatArg::Json => runtime::logging::LogFormat::Json,
        LogFormatArg::Text => runtime::logging::LogFormat::Text,
    };
    runtime::logging::init_logging(&cli.log_level, format);

    info!(version = env!("CARGO_PKG_VERSION"), "Starting TTS CLI");

    match cli.command {
        Commands::Synth {
            engine,
            input,
            output,
            lang,
            speaker,
            model_dir,
            codec_dir,
            model_config,
            seed,
            streaming,
            multi_codebook,
            device,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            dtype,
            steps,
            speed,
        } => {
            let synth_options = commands::synth::SynthOptions {
                engine,
                input,
                output,
                lang,
                speaker,
                model_dir,
                codec_dir,
                model_config,
                seed,
                multi_codebook,
                device_preference: runtime::device::DevicePreference::from_str(&device),
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                dtype,
                steps,
                speed,
            };

            if streaming {
                commands::synth::run_streaming(synth_options)
                    .await
                    .context("streaming synthesis failed")?;
            } else {
                commands::synth::run(synth_options)
                    .await
                    .context("synthesis failed")?;
            }
        }
        Commands::Normalize { input, lang } => {
            commands::normalize::run(&input, &lang).context("normalization failed")?;
        }
        Commands::Tokenize { input, tokenizer } => {
            commands::tokenize::run(&input, &tokenizer).context("tokenization failed")?;
        }
        Commands::Bench {
            model_config,
            iterations,
            text,
        } => {
            commands::bench::run(&model_config, iterations, &text)
                .await
                .context("benchmark failed")?;
        }
        Commands::Info => {
            commands::info::run();
        }
        Commands::Quantize {
            input,
            output,
            qtype,
        } => {
            let options = commands::quantize::QuantizeOptions {
                input,
                output,
                qtype,
            };
            commands::quantize::run(options).context("quantization failed")?;
        }
    }

    Ok(())
}
