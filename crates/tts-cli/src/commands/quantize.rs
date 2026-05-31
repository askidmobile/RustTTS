//! Quantization command implementation.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::quantized::{QTensor, gguf_file};
use candle_core::{DType, Device};
use tracing::info;

/// Options for quantization command.
#[derive(clap::Args)]
pub struct QuantizeOptions {
    /// Input model text/dir (expects structure with model.safetensors or direct path).
    #[arg(long, short = 'i')]
    pub input: PathBuf,

    /// Output GGUF file path.
    #[arg(long, short = 'o')]
    pub output: PathBuf,

    /// Quantization type: q4_0, q5_0, q8_0, f16.
    /// For 1.7B models, use q8_0 or f16 for best quality.
    #[arg(long, default_value = "q8_0")]
    pub qtype: String,
}

pub fn run(options: QuantizeOptions) -> Result<()> {
    let start = Instant::now();
    info!("Starting quantization of {:?}", options.input);

    // Determine input path (directory or file)
    let input_path = if options.input.is_dir() {
        options.input.join("model.safetensors")
    } else {
        options.input.clone()
    };

    if !input_path.exists() {
        anyhow::bail!("Input file not found: {:?}", input_path);
    }

    // Load safetensors - map to CPU
    let device = Device::Cpu;
    let tensors = candle_core::safetensors::load(&input_path, &device)
        .context("Failed to load safetensors")?;

    info!("Loaded {} tensors", tensors.len());

    let mut out_tensors: Vec<(String, QTensor)> = Vec::with_capacity(tensors.len());

    // Statistics
    let mut num_quantized = 0;
    let mut num_skipped = 0;

    for (name, tensor) in tensors {
        let shape = tensor.dims();
        let _numel = tensor.elem_count();

        // Improved quantization heuristic for Qwen3-TTS
        // Critical layers that affect audio quality should use higher precision

        let should_quantize = match options.qtype.as_str() {
            "q4_0" | "q5_0" | "q8_0" => {
                // Must be at least 2D
                if shape.len() >= 2 {
                    // Skip Norms (usually 1D but just in case, check name)
                    if name.contains("norm") {
                        false
                    } else if name.contains("small_to_mtp_projection") {
                        // Critical projection layer for CodePredictor - keep high precision
                        false
                    } else if name.contains("codec_embedding") {
                        // Codec embeddings are sensitive - keep high precision
                        false
                    } else if name.contains("text_embedding") || name.contains("embed_tokens") {
                        // Text embeddings - quantize for space savings
                        true
                    } else if name.ends_with(".weight") {
                        // Linear layers - quantize
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            "f16" => {
                // F16: convert all F32 tensors to F16 for 2x compression
                tensor.dtype() == DType::F32
            }
            _ => false,
        };

        if should_quantize {
            // Convert to target quantization type
            let ggml_dtype = match options.qtype.as_str() {
                "q4_0" => candle_core::quantized::GgmlDType::Q4_0,
                "q5_0" => candle_core::quantized::GgmlDType::Q5_0,
                "q8_0" => candle_core::quantized::GgmlDType::Q8_0,
                "f16" => candle_core::quantized::GgmlDType::F16,
                _ => candle_core::quantized::GgmlDType::Q8_0,
            };

            let q_tensor = QTensor::quantize(&tensor, ggml_dtype)?;
            out_tensors.push((name.clone(), q_tensor));
            num_quantized += 1;
        } else {
            // Keep as F32 (GGUF supports F32)
            // Or F16? `candle` QTensor supports F32/F16 variants.
            // But we need to wrap it into QTensor.
            // QTensor has a variant usually for F32?
            // Wait, QTensor::quantize with F32 type?

            // Actually, `gguf_file` expects `QTensor`.
            // QTensor::quantize with F32 will just store it as F32/F16?
            // Let's check GgmlDType.

            let target_type = if tensor.dtype() == DType::F16 {
                candle_core::quantized::GgmlDType::F16
            } else {
                candle_core::quantized::GgmlDType::F32
            };

            let q_tensor = QTensor::quantize(&tensor, target_type)?;
            out_tensors.push((name, q_tensor));
            num_skipped += 1;
        }
    }

    info!(
        "Quantized {} tensors, kept {} tensors",
        num_quantized, num_skipped
    );

    // Save GGUF
    let mut output_file = std::fs::File::create(&options.output)?;

    // Prepare for GGUF write: need (&str, &QTensor)
    let out_tensors_refs: Vec<(&str, &QTensor)> =
        out_tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();

    // ugg file writer
    gguf_file::write(&mut output_file, &[], &out_tensors_refs)?;

    info!(
        "Quantization complete. Saved to {:?} in {:.2?}",
        options.output,
        start.elapsed()
    );

    Ok(())
}
