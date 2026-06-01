//! Конвертация модели в F16 для Metal GPU.

use std::path::PathBuf;
use candle_core::{DType, Device, Tensor};

fn main() -> anyhow::Result<()> {
    let input = std::env::args().nth(1).unwrap_or_else(|| {
        "models/qwen3-tts-1.7b-customvoice".to_string()
    });
    let output = std::env::args().nth(2).unwrap_or_else(|| {
        format!("{input}-f16")
    });

    let input_path = PathBuf::from(&input).join("model.safetensors");
    let output_path = PathBuf::from(&output);
    std::fs::create_dir_all(&output_path)?;

    println!("Loading from: {}", input_path.display());
    println!("Output to: {}", output_path.display());

    // Load all tensors on CPU
    let device = Device::Cpu;
    let tensors = candle_core::safetensors::load(&input_path, &device)?;
    println!("Loaded {} tensors", tensors.len());

    // Convert to F16 and collect
    let mut out_tensors: Vec<(String, Tensor)> = Vec::with_capacity(tensors.len());
    let mut skipped = 0;
    for (name, tensor) in tensors {
        let dtype = tensor.dtype();
        if dtype == DType::F16 || dtype == DType::BF16 {
            // Convert BF16 or keep F16
            let converted = tensor.to_dtype(DType::F16)?;
            out_tensors.push((name, converted));
        } else {
            // Keep as-is (shouldn't happen for this model)
            out_tensors.push((name, tensor));
            skipped += 1;
        }
    }

    // Copy config files
    for entry in std::fs::read_dir(&input)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && path.extension().map_or(false, |e| e == "json") {
            let dest = output_path.join(path.file_name().unwrap());
            std::fs::copy(&path, &dest)?;
            println!("Copied: {}", path.file_name().unwrap().to_string_lossy());
        }
    }

    // Save as safetensors
    let output_file = output_path.join("model.safetensors");
    candle_core::safetensors::save(&out_tensors, &output_file)?;

    println!("Done! Converted {} tensors to F16 ({} skipped)", 
             out_tensors.len() - skipped, skipped);
    println!("Saved to: {}", output_file.display());
    Ok(())
}
