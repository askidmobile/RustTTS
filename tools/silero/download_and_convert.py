#!/usr/bin/env python3
"""Download and convert Silero TTS model to ONNX."""

import os
import sys
import urllib.request
import zipfile
import shutil

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "silero")
MODEL_URL = "https://models.silero.ai/models/tts/ru/v4_ru.pt"
ONNX_FILE = os.path.join(MODELS_DIR, "silero-tts-ru.onnx")

def download_model():
    os.makedirs(MODELS_DIR, exist_ok=True)
    pt_path = os.path.join(MODELS_DIR, "v4_ru.pt")

    if not os.path.exists(pt_path):
        print(f"Downloading Silero model from {MODEL_URL}...")
        urllib.request.urlretrieve(MODEL_URL, pt_path)
        print(f"Downloaded to {pt_path}")
    else:
        print(f"Model already exists: {pt_path}")

    # Convert to ONNX
    if not os.path.exists(ONNX_FILE):
        print("Converting to ONNX...")
        try:
            import torch
            device = torch.device('cpu')

            # Load Silero model
            model, example_text, _, _, _, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-models',
                model='silero_tts',
                language='ru',
                speaker='v4',
                force_reload=False
            )
            model.to(device)
            model.eval()

            # Export to ONNX
            example_input = torch.LongTensor([example_text])
            torch.onnx.export(
                model,
                (example_input, torch.LongTensor([len(example_text)]), torch.LongTensor([0])),
                ONNX_FILE,
                input_names=['input', 'input_lengths', 'speaker_id'],
                output_names=['audio'],
                dynamic_axes={
                    'input': {0: 'batch', 1: 'text_len'},
                    'audio': {0: 'batch', 2: 'audio_len'},
                },
                opset_version=15,
            )
            print(f"ONNX model saved to {ONNX_FILE}")
        except ImportError:
            print("PyTorch not installed. Install it:")
            print("  pip install torch")
            print(f"\nThen run: python3 {__file__}")
            sys.exit(1)
    else:
        print(f"ONNX model already exists: {ONNX_FILE}")

    print("\nDone! Run with:")
    print(f"  tts synth --engine Silero --model-dir models/silero")
    print(f"  tts synth --engine Silero --model-dir models/silero --speaker default")
    print(f"  tts synth --engine Silero --model-dir models/silero (ru)")

if __name__ == "__main__":
    download_model()
