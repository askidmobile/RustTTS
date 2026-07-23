#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "onnx==1.17.0",
#   "onnxruntime>=1.20,<2",
#   "torch==2.5.1",
# ]
# ///
"""Download Silero V5 CIS Base and export the inference stages to ONNX.

The resulting bundle is consumed by the pure Rust/ONNX Runtime backend. PyTorch
is only an offline conversion dependency and is not required by RustTTS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Final

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_URL: Final = (
    "https://models.silero.ai/models/tts/ru/v5_cis_base_nostress.jit"
)
MODEL_SHA256: Final = "d7d361caf78b8480bcd65a0c367af665a2bf6f06c8507306e3781dc7c6ce781b"
LICENSE_URL: Final = (
    "https://raw.githubusercontent.com/snakers4/silero-models/"
    "9190f499588c31c24bcc1d957d40704dfd1cdf6f/LICENSE_CIS"
)
LICENSE_SHA256: Final = "a27fc071e03323fecda8a6ba416109bf36811801fa0c95e4371cf9105848718d"
OPSET_VERSION: Final = 17
SAMPLE_RATE: Final = 48_000
N_FFT: Final = 2_400
HOP_LENGTH: Final = 600
WIN_LENGTH: Final = 2_400
SYMBOLS: Final = "|||!'+,-.:;?hабвгдежзийклмнопрстуфхцчшщъыьэюяёєіїјўґғҕҗҙқҝҡңҥҫүұҳҷҹһӑӗәӝӟӣӥӧөӯӱӳӵӏ—… "
SPEAKERS: Final = {
    "aze_gamat": 0,
    "bak_aigul": 1,
    "bak_alfia": 2,
    "bak_alfia2": 3,
    "bak_miyau": 4,
    "bak_ramilia": 5,
    "bel_anatoliy": 6,
    "bel_dmitriy": 7,
    "bel_larisa": 8,
    "chv_ekaterina": 9,
    "erz_alexandr": 10,
    "hye_zara": 11,
    "kat_vika": 12,
    "kaz_zhadyra": 13,
    "kaz_zhazira": 14,
    "kbd_eduard": 15,
    "kir_nurgul": 16,
    "kjh_karina": 17,
    "kjh_sibday": 18,
    "mdf_oksana": 19,
    "ru_aigul": 20,
    "ru_albina": 21,
    "ru_alexandr": 22,
    "ru_alfia": 23,
    "ru_alfia2": 24,
    "ru_bogdan": 25,
    "ru_dmitriy": 26,
    "ru_eduard": 27,
    "ru_ekaterina": 28,
    "ru_gamat": 29,
    "ru_igor": 30,
    "ru_karina": 31,
    "ru_kejilgan": 32,
    "ru_kermen": 33,
    "ru_marat": 34,
    "ru_miyau": 35,
    "ru_nurgul": 36,
    "ru_oksana": 37,
    "ru_onaoy": 38,
    "ru_ramilia": 39,
    "ru_roman": 40,
    "ru_safarhuja": 41,
    "ru_saida": 42,
    "ru_sibday": 43,
    "ru_vika": 44,
    "ru_zara": 45,
    "ru_zhadyra": 46,
    "ru_zhazira": 47,
    "ru_zinaida": 48,
    "sah_zinaida": 49,
    "tat_albina": 50,
    "tat_marat": 51,
    "tgk_onaoy": 52,
    "tgk_safarhuja": 53,
    "udm_bogdan": 54,
    "ukr_igor": 55,
    "ukr_roman": 56,
    "uzb_saida": 57,
    "xal_kejilgan": 58,
    "xal_kermen": 59,
}
MODEL_FILES: Final = (
    "duration_predictor.onnx",
    "pitch_predictor.onnx",
    "mel_encoder.onnx",
    "mel_decoder.onnx",
    "vocoder.onnx",
)
BUNDLE_FILES: Final = (*MODEL_FILES, "silero.json", "LICENSE")


def tensor_parameter(value: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(value.detach().clone(), requires_grad=False)


class FFTBlock(nn.Module):
    """Export-friendly equivalent of Silero's inference-only FFTBlock."""

    def __init__(self, state: dict[str, torch.Tensor], prefix: str, heads: int = 2):
        super().__init__()
        self.heads = heads
        self.in_proj_weight = tensor_parameter(
            state[f"{prefix}.self_attn.in_proj_weight"]
        )
        self.in_proj_bias = tensor_parameter(
            state[f"{prefix}.self_attn.in_proj_bias"]
        )
        self.out_proj_weight = tensor_parameter(
            state[f"{prefix}.self_attn.out_proj.weight"]
        )
        self.out_proj_bias = tensor_parameter(
            state[f"{prefix}.self_attn.out_proj.bias"]
        )
        self.conv1_weight = tensor_parameter(state[f"{prefix}.conv1.weight"])
        self.conv1_bias = tensor_parameter(state[f"{prefix}.conv1.bias"])
        self.conv2_weight = tensor_parameter(state[f"{prefix}.conv2.weight"])
        self.conv2_bias = tensor_parameter(state[f"{prefix}.conv2.bias"])
        self.norm1_weight = tensor_parameter(state[f"{prefix}.norm1.weight"])
        self.norm1_bias = tensor_parameter(state[f"{prefix}.norm1.bias"])
        self.norm2_weight = tensor_parameter(state[f"{prefix}.norm2.weight"])
        self.norm2_bias = tensor_parameter(state[f"{prefix}.norm2.bias"])
        self.embedding = int(self.norm1_weight.shape[0])
        self.head_dim = self.embedding // heads

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        batch, length, _ = source.shape
        qkv = F.linear(source, self.in_proj_weight, self.in_proj_bias)
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        key = key.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        value = value.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        weights = torch.matmul(
            query / math.sqrt(self.head_dim), key.transpose(-2, -1)
        )
        weights = torch.softmax(weights, dim=-1)
        attention = torch.matmul(weights, value)
        attention = attention.transpose(1, 2).reshape(batch, length, self.embedding)
        attention = F.linear(attention, self.out_proj_weight, self.out_proj_bias)

        source = F.layer_norm(
            source + attention,
            (self.embedding,),
            self.norm1_weight,
            self.norm1_bias,
            1e-5,
        )
        convolution = source.transpose(1, 2)
        convolution = F.conv1d(
            convolution, self.conv1_weight, self.conv1_bias, padding=4
        )
        convolution = F.relu(convolution)
        convolution = F.conv1d(convolution, self.conv2_weight, self.conv2_bias)
        source = (source.transpose(1, 2) + convolution).transpose(1, 2)
        return F.layer_norm(
            source,
            (self.embedding,),
            self.norm2_weight,
            self.norm2_bias,
            1e-5,
        )


class ForwardTransformer(nn.Module):
    def __init__(
        self,
        state: dict[str, torch.Tensor],
        prefix: str,
        layer_names: tuple[str, ...],
    ):
        super().__init__()
        self.scale = tensor_parameter(state[f"{prefix}.pos_encoder.scale"])
        self.register_buffer(
            "position", state[f"{prefix}.pos_encoder.pe"][:, 0, :].detach().clone()
        )
        self.layers = nn.ModuleList(
            FFTBlock(state, f"{prefix}.{name}") for name in layer_names
        )
        self.norm_weight = tensor_parameter(state[f"{prefix}.norm.weight"])
        self.norm_bias = tensor_parameter(state[f"{prefix}.norm.bias"])
        self.embedding = int(self.norm_weight.shape[0])

    def add_position(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.scale * self.position[: value.shape[1]].unsqueeze(0)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.add_position(value)
        for layer in self.layers:
            value = layer(value)
        return F.layer_norm(
            value,
            (self.embedding,),
            self.norm_weight,
            self.norm_bias,
            1e-5,
        )


class SeriesPredictor(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str):
        super().__init__()
        self.embedding = tensor_parameter(state[f"{prefix}.embedding.weight"])
        self.speaker_embedding = tensor_parameter(
            state[f"{prefix}.speaker_embedding.weight"]
        )
        self.transformer = ForwardTransformer(
            state,
            f"{prefix}.transformer",
            tuple(f"layers.{index}" for index in range(4)),
        )
        self.linear_weight = tensor_parameter(state[f"{prefix}.lin.weight"])
        self.linear_bias = tensor_parameter(state[f"{prefix}.lin.bias"])

    def forward(self, tokens: torch.Tensor, speaker_id: torch.Tensor) -> torch.Tensor:
        value = F.embedding(tokens, self.embedding)
        speaker = F.embedding(speaker_id, self.speaker_embedding).unsqueeze(1)
        value = self.transformer(value + speaker)
        return F.linear(value, self.linear_weight, self.linear_bias)


class DurationPredictor(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        self.predictor = SeriesPredictor(state, "dur_predictor.dur_pred")

    def forward(self, tokens: torch.Tensor, speaker_id: torch.Tensor) -> torch.Tensor:
        return self.predictor(tokens, speaker_id).squeeze(-1)


class PitchPredictor(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        self.predictor = SeriesPredictor(state, "pitch_predictor.pitch_pred")

    def forward(self, tokens: torch.Tensor, speaker_id: torch.Tensor) -> torch.Tensor:
        return self.predictor(tokens, speaker_id).transpose(1, 2)


class MelEncoder(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        self.embedding = tensor_parameter(state["mel_encoder.embedding.weight"])
        self.speaker_embedding = tensor_parameter(
            state["mel_encoder.speaker_embedding.weight"]
        )
        self.transformer = ForwardTransformer(
            state,
            "mel_encoder.encoder",
            tuple(f"layers.{index}" for index in range(4)),
        )
        self.pitch_weight = tensor_parameter(state["mel_encoder.pitch_proj.weight"])
        self.pitch_bias = tensor_parameter(state["mel_encoder.pitch_proj.bias"])

    def forward(
        self,
        tokens: torch.Tensor,
        speaker_id: torch.Tensor,
        pitch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = self.transformer(F.embedding(tokens, self.embedding))
        speaker = F.embedding(speaker_id, self.speaker_embedding).unsqueeze(1)
        encoded = value + speaker
        pitch_embedding = F.conv1d(
            pitch, self.pitch_weight, self.pitch_bias, padding=1
        ).transpose(1, 2)
        return encoded, pitch_embedding


class MelDecoder(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        prefix = "mel_decoder.decoder"
        self.scale = tensor_parameter(state[f"{prefix}.pos_encoder.scale"])
        self.register_buffer(
            "position", state[f"{prefix}.pos_encoder.pe"][:, 0, :].detach().clone()
        )
        self.pre = FFTBlock(state, f"{prefix}.pre_vanilla_layers.0")
        # The released JIT graph evaluates both shorten blocks from the same
        # downsampled tensor and consumes only the second result.
        self.shorten = FFTBlock(state, f"{prefix}.shorten_layers.1")
        self.upsample_weight = tensor_parameter(
            state[f"{prefix}.upsample.proj.weight"]
        )
        self.upsample_bias = tensor_parameter(state[f"{prefix}.upsample.proj.bias"])
        self.post = FFTBlock(state, f"{prefix}.post_vanilla_layers.0")
        self.norm_weight = tensor_parameter(state[f"{prefix}.norm.weight"])
        self.norm_bias = tensor_parameter(state[f"{prefix}.norm.bias"])
        self.linear_weight = tensor_parameter(state["mel_decoder.lin.weight"])
        self.linear_bias = tensor_parameter(state["mel_decoder.lin.bias"])
        self.embedding = int(self.norm_weight.shape[0])

    def forward(self, expanded: torch.Tensor) -> torch.Tensor:
        length = expanded.shape[1]
        value = expanded + self.scale * self.position[:length].unsqueeze(0)
        value = self.pre(value)
        residual = value
        # Appending two zeros is equivalent to padding to the next multiple of
        # three before a stride-three pool: incomplete trailing groups are
        # ignored, while remainders one and two are completed with zeros.
        value = torch.cat((value, torch.zeros_like(value[:, :2, :])), dim=1)
        downsampled = F.avg_pool1d(
            value.transpose(1, 2), kernel_size=3, stride=3
        ).transpose(1, 2)
        downsampled = self.shorten(downsampled)
        upsampled = F.linear(
            downsampled, self.upsample_weight, self.upsample_bias
        ).reshape(value.shape[0], -1, self.embedding)
        value = self.post(upsampled[:, :length, :] + residual)
        value = F.layer_norm(
            value,
            (self.embedding,),
            self.norm_weight,
            self.norm_bias,
            1e-5,
        )
        return F.linear(value, self.linear_weight, self.linear_bias).transpose(1, 2)


class Vocoder(nn.Module):
    def __init__(self, scripted: torch.jit.ScriptModule):
        super().__init__()
        self.scripted = scripted

    def forward(
        self, mel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.scripted(mel, SAMPLE_RATE, 0.0, True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_is_verified(output_dir: Path) -> bool:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for filename in BUNDLE_FILES:
            path = output_dir / filename
            metadata = manifest[filename]
            if (
                not path.is_file()
                or path.stat().st_size != metadata["bytes"]
                or sha256(path) != metadata["sha256"]
            ):
                return False
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return True


def download_verified(url: str, destination: Path, expected_sha256: str) -> None:
    if destination.is_file() and sha256(destination) == expected_sha256:
        print(f"Using verified {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    temporary.unlink(missing_ok=True)
    print(f"Downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        actual = sha256(temporary)
        if actual != expected_sha256:
            raise RuntimeError(
                f"checksum mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def token_ids(text: str) -> torch.Tensor:
    mapping = {symbol: index for index, symbol in enumerate(SYMBOLS)}
    values = [2]
    values.extend(mapping[character] for character in text.lower() if character in mapping)
    values.append(1)
    return torch.tensor([values], dtype=torch.long)


def max_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.detach() - right.detach()).abs().max())


def validate_eager_stages(
    scripted: torch.jit.ScriptModule,
    duration: DurationPredictor,
    pitch: PitchPredictor,
    encoder: MelEncoder,
    decoder: MelDecoder,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = token_ids("Привет, мир! Это проверка Silero.")
    speaker = torch.tensor([SPEAKERS["ru_alexandr"]], dtype=torch.long)
    with torch.inference_mode():
        reference_duration = scripted.dur_predictor(tokens, speaker)
        eager_duration = duration(tokens, speaker)
        reference_pitch = scripted.pitch_predictor(
            tokens, speaker, torch.ones_like(tokens, dtype=torch.long)
        )
        eager_pitch = pitch(tokens, speaker)
        reference_encoded, reference_pitch_embedding = scripted.mel_encoder(
            tokens,
            speaker,
            torch.tensor([0], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            reference_pitch,
        )
        eager_encoded, eager_pitch_embedding = encoder(tokens, speaker, eager_pitch)

        repetitions = torch.round(torch.exp(reference_duration) - 1).long().squeeze(0)
        repetitions[repetitions < 0] = 0
        repetitions[0] = torch.clamp(repetitions[0], max=5)
        expanded = torch.repeat_interleave(
            reference_encoded[0] + reference_pitch_embedding[0],
            repetitions,
            dim=0,
        ).unsqueeze(0)
        reference_mel = scripted.mel_decoder(expanded)
        eager_mel = decoder(expanded)

    differences = {
        "duration": max_difference(reference_duration, eager_duration),
        "pitch": max_difference(reference_pitch, eager_pitch),
        "mel_encoder": max_difference(reference_encoded, eager_encoded),
        "pitch_embedding": max_difference(
            reference_pitch_embedding, eager_pitch_embedding
        ),
        "mel_decoder": max_difference(reference_mel, eager_mel),
    }
    print("Eager parity:", ", ".join(f"{key}={value:.3g}" for key, value in differences.items()))
    if max(differences.values()) > 2e-4:
        raise RuntimeError(f"eager reconstruction parity failed: {differences}")
    return tokens, speaker, eager_pitch, expanded


def export_graph(
    module: nn.Module,
    inputs: tuple[object, ...],
    destination: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    print(f"Exporting {destination.name}")
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            inputs,
            destination,
            export_params=True,
            opset_version=OPSET_VERSION,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    model = onnx.load(destination)
    onnx.checker.check_model(model)


def ort_outputs(path: Path, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, feeds)


def validate_onnx(
    output_dir: Path,
    stages: tuple[nn.Module, ...],
    tokens: torch.Tensor,
    speaker: torch.Tensor,
    pitch_value: torch.Tensor,
    expanded: torch.Tensor,
) -> None:
    duration, pitch, encoder, decoder, vocoder = stages
    cases = (
        (
            "duration_predictor.onnx",
            duration,
            (tokens, speaker),
            {"tokens": tokens.numpy(), "speaker_id": speaker.numpy()},
        ),
        (
            "pitch_predictor.onnx",
            pitch,
            (tokens, speaker),
            {"tokens": tokens.numpy(), "speaker_id": speaker.numpy()},
        ),
        (
            "mel_encoder.onnx",
            encoder,
            (tokens, speaker, pitch_value),
            {
                "tokens": tokens.numpy(),
                "speaker_id": speaker.numpy(),
                "pitch": pitch_value.numpy(),
            },
        ),
        (
            "mel_decoder.onnx",
            decoder,
            (expanded,),
            {"expanded": expanded.numpy()},
        ),
    )
    with torch.inference_mode():
        for filename, module, inputs, feeds in cases:
            expected = module(*inputs)
            expected_values = expected if isinstance(expected, tuple) else (expected,)
            actual_values = ort_outputs(output_dir / filename, feeds)
            difference = max(
                float(np.max(np.abs(reference.detach().numpy() - actual)))
                for reference, actual in zip(expected_values, actual_values, strict=True)
            )
            print(f"ONNX parity {filename}: {difference:.3g}")
            if difference > 2e-3:
                raise RuntimeError(
                    f"ONNX parity failed for {filename}: maximum difference {difference}"
                )

        mel = decoder(expanded)
        expected_vocoder = vocoder(mel)
        actual_vocoder = ort_outputs(output_dir / "vocoder.onnx", {"mel": mel.numpy()})
        difference = max(
            float(np.max(np.abs(reference.detach().numpy() - actual)))
            for reference, actual in zip(expected_vocoder, actual_vocoder, strict=True)
        )
        print(f"ONNX parity vocoder.onnx: {difference:.3g}")
        if difference > 2e-3:
            raise RuntimeError(
                f"ONNX parity failed for vocoder.onnx: maximum difference {difference}"
            )


def write_metadata(output_dir: Path) -> None:
    config = {
        "format_version": 1,
        "model": "v5_cis_base_nostress",
        "source_url": MODEL_URL,
        "source_sha256": MODEL_SHA256,
        "license": "MIT",
        "sample_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "win_length": WIN_LENGTH,
        "symbols": SYMBOLS,
        "bos_id": 2,
        "eos_id": 1,
        "default_speaker": "ru_alexandr",
        "speakers": SPEAKERS,
        "onnx_opset": OPSET_VERSION,
    }
    (output_dir / "silero.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        filename: {
            "sha256": sha256(output_dir / filename),
            "bytes": (output_dir / filename).stat().st_size,
        }
        for filename in BUNDLE_FILES
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def convert(source: Path, output_dir: Path, force: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not force and bundle_is_verified(output_dir):
        print(f"Silero ONNX bundle already exists in {output_dir}; use --force to rebuild")
        return

    print(f"Loading {source}")
    scripted = torch.jit.load(source, map_location="cpu").eval()
    state = dict(scripted.state_dict())
    duration = DurationPredictor(state).eval()
    pitch = PitchPredictor(state).eval()
    encoder = MelEncoder(state).eval()
    decoder = MelDecoder(state).eval()
    vocoder = Vocoder(scripted.vocoder).eval()

    tokens, speaker, pitch_value, expanded = validate_eager_stages(
        scripted, duration, pitch, encoder, decoder
    )
    export_graph(
        duration,
        (tokens, speaker),
        output_dir / MODEL_FILES[0],
        ["tokens", "speaker_id"],
        ["log_durations"],
        {
            "tokens": {1: "text_length"},
            "log_durations": {1: "text_length"},
        },
    )
    export_graph(
        pitch,
        (tokens, speaker),
        output_dir / MODEL_FILES[1],
        ["tokens", "speaker_id"],
        ["pitch"],
        {"tokens": {1: "text_length"}, "pitch": {2: "text_length"}},
    )
    export_graph(
        encoder,
        (tokens, speaker, pitch_value),
        output_dir / MODEL_FILES[2],
        ["tokens", "speaker_id", "pitch"],
        ["encoded", "pitch_embedding"],
        {
            "tokens": {1: "text_length"},
            "pitch": {2: "text_length"},
            "encoded": {1: "text_length"},
            "pitch_embedding": {1: "text_length"},
        },
    )
    export_graph(
        decoder,
        (expanded,),
        output_dir / MODEL_FILES[3],
        ["expanded"],
        ["mel"],
        {"expanded": {1: "frame_length"}, "mel": {2: "frame_length"}},
    )
    with torch.inference_mode():
        example_mel = decoder(expanded)
    export_graph(
        scripted.vocoder,
        (example_mel, SAMPLE_RATE, 0.0, True),
        output_dir / MODEL_FILES[4],
        ["mel"],
        ["magnitude", "cosine", "sine"],
        {
            "mel": {2: "frame_length"},
            "magnitude": {2: "frame_length"},
            "cosine": {2: "frame_length"},
            "sine": {2: "frame_length"},
        },
    )
    validate_onnx(
        output_dir,
        (duration, pitch, encoder, decoder, vocoder),
        tokens,
        speaker,
        pitch_value,
        expanded,
    )
    write_metadata(output_dir)
    print(f"Silero V5 CIS Base ONNX bundle is ready in {output_dir}")


def parse_args() -> argparse.Namespace:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository / "models" / "silero-v5-cis-base",
        help="directory for the converted ONNX bundle",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="existing v5_cis_base_nostress.jit file; skips model download",
    )
    parser.add_argument("--force", action="store_true", help="rebuild existing graphs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if not args.force and bundle_is_verified(output_dir):
        print(f"Silero ONNX bundle already exists in {output_dir}; use --force to rebuild")
        return 0
    with tempfile.TemporaryDirectory(prefix="rusttts-silero-") as temporary:
        temporary_dir = Path(temporary)
        if args.source is None:
            source = temporary_dir / "v5_cis_base_nostress.jit"
            download_verified(MODEL_URL, source, MODEL_SHA256)
        else:
            source = args.source.resolve()
            if not source.is_file():
                raise FileNotFoundError(f"Silero source model not found: {source}")
            actual = sha256(source)
            if actual != MODEL_SHA256:
                raise RuntimeError(
                    f"Silero source checksum mismatch: expected {MODEL_SHA256}, got {actual}"
                )
        license_path = output_dir / "LICENSE"
        download_verified(LICENSE_URL, license_path, LICENSE_SHA256)
        convert(source, output_dir, args.force)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Silero conversion failed: {error}", file=sys.stderr)
        raise
