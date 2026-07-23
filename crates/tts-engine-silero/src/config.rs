use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use serde::Deserialize;
use tts_core::{TtsError, TtsResult};

pub(crate) const CONFIG_FILE: &str = "silero.json";
pub(crate) const MODEL_NAME: &str = "v5_cis_base_nostress";
pub(crate) const MODEL_FILES: [&str; 5] = [
    "duration_predictor.onnx",
    "pitch_predictor.onnx",
    "mel_encoder.onnx",
    "mel_decoder.onnx",
    "vocoder.onnx",
];

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const EXPECTED_SOURCE_URL: &str = "https://models.silero.ai/models/tts/ru/v5_cis_base_nostress.jit";
const EXPECTED_SOURCE_SHA256: &str =
    "d7d361caf78b8480bcd65a0c367af665a2bf6f06c8507306e3781dc7c6ce781b";
const EXPECTED_SAMPLE_RATE: u32 = 48_000;
const EXPECTED_N_FFT: usize = 2_400;
const EXPECTED_HOP_LENGTH: usize = 600;
const EXPECTED_WIN_LENGTH: usize = 2_400;
const EXPECTED_SPEAKERS: usize = 60;
const EXPECTED_SYMBOLS: &str =
    "|||!'+,-.:;?hабвгдежзийклмнопрстуфхцчшщъыьэюяёєіїјўґғҕҗҙқҝҡңҥҫүұҳҷҹһӑӗәӝӟӣӥӧөӯӱӳӵӏ—… ";
const RUSSIAN_SPEAKERS: [(&str, i64); 29] = [
    ("ru_aigul", 20),
    ("ru_albina", 21),
    ("ru_alexandr", 22),
    ("ru_alfia", 23),
    ("ru_alfia2", 24),
    ("ru_bogdan", 25),
    ("ru_dmitriy", 26),
    ("ru_eduard", 27),
    ("ru_ekaterina", 28),
    ("ru_gamat", 29),
    ("ru_igor", 30),
    ("ru_karina", 31),
    ("ru_kejilgan", 32),
    ("ru_kermen", 33),
    ("ru_marat", 34),
    ("ru_miyau", 35),
    ("ru_nurgul", 36),
    ("ru_oksana", 37),
    ("ru_onaoy", 38),
    ("ru_ramilia", 39),
    ("ru_roman", 40),
    ("ru_safarhuja", 41),
    ("ru_saida", 42),
    ("ru_sibday", 43),
    ("ru_vika", 44),
    ("ru_zara", 45),
    ("ru_zhadyra", 46),
    ("ru_zhazira", 47),
    ("ru_zinaida", 48),
];

#[derive(Debug, Deserialize)]
pub(crate) struct Config {
    pub(crate) format_version: u32,
    pub(crate) model: String,
    pub(crate) source_url: String,
    pub(crate) source_sha256: String,
    pub(crate) license: String,
    pub(crate) sample_rate: u32,
    pub(crate) n_fft: usize,
    pub(crate) hop_length: usize,
    pub(crate) win_length: usize,
    pub(crate) symbols: String,
    pub(crate) bos_id: i64,
    pub(crate) eos_id: i64,
    pub(crate) default_speaker: String,
    pub(crate) speakers: BTreeMap<String, i64>,
    pub(crate) onnx_opset: u32,
}

impl Config {
    pub(crate) fn load(model_dir: &Path) -> TtsResult<Self> {
        let path = model_dir.join(CONFIG_FILE);
        let metadata = fs::metadata(&path).map_err(|source| TtsError::ModelLoad {
            path: path.clone(),
            source,
        })?;
        if !metadata.is_file() || metadata.len() == 0 {
            return Err(TtsError::config(format!(
                "Silero configuration must be a non-empty regular file: {}",
                path.display()
            )));
        }
        if metadata.len() > MAX_CONFIG_BYTES {
            return Err(TtsError::config(format!(
                "Silero configuration exceeds {MAX_CONFIG_BYTES} bytes: {}",
                path.display()
            )));
        }

        let bytes = fs::read(&path).map_err(|source| TtsError::ModelLoad {
            path: path.clone(),
            source,
        })?;
        let config: Self = serde_json::from_slice(&bytes).map_err(|error| {
            TtsError::Serialization(format!(
                "invalid Silero configuration {}: {error}",
                path.display()
            ))
        })?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> TtsResult<()> {
        if self.format_version != 1 {
            return Err(TtsError::config(format!(
                "unsupported Silero bundle format {}; expected 1",
                self.format_version
            )));
        }
        if self.model != MODEL_NAME {
            return Err(TtsError::config(format!(
                "unsupported Silero model `{}`; expected `{MODEL_NAME}`",
                self.model
            )));
        }
        if self.source_url != EXPECTED_SOURCE_URL || self.source_sha256 != EXPECTED_SOURCE_SHA256 {
            return Err(TtsError::config(
                "Silero source metadata does not match the supported V5 CIS Base checkpoint",
            ));
        }
        if self.license != "MIT" {
            return Err(TtsError::config(format!(
                "Silero V5 CIS Base bundle must declare the MIT license, got `{}`",
                self.license
            )));
        }
        if self.sample_rate != EXPECTED_SAMPLE_RATE
            || self.n_fft != EXPECTED_N_FFT
            || self.hop_length != EXPECTED_HOP_LENGTH
            || self.win_length != EXPECTED_WIN_LENGTH
        {
            return Err(TtsError::config(format!(
                "Silero audio configuration must be {EXPECTED_SAMPLE_RATE} Hz, n_fft={EXPECTED_N_FFT}, hop={EXPECTED_HOP_LENGTH}, win={EXPECTED_WIN_LENGTH}; got {} Hz, n_fft={}, hop={}, win={}",
                self.sample_rate, self.n_fft, self.hop_length, self.win_length
            )));
        }
        if self.onnx_opset != 17 {
            return Err(TtsError::config(format!(
                "Silero bundle must use ONNX opset 17, got {}",
                self.onnx_opset
            )));
        }

        if self.symbols != EXPECTED_SYMBOLS {
            return Err(TtsError::config(
                "Silero symbol table does not match the supported checkpoint",
            ));
        }
        if self.bos_id != 2 || self.eos_id != 1 {
            return Err(TtsError::config(format!(
                "Silero token boundary IDs must be BOS=2 and EOS=1, got BOS={} and EOS={}",
                self.bos_id, self.eos_id
            )));
        }

        if self.speakers.len() != EXPECTED_SPEAKERS {
            return Err(TtsError::config(format!(
                "Silero speaker map must contain {EXPECTED_SPEAKERS} entries, got {}",
                self.speakers.len()
            )));
        }
        if self.default_speaker != "ru_alexandr" {
            return Err(TtsError::config(format!(
                "Silero default speaker must be `ru_alexandr`, got `{}`",
                self.default_speaker
            )));
        }
        let ids: HashSet<i64> = self.speakers.values().copied().collect();
        if ids.len() != EXPECTED_SPEAKERS
            || ids
                .iter()
                .any(|id| !(0..EXPECTED_SPEAKERS as i64).contains(id))
        {
            return Err(TtsError::config(
                "Silero speaker IDs must be unique and cover the range 0..60",
            ));
        }
        if RUSSIAN_SPEAKERS
            .iter()
            .any(|(name, id)| self.speakers.get(*name) != Some(id))
        {
            return Err(TtsError::config(
                "Silero Russian speaker map does not match the supported checkpoint",
            ));
        }
        Ok(())
    }

    pub(crate) fn russian_speakers(&self) -> Vec<String> {
        RUSSIAN_SPEAKERS
            .iter()
            .map(|(speaker, _)| (*speaker).to_string())
            .collect()
    }

    pub(crate) fn resolve_russian_speaker(
        &self,
        requested: Option<&str>,
    ) -> TtsResult<(String, i64)> {
        let name = requested
            .map(|speaker| speaker.trim().to_ascii_lowercase())
            .filter(|speaker| !speaker.is_empty())
            .unwrap_or_else(|| self.default_speaker.clone());
        if !name.starts_with("ru_") {
            return Err(TtsError::invalid_input(format!(
                "Silero Russian synthesis requires a `ru_` speaker, got `{name}`"
            )));
        }
        let id = self.speakers.get(&name).copied().ok_or_else(|| {
            TtsError::invalid_input(format!(
                "unknown Silero Russian speaker `{name}`; available speakers: {}",
                self.russian_speakers().join(", ")
            ))
        })?;
        Ok((name, id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_config() -> Config {
        let mut speakers: BTreeMap<String, i64> = (0..60)
            .filter(|id| !(20..=48).contains(id))
            .map(|id| (format!("speaker_{id}"), id))
            .collect();
        speakers.extend(
            RUSSIAN_SPEAKERS
                .iter()
                .map(|(name, id)| ((*name).to_string(), *id)),
        );
        Config {
            format_version: 1,
            model: MODEL_NAME.to_string(),
            source_url: EXPECTED_SOURCE_URL.to_string(),
            source_sha256: EXPECTED_SOURCE_SHA256.to_string(),
            license: "MIT".to_string(),
            sample_rate: EXPECTED_SAMPLE_RATE,
            n_fft: EXPECTED_N_FFT,
            hop_length: EXPECTED_HOP_LENGTH,
            win_length: EXPECTED_WIN_LENGTH,
            symbols: EXPECTED_SYMBOLS.to_string(),
            bos_id: 2,
            eos_id: 1,
            default_speaker: "ru_alexandr".to_string(),
            speakers,
            onnx_opset: 17,
        }
    }

    #[test]
    fn accepts_expected_bundle_contract() {
        assert!(valid_config().validate().is_ok());
    }

    #[test]
    fn rejects_non_mit_bundle() {
        let mut config = valid_config();
        config.license = "CC-BY-NC-SA-4.0".to_string();
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_checkpoint_contract_drift() {
        let mut config = valid_config();
        config.symbols.push('x');
        assert!(config.validate().is_err());

        let mut config = valid_config();
        config.speakers.insert("ru_alexandr".to_string(), 23);
        assert!(config.validate().is_err());
    }
}
