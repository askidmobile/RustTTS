#[cfg(feature = "ort")]
use std::path::Path;

use serde::Deserialize;
use tts_core::{TtsError, TtsResult};

#[cfg(feature = "ort")]
use crate::load_bounded_json;

#[cfg(feature = "ort")]
const MAX_CONFIG_JSON_BYTES: usize = 64 * 1024;
pub(crate) const OFFICIAL_SAMPLE_RATE: u32 = 44_100;
pub(crate) const OFFICIAL_BASE_CHUNK_SIZE: usize = 512;
pub(crate) const OFFICIAL_CHUNK_COMPRESS_FACTOR: usize = 6;
pub(crate) const OFFICIAL_LATENT_DIM: usize = 24;

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Config {
    pub(crate) ae: AeConfig,
    pub(crate) ttl: TtlConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AeConfig {
    pub(crate) sample_rate: u32,
    pub(crate) base_chunk_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct TtlConfig {
    pub(crate) chunk_compress_factor: usize,
    pub(crate) latent_dim: usize,
}

impl Config {
    #[cfg(feature = "ort")]
    pub(crate) fn load(path: &Path) -> TtsResult<Self> {
        let config: Self = load_bounded_json(path, "configuration", MAX_CONFIG_JSON_BYTES)?;
        config.validate()?;
        Ok(config)
    }

    pub(crate) fn validate(&self) -> TtsResult<()> {
        if self.ae.sample_rate != OFFICIAL_SAMPLE_RATE {
            return Err(TtsError::config(format!(
                "Supertonic ae.sample_rate must be {OFFICIAL_SAMPLE_RATE}, got {}",
                self.ae.sample_rate
            )));
        }
        if self.ae.base_chunk_size != OFFICIAL_BASE_CHUNK_SIZE {
            return Err(TtsError::config(format!(
                "Supertonic ae.base_chunk_size must be {OFFICIAL_BASE_CHUNK_SIZE}, got {}",
                self.ae.base_chunk_size
            )));
        }
        if self.ttl.chunk_compress_factor != OFFICIAL_CHUNK_COMPRESS_FACTOR {
            return Err(TtsError::config(format!(
                "Supertonic ttl.chunk_compress_factor must be {OFFICIAL_CHUNK_COMPRESS_FACTOR}, got {}",
                self.ttl.chunk_compress_factor
            )));
        }
        if self.ttl.latent_dim != OFFICIAL_LATENT_DIM {
            return Err(TtsError::config(format!(
                "Supertonic ttl.latent_dim must be {OFFICIAL_LATENT_DIM}, got {}",
                self.ttl.latent_dim
            )));
        }
        Ok(())
    }

    pub(crate) fn chunk_size(&self) -> usize {
        self.ae.base_chunk_size * self.ttl.chunk_compress_factor
    }

    pub(crate) fn latent_channels(&self) -> usize {
        self.ttl.latent_dim * self.ttl.chunk_compress_factor
    }

    #[cfg(test)]
    fn from_json(json: &str) -> TtsResult<Self> {
        let config: Self = serde_json::from_str(json).map_err(|error| {
            TtsError::Serialization(format!("invalid test Supertonic configuration: {error}"))
        })?;
        config.validate()?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_official_supertonic_3_dimensions() {
        let config = Config::from_json(
            r#"{
                "ae": { "sample_rate": 44100, "base_chunk_size": 512 },
                "ttl": { "chunk_compress_factor": 6, "latent_dim": 24 }
            }"#,
        )
        .expect("valid configuration");

        assert_eq!(config.chunk_size(), 3_072);
        assert_eq!(config.latent_channels(), 144);
    }

    #[test]
    fn rejects_non_official_dimensions() {
        let zero_chunk = Config::from_json(
            r#"{
                "ae": { "sample_rate": 44100, "base_chunk_size": 0 },
                "ttl": { "chunk_compress_factor": 6, "latent_dim": 24 }
            }"#,
        )
        .expect_err("zero chunk size must be rejected");
        assert!(zero_chunk.to_string().contains("base_chunk_size"));

        let incompatible_factor = Config::from_json(
            r#"{
                "ae": { "sample_rate": 44100, "base_chunk_size": 512 },
                "ttl": { "chunk_compress_factor": 256, "latent_dim": 4096 }
            }"#,
        )
        .expect_err("incompatible model dimensions must be rejected");
        assert!(
            incompatible_factor
                .to_string()
                .contains("chunk_compress_factor")
        );
    }

    #[test]
    fn rejects_missing_required_sections() {
        let error = Config::from_json(r#"{ "ae": { "sample_rate": 44100 } }"#)
            .expect_err("incomplete configuration must be rejected");
        assert!(matches!(error, TtsError::Serialization(_)));
    }
}
