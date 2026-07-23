use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Component, Path};

use ndarray::Array3;
use ndarray_npy::NpzReader;
use tts_core::{TtsError, TtsResult};
use zip::ZipArchive;

use crate::DEFAULT_SPEAKER;

const STYLE_ROWS: usize = 510;
const STYLE_DIM: usize = 256;
const MAX_ARCHIVE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARCHIVE_ENTRIES: usize = 128;
const MAX_ENTRY_BYTES: u64 = 1024 * 1024;
const MAX_UNCOMPRESSED_BYTES: u64 = 96 * 1024 * 1024;

#[derive(Debug)]
pub(crate) struct VoiceCatalog {
    entries: BTreeMap<String, VoiceStyle>,
    names: Vec<String>,
    default_key: String,
}

#[derive(Debug)]
struct VoiceStyle {
    values: Vec<f32>,
}

impl VoiceCatalog {
    pub(crate) fn load(path: &Path) -> TtsResult<Self> {
        validate_archive(path)?;

        let file = File::open(path).map_err(|source| TtsError::ModelLoad {
            path: path.to_path_buf(),
            source,
        })?;
        let mut archive = NpzReader::new(file).map_err(|error| {
            TtsError::Serialization(format!(
                "invalid Kokoro voice archive {}: {error}",
                path.display()
            ))
        })?;
        let archive_names = archive.names().map_err(|error| {
            TtsError::Serialization(format!(
                "failed to list Kokoro voices in {}: {error}",
                path.display()
            ))
        })?;

        let mut entries = BTreeMap::new();
        for archive_name in archive_names {
            let name = normalize_archive_name(&archive_name)?;
            if !is_english_voice(&name) {
                continue;
            }

            let array: Array3<f32> = archive.by_name(&archive_name).map_err(|error| {
                TtsError::Serialization(format!(
                    "failed to read Kokoro voice `{name}` from {}: {error}",
                    path.display()
                ))
            })?;
            if array.shape() != [STYLE_ROWS, 1, STYLE_DIM] {
                return Err(TtsError::config(format!(
                    "Kokoro voice `{name}` must have shape [{STYLE_ROWS}, 1, {STYLE_DIM}], got {:?}",
                    array.shape()
                )));
            }
            if array.iter().any(|value| !value.is_finite()) {
                return Err(TtsError::config(format!(
                    "Kokoro voice `{name}` contains a non-finite style value"
                )));
            }
            let values = array.into_raw_vec_and_offset();
            if values.1.is_some_and(|offset| offset != 0) {
                return Err(TtsError::config(format!(
                    "Kokoro voice `{name}` has an unsupported non-zero array offset"
                )));
            }
            if entries
                .insert(name.clone(), VoiceStyle { values: values.0 })
                .is_some()
            {
                return Err(TtsError::config(format!(
                    "duplicate Kokoro voice name `{name}`"
                )));
            }
        }

        if entries.is_empty() {
            return Err(TtsError::config(format!(
                "Kokoro voice archive {} contains no English voices",
                path.display()
            )));
        }
        let default_key = if entries.contains_key(DEFAULT_SPEAKER) {
            DEFAULT_SPEAKER.to_string()
        } else {
            entries
                .first_key_value()
                .map(|(name, _)| name.clone())
                .ok_or_else(|| TtsError::internal("Kokoro voice catalog unexpectedly empty"))?
        };
        let names = entries.keys().cloned().collect();

        Ok(Self {
            entries,
            names,
            default_key,
        })
    }

    pub(crate) fn resolve_name(&self, requested: Option<&str>) -> TtsResult<&str> {
        let normalized = match requested {
            Some(name) => normalize_requested_name(name)?,
            None => self.default_key.clone(),
        };
        self.entries
            .contains_key(&normalized)
            .then_some(())
            .ok_or_else(|| {
                TtsError::invalid_input(format!(
                    "unknown Kokoro speaker `{}`; available English speakers: {}",
                    requested.unwrap_or(&normalized),
                    self.names.join(", ")
                ))
            })?;
        self.entries
            .get_key_value(&normalized)
            .map(|(name, _)| name.as_str())
            .ok_or_else(|| TtsError::internal("resolved Kokoro voice disappeared"))
    }

    pub(crate) fn style_for_tokens(&self, name: &str, token_count: usize) -> TtsResult<Vec<f32>> {
        let voice = self
            .entries
            .get(name)
            .ok_or_else(|| TtsError::internal(format!("Kokoro voice `{name}` is not loaded")))?;
        if token_count >= STYLE_ROWS {
            return Err(TtsError::invalid_input(format!(
                "Kokoro token count {token_count} exceeds the maximum {}",
                STYLE_ROWS - 1
            )));
        }
        let start = token_count.checked_mul(STYLE_DIM).ok_or_else(|| {
            TtsError::ResourceExhausted("style offset overflows usize".to_string())
        })?;
        let end = start.checked_add(STYLE_DIM).ok_or_else(|| {
            TtsError::ResourceExhausted("style range overflows usize".to_string())
        })?;
        Ok(voice.values[start..end].to_vec())
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }
}

fn validate_archive(path: &Path) -> TtsResult<()> {
    let metadata = path.metadata().map_err(|source| TtsError::ModelLoad {
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(TtsError::config(format!(
            "Kokoro voice archive must be a non-empty regular file: {}",
            path.display()
        )));
    }
    if metadata.len() > MAX_ARCHIVE_BYTES {
        return Err(TtsError::config(format!(
            "Kokoro voice archive exceeds {MAX_ARCHIVE_BYTES} bytes: {}",
            path.display()
        )));
    }

    let file = File::open(path).map_err(|source| TtsError::ModelLoad {
        path: path.to_path_buf(),
        source,
    })?;
    let mut archive = ZipArchive::new(file).map_err(|error| {
        TtsError::Serialization(format!(
            "invalid Kokoro NPZ archive {}: {error}",
            path.display()
        ))
    })?;
    if archive.is_empty() || archive.len() > MAX_ARCHIVE_ENTRIES {
        return Err(TtsError::config(format!(
            "Kokoro voice archive must contain 1..={MAX_ARCHIVE_ENTRIES} entries, got {}",
            archive.len()
        )));
    }

    let mut total_uncompressed = 0_u64;
    for index in 0..archive.len() {
        let entry = archive.by_index(index).map_err(|error| {
            TtsError::Serialization(format!(
                "failed to inspect Kokoro voice archive entry {index}: {error}"
            ))
        })?;
        let name = entry.name();
        let entry_path = Path::new(name);
        let is_flat_npy = entry_path.extension().is_some_and(|ext| ext == "npy")
            && entry_path
                .components()
                .all(|component| matches!(component, Component::Normal(_)))
            && entry_path.components().count() == 1;
        if !entry.is_file() || !is_flat_npy {
            return Err(TtsError::config(format!(
                "Kokoro voice archive entry must be a flat .npy file, got `{name}`"
            )));
        }
        if entry.size() == 0 || entry.size() > MAX_ENTRY_BYTES {
            return Err(TtsError::config(format!(
                "Kokoro voice archive entry `{name}` has invalid size {}",
                entry.size()
            )));
        }
        total_uncompressed = total_uncompressed
            .checked_add(entry.size())
            .ok_or_else(|| {
                TtsError::ResourceExhausted(
                    "Kokoro voice archive uncompressed size overflows u64".to_string(),
                )
            })?;
        if total_uncompressed > MAX_UNCOMPRESSED_BYTES {
            return Err(TtsError::config(format!(
                "Kokoro voice archive exceeds {MAX_UNCOMPRESSED_BYTES} uncompressed bytes"
            )));
        }
    }
    Ok(())
}

fn normalize_archive_name(value: &str) -> TtsResult<String> {
    let stem = value.strip_suffix(".npy").unwrap_or(value);
    normalize_requested_name(stem)
}

fn normalize_requested_name(value: &str) -> TtsResult<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(TtsError::invalid_input(
            "Kokoro speaker name must not be empty",
        ));
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        return Err(TtsError::invalid_input(
            "Kokoro speaker must be a voice name, not a path",
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let stem = lower.strip_suffix(".npy").unwrap_or(&lower);
    if stem.is_empty()
        || !stem
            .chars()
            .all(|character| character.is_ascii_lowercase() || character == '_')
    {
        return Err(TtsError::invalid_input(format!(
            "invalid Kokoro speaker name `{value}`"
        )));
    }
    Ok(stem.to_string())
}

fn is_english_voice(name: &str) -> bool {
    ["af_", "am_", "bf_", "bm_"]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_voice_names_and_filters_language_prefixes() {
        assert_eq!(
            normalize_requested_name(" AF_HEART.npy ").expect("voice"),
            "af_heart"
        );
        assert!(normalize_requested_name("../af_heart.npy").is_err());
        assert!(is_english_voice("af_heart"));
        assert!(is_english_voice("bm_george"));
        assert!(!is_english_voice("ff_siwis"));
        assert!(!is_english_voice("zf_xiaobei"));
    }

    #[test]
    fn style_row_is_selected_by_unpadded_token_length() {
        let mut values = vec![0.0; STYLE_ROWS * STYLE_DIM];
        values[42 * STYLE_DIM] = 0.75;
        let mut entries = BTreeMap::new();
        entries.insert("af_test".to_string(), VoiceStyle { values });
        let catalog = VoiceCatalog {
            entries,
            names: vec!["af_test".to_string()],
            default_key: "af_test".to_string(),
        };

        let style = catalog.style_for_tokens("af_test", 42).expect("style row");
        assert_eq!(style.len(), STYLE_DIM);
        assert_eq!(style[0], 0.75);
        assert!(catalog.style_for_tokens("af_test", STYLE_ROWS).is_err());
    }
}
