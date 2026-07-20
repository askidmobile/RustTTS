#[cfg(feature = "ort")]
use std::collections::BTreeMap;
#[cfg(feature = "ort")]
use std::fs;
#[cfg(feature = "ort")]
use std::path::Path;

use serde::Deserialize;
use tts_core::{TtsError, TtsResult};

#[cfg(feature = "ort")]
use crate::load_bounded_json;

pub(crate) const STYLE_TTL_SHAPE: [usize; 3] = [1, 50, 256];
pub(crate) const STYLE_DP_SHAPE: [usize; 3] = [1, 8, 16];
#[cfg(feature = "ort")]
const MAX_VOICE_STYLE_JSON_BYTES: usize = 1024 * 1024;
#[cfg(feature = "ort")]
const MAX_VOICE_STYLES: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct VoiceStyle {
    pub(crate) ttl: Vec<f32>,
    pub(crate) dp: Vec<f32>,
}

#[cfg(feature = "ort")]
#[derive(Debug)]
pub(crate) struct VoiceCatalog {
    entries: BTreeMap<String, VoiceEntry>,
    names: Vec<String>,
    default_key: String,
}

#[cfg(feature = "ort")]
#[derive(Debug)]
struct VoiceEntry {
    name: String,
    style: VoiceStyle,
}

#[derive(Debug, Deserialize)]
struct VoiceStyleFile {
    style_ttl: StyleComponent,
    style_dp: StyleComponent,
}

#[derive(Debug, Deserialize)]
struct StyleComponent {
    data: Vec<Vec<Vec<f32>>>,
    dims: Vec<usize>,
    #[serde(rename = "type")]
    dtype: String,
}

impl VoiceStyle {
    #[cfg(feature = "ort")]
    fn load(path: &Path) -> TtsResult<Self> {
        let raw: VoiceStyleFile =
            load_bounded_json(path, "voice style", MAX_VOICE_STYLE_JSON_BYTES)?;
        Self::from_raw(raw, &path.display().to_string())
    }

    fn from_raw(raw: VoiceStyleFile, source: &str) -> TtsResult<Self> {
        let ttl = flatten_component(raw.style_ttl, STYLE_TTL_SHAPE, "style_ttl", source)?;
        let dp = flatten_component(raw.style_dp, STYLE_DP_SHAPE, "style_dp", source)?;
        Ok(Self { ttl, dp })
    }
}

#[cfg(feature = "ort")]
impl VoiceCatalog {
    pub(crate) fn load(directory: &Path) -> TtsResult<Self> {
        let read_dir = fs::read_dir(directory).map_err(|source| TtsError::ModelLoad {
            path: directory.to_path_buf(),
            source,
        })?;
        let mut paths = Vec::new();
        for entry in read_dir {
            let entry = entry.map_err(TtsError::Io)?;
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|value| value.eq_ignore_ascii_case("json"))
            {
                paths.push(path);
            }
        }
        paths.sort();

        if paths.is_empty() {
            return Err(TtsError::config(format!(
                "no Supertonic voice style JSON files found in {}",
                directory.display()
            )));
        }
        if paths.len() > MAX_VOICE_STYLES {
            return Err(TtsError::config(format!(
                "Supertonic voice style directory contains {} JSON files; maximum is {MAX_VOICE_STYLES}",
                paths.len()
            )));
        }

        let mut entries = BTreeMap::new();
        for path in paths {
            let name = path
                .file_stem()
                .and_then(|value| value.to_str())
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    TtsError::config(format!(
                        "voice style file has an invalid UTF-8 name: {}",
                        path.display()
                    ))
                })?
                .to_string();
            let key = name.to_lowercase();
            let style = VoiceStyle::load(&path)?;
            if entries
                .insert(key.clone(), VoiceEntry { name, style })
                .is_some()
            {
                return Err(TtsError::config(format!(
                    "duplicate Supertonic voice style name (case-insensitive): {key}"
                )));
            }
        }

        let default_key = if entries.contains_key("m1") {
            "m1".to_string()
        } else {
            entries
                .first_key_value()
                .map(|(key, _)| key.clone())
                .ok_or_else(|| TtsError::internal("voice catalog unexpectedly empty"))?
        };
        let names = entries.values().map(|entry| entry.name.clone()).collect();

        Ok(Self {
            entries,
            names,
            default_key,
        })
    }

    pub(crate) fn resolve(&self, requested: Option<&str>) -> TtsResult<&VoiceStyle> {
        let key = match requested {
            Some(value) => normalize_speaker_name(value)?,
            None => self.default_key.clone(),
        };
        self.entries
            .get(&key)
            .map(|entry| &entry.style)
            .ok_or_else(|| {
                TtsError::invalid_input(format!(
                    "unknown Supertonic speaker `{}`; available speakers: {}",
                    requested.unwrap_or(&key),
                    self.names.join(", ")
                ))
            })
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }
}

fn normalize_speaker_name(value: &str) -> TtsResult<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(TtsError::invalid_input(
            "Supertonic speaker name must not be empty",
        ));
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        return Err(TtsError::invalid_input(
            "Supertonic speaker must be a style name or JSON file name, not a path",
        ));
    }

    let lower = trimmed.to_lowercase();
    let stem = lower.strip_suffix(".json").unwrap_or(&lower);
    if stem.is_empty() {
        return Err(TtsError::invalid_input(
            "Supertonic speaker JSON file name must include a stem",
        ));
    }
    Ok(stem.to_string())
}

fn flatten_component(
    component: StyleComponent,
    expected: [usize; 3],
    component_name: &str,
    source: &str,
) -> TtsResult<Vec<f32>> {
    if component.dtype != "float32" {
        return Err(TtsError::config(format!(
            "{source} {component_name}.type must be `float32`, got `{}`",
            component.dtype
        )));
    }
    if component.dims.as_slice() != expected {
        return Err(TtsError::config(format!(
            "{source} {component_name}.dims must be {expected:?}, got {:?}",
            component.dims
        )));
    }
    if component.data.len() != expected[0] {
        return Err(style_shape_error(source, component_name, expected));
    }

    let expected_len = expected.iter().product();
    let mut flattened = Vec::with_capacity(expected_len);
    for matrix in component.data {
        if matrix.len() != expected[1] {
            return Err(style_shape_error(source, component_name, expected));
        }
        for row in matrix {
            if row.len() != expected[2] {
                return Err(style_shape_error(source, component_name, expected));
            }
            if row.iter().any(|value| !value.is_finite()) {
                return Err(TtsError::config(format!(
                    "{source} {component_name}.data contains a non-finite value"
                )));
            }
            flattened.extend(row);
        }
    }
    if flattened.len() != expected_len {
        return Err(style_shape_error(source, component_name, expected));
    }
    Ok(flattened)
}

fn style_shape_error(source: &str, component_name: &str, expected: [usize; 3]) -> TtsError {
    TtsError::config(format!(
        "{source} {component_name}.data does not match declared shape {expected:?}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn component(shape: [usize; 3]) -> StyleComponent {
        StyleComponent {
            data: (0..shape[0])
                .map(|_| (0..shape[1]).map(|_| vec![0.25; shape[2]]).collect())
                .collect(),
            dims: shape.to_vec(),
            dtype: "float32".to_string(),
        }
    }

    #[test]
    fn validates_and_flattens_official_style_shapes() {
        let style = VoiceStyle::from_raw(
            VoiceStyleFile {
                style_ttl: component(STYLE_TTL_SHAPE),
                style_dp: component(STYLE_DP_SHAPE),
            },
            "fixture",
        )
        .expect("valid style");

        assert_eq!(style.ttl.len(), STYLE_TTL_SHAPE.iter().product::<usize>());
        assert_eq!(style.dp.len(), STYLE_DP_SHAPE.iter().product::<usize>());
    }

    #[test]
    fn rejects_declared_or_nested_shape_mismatch() {
        let mut wrong_dims = component(STYLE_TTL_SHAPE);
        wrong_dims.dims = vec![1, 49, 256];
        let error = VoiceStyle::from_raw(
            VoiceStyleFile {
                style_ttl: wrong_dims,
                style_dp: component(STYLE_DP_SHAPE),
            },
            "fixture",
        )
        .expect_err("wrong dimensions must fail");
        assert!(error.to_string().contains("style_ttl.dims"));

        let mut wrong_data = component(STYLE_DP_SHAPE);
        wrong_data.data[0][0].pop();
        let error = VoiceStyle::from_raw(
            VoiceStyleFile {
                style_ttl: component(STYLE_TTL_SHAPE),
                style_dp: wrong_data,
            },
            "fixture",
        )
        .expect_err("ragged data must fail");
        assert!(error.to_string().contains("does not match"));
    }

    #[test]
    fn rejects_wrong_dtype_and_non_finite_values() {
        let mut wrong_dtype = component(STYLE_DP_SHAPE);
        wrong_dtype.dtype = "float64".to_string();
        let error = flatten_component(wrong_dtype, STYLE_DP_SHAPE, "style_dp", "fixture")
            .expect_err("wrong dtype must fail");
        assert!(error.to_string().contains("float32"));

        let mut non_finite = component(STYLE_DP_SHAPE);
        non_finite.data[0][0][0] = f32::NAN;
        let error = flatten_component(non_finite, STYLE_DP_SHAPE, "style_dp", "fixture")
            .expect_err("NaN must fail");
        assert!(error.to_string().contains("non-finite"));
    }

    #[test]
    fn normalizes_style_name_and_json_file_name() {
        assert_eq!(normalize_speaker_name(" M1 ").expect("name"), "m1");
        assert_eq!(normalize_speaker_name("F5.JSON").expect("file"), "f5");
        assert!(normalize_speaker_name("../M1.json").is_err());
        assert!(normalize_speaker_name("  ").is_err());
    }
}
