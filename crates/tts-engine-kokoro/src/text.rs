use tts_core::{Lang, TtsError, TtsResult};

#[cfg(feature = "ort")]
use crate::vocab::Vocab;

/// The voice-style archive contains rows for token lengths 0 through 509.
#[cfg(feature = "ort")]
pub(crate) const MAX_MODEL_TOKENS: usize = 509;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhonemeLanguage {
    EnglishUs,
    EnglishGb,
    Russian,
}

impl PhonemeLanguage {
    #[cfg(feature = "ort")]
    fn espeak_voice(self) -> &'static str {
        match self {
            Self::EnglishUs => "en-US",
            Self::EnglishGb => "en-GB",
            Self::Russian => "ru",
        }
    }
}

#[cfg(feature = "ort")]
pub(crate) fn prepare_token_chunks(
    text: &str,
    language: Lang,
    speaker: &str,
    vocab: &Vocab,
) -> TtsResult<Vec<Vec<i64>>> {
    let phoneme_language = resolve_language(language, speaker)?;

    let phoneme_sentences = phonemize(text, phoneme_language)?;

    let mut chunks = Vec::new();
    for sentence in phoneme_sentences {
        let cleaned = clean_phonemes(&sentence, phoneme_language);
        let tokens_with_boundaries: Vec<(i64, bool)> = cleaned
            .chars()
            .filter_map(|character| {
                vocab
                    .token_for(character)
                    .map(|token| (token, is_chunk_boundary(character)))
            })
            .collect();
        if tokens_with_boundaries.is_empty() {
            continue;
        }
        chunks.extend(split_token_sequence(
            &tokens_with_boundaries,
            MAX_MODEL_TOKENS,
        ));
    }

    if chunks.is_empty() {
        return Err(TtsError::tokenization(
            "Kokoro phonemization produced no model tokens",
        ));
    }
    Ok(chunks)
}

fn resolve_language(language: Lang, speaker: &str) -> TtsResult<PhonemeLanguage> {
    match language {
        Lang::Ru => Ok(PhonemeLanguage::Russian),
        Lang::En => {
            let normalized = speaker.trim().to_ascii_lowercase();
            if normalized.starts_with("bf_") || normalized.starts_with("bm_") {
                Ok(PhonemeLanguage::EnglishGb)
            } else {
                Ok(PhonemeLanguage::EnglishUs)
            }
        }
        Lang::Mixed => Err(TtsError::invalid_input(
            "Kokoro does not auto-detect mixed Russian/English text; synthesize each language separately",
        )),
    }
}

#[cfg(feature = "ort")]
fn phonemize(text: &str, language: PhonemeLanguage) -> TtsResult<Vec<String>> {
    use std::sync::{Mutex, OnceLock};

    static ESPEAK_MUTEX: OnceLock<Mutex<()>> = OnceLock::new();

    if text.contains('\0') {
        return Err(TtsError::invalid_input(
            "Kokoro text must not contain a NUL byte",
        ));
    }

    let mutex = ESPEAK_MUTEX.get_or_init(|| Mutex::new(()));
    let _guard = mutex
        .lock()
        .map_err(|_| TtsError::internal("Kokoro eSpeak mutex is poisoned"))?;
    espeak_rs::text_to_phonemes(text, language.espeak_voice(), None).map_err(|error| {
        TtsError::tokenization(format!(
            "Kokoro eSpeak phonemization failed for {}: {error}",
            language.espeak_voice()
        ))
    })
}

fn clean_phonemes(phonemes: &str, language: PhonemeLanguage) -> String {
    let mut cleaned = phonemes
        .replace('\u{0361}', "")
        .replace('ɝ', "ɚ")
        .replace('g', "ɡ")
        .replace('ɬ', "l");

    if matches!(
        language,
        PhonemeLanguage::EnglishUs | PhonemeLanguage::EnglishGb
    ) {
        cleaned = cleaned.replace('x', "k");
    }
    cleaned
}

#[cfg(feature = "ort")]
fn is_chunk_boundary(character: char) -> bool {
    character.is_whitespace() || matches!(character, '.' | ',' | ';' | ':' | '!' | '?' | '—' | '…')
}

fn split_token_sequence(tokens: &[(i64, bool)], max_tokens: usize) -> Vec<Vec<i64>> {
    if max_tokens == 0 {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < tokens.len() {
        let nominal_end = start.saturating_add(max_tokens).min(tokens.len());
        let mut end = nominal_end;
        if nominal_end < tokens.len() {
            let preferred_start = start + max_tokens / 2;
            if let Some(boundary) = (preferred_start..nominal_end)
                .rev()
                .find(|index| tokens[*index].1)
            {
                end = boundary + 1;
            }
        }
        if end == start {
            end = nominal_end;
        }

        let mut chunk_start = start;
        let mut chunk_end = end;
        while chunk_start < chunk_end && tokens[chunk_start].0 == 16 {
            chunk_start += 1;
        }
        while chunk_end > chunk_start && tokens[chunk_end - 1].0 == 16 {
            chunk_end -= 1;
        }
        if chunk_start < chunk_end {
            chunks.push(
                tokens[chunk_start..chunk_end]
                    .iter()
                    .map(|(token, _)| *token)
                    .collect(),
            );
        }
        start = end;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_language_and_english_dialect_from_voice() {
        assert_eq!(
            resolve_language(Lang::En, "af_heart").expect("US voice"),
            PhonemeLanguage::EnglishUs
        );
        assert_eq!(
            resolve_language(Lang::En, "bm_george").expect("GB voice"),
            PhonemeLanguage::EnglishGb
        );
        assert_eq!(
            resolve_language(Lang::Ru, "af_heart").expect("Russian text"),
            PhonemeLanguage::Russian
        );
        assert!(resolve_language(Lang::Mixed, "af_heart").is_err());
    }

    #[test]
    fn splits_at_nearby_boundaries_without_exceeding_limit() {
        let tokens = vec![
            (43, false),
            (44, false),
            (16, true),
            (45, false),
            (46, false),
            (16, true),
            (47, false),
            (48, false),
        ];
        let chunks = split_token_sequence(&tokens, 3);

        assert_eq!(chunks, vec![vec![43, 44], vec![45, 46], vec![47, 48]]);
        assert!(chunks.iter().all(|chunk| chunk.len() <= 3));
    }

    #[test]
    fn cleans_tie_bars_and_language_specific_symbols() {
        assert_eq!(
            clean_phonemes("d\u{0361}ʒ ɝ g ɬ x", PhonemeLanguage::EnglishUs),
            "dʒ ɚ ɡ l k"
        );
        assert_eq!(clean_phonemes("x ʲ", PhonemeLanguage::Russian), "x ʲ");
    }

    #[cfg(feature = "ort")]
    #[test]
    fn phonemizes_english_and_russian_into_model_tokens() {
        let vocab = Vocab::load_embedded().expect("vocabulary");
        let english =
            prepare_token_chunks("Hello world.", Lang::En, "af_heart", &vocab).expect("English");
        let russian =
            prepare_token_chunks("Привет, мир.", Lang::Ru, "af_heart", &vocab).expect("Russian");

        assert!(english.iter().map(Vec::len).sum::<usize>() >= 10);
        assert!(russian.iter().map(Vec::len).sum::<usize>() >= 10);
        assert!(
            english
                .iter()
                .chain(&russian)
                .all(|chunk| chunk.len() <= MAX_MODEL_TOKENS)
        );
    }
}
