use std::collections::{HashMap, HashSet};

use serde::Deserialize;
use tts_core::{TtsError, TtsResult};

const MAX_TOKEN_ID: i64 = 177;

#[derive(Debug)]
pub(crate) struct Vocab {
    entries: HashMap<char, i64>,
}

#[derive(Debug, Deserialize)]
struct VocabFile {
    vocab: HashMap<String, i64>,
}

impl Vocab {
    pub(crate) fn load_embedded() -> TtsResult<Self> {
        let raw: VocabFile = serde_json::from_str(include_str!("vocab.json")).map_err(|error| {
            TtsError::Serialization(format!("invalid embedded Kokoro vocabulary: {error}"))
        })?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: VocabFile) -> TtsResult<Self> {
        if raw.vocab.is_empty() {
            return Err(TtsError::config("Kokoro vocabulary must not be empty"));
        }

        let mut entries = HashMap::with_capacity(raw.vocab.len());
        let mut ids = HashSet::with_capacity(raw.vocab.len());
        for (symbol, id) in raw.vocab {
            let mut characters = symbol.chars();
            let character = characters
                .next()
                .ok_or_else(|| TtsError::config("Kokoro vocabulary contains an empty symbol"))?;
            if characters.next().is_some() {
                return Err(TtsError::config(format!(
                    "Kokoro vocabulary symbol `{symbol}` must contain exactly one character"
                )));
            }
            if !(1..=MAX_TOKEN_ID).contains(&id) {
                return Err(TtsError::config(format!(
                    "Kokoro vocabulary ID for `{symbol}` must be in 1..={MAX_TOKEN_ID}, got {id}"
                )));
            }
            if !ids.insert(id) {
                return Err(TtsError::config(format!(
                    "Kokoro vocabulary contains duplicate token ID {id}"
                )));
            }
            entries.insert(character, id);
        }

        Ok(Self { entries })
    }

    #[cfg(test)]
    pub(crate) fn tokenize(&self, phonemes: &str) -> Vec<i64> {
        phonemes
            .chars()
            .filter_map(|character| self.entries.get(&character).copied())
            .collect()
    }

    pub(crate) fn token_for(&self, character: char) -> Option<i64> {
        self.entries.get(&character).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_vocab_matches_kokoro_v1_ids() {
        let vocab = Vocab::load_embedded().expect("embedded vocabulary");

        assert_eq!(vocab.token_for(';'), Some(1));
        assert_eq!(vocab.token_for(' '), Some(16));
        assert_eq!(vocab.token_for('h'), Some(50));
        assert_eq!(vocab.token_for('ə'), Some(83));
        assert_eq!(vocab.token_for('ˈ'), Some(156));
        assert_eq!(vocab.token_for('ᵻ'), Some(177));
        assert_eq!(vocab.token_for('$'), None);
    }

    #[test]
    fn tokenization_drops_symbols_outside_the_model_vocab() {
        let vocab = Vocab::load_embedded().expect("embedded vocabulary");
        assert_eq!(
            vocab.tokenize("həlˈoʊ 😀"),
            vec![50, 83, 54, 156, 57, 135, 16]
        );
    }
}
