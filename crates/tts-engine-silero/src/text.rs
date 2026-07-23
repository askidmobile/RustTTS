use std::collections::HashMap;

use text_normalizer::num2words;
use tts_core::{Lang, TtsError, TtsResult};

pub(crate) const MAX_CHUNK_CHARS: usize = 300;

pub(crate) struct Tokenizer {
    tokens: HashMap<char, i64>,
    bos_id: i64,
    eos_id: i64,
}

impl Tokenizer {
    pub(crate) fn new(symbols: &str, bos_id: i64, eos_id: i64) -> TtsResult<Self> {
        let tokens: HashMap<char, i64> = symbols
            .chars()
            .enumerate()
            .map(|(index, symbol)| (symbol, index as i64))
            .collect();
        if tokens.is_empty() {
            return Err(TtsError::config("Silero symbol table is empty"));
        }
        Ok(Self {
            tokens,
            bos_id,
            eos_id,
        })
    }

    pub(crate) fn prepare_chunks(&self, text: &str) -> TtsResult<Vec<Vec<i64>>> {
        let normalized = normalize_russian(text)?;
        let chunks = chunk_text(&normalized, MAX_CHUNK_CHARS);
        if chunks.is_empty() {
            return Err(TtsError::tokenization(
                "Silero preprocessing produced no text chunks",
            ));
        }
        chunks.iter().map(|chunk| self.tokenize(chunk)).collect()
    }

    fn tokenize(&self, text: &str) -> TtsResult<Vec<i64>> {
        let mut result = Vec::with_capacity(text.chars().count() + 2);
        result.push(self.bos_id);
        for character in text.chars() {
            let id = self.tokens.get(&character).copied().ok_or_else(|| {
                TtsError::tokenization(format!(
                    "Silero symbol table does not contain `{character}`"
                ))
            })?;
            result.push(id);
        }
        result.push(self.eos_id);
        Ok(result)
    }
}

fn normalize_russian(text: &str) -> TtsResult<String> {
    if text.contains('\0') {
        return Err(TtsError::invalid_input(
            "Silero text must not contain a NUL byte",
        ));
    }

    let with_numbers = expand_ascii_integers(text)?;
    let mut normalized = Vec::with_capacity(with_numbers.chars().count());
    for character in with_numbers.to_lowercase().chars() {
        match character {
            '\u{0301}' => {
                let previous = normalized.pop().ok_or_else(|| {
                    TtsError::invalid_input("combining stress mark must follow a Russian vowel")
                })?;
                normalized.push('+');
                normalized.push(previous);
            }
            '\u{00a0}' | '\t' | '\n' | '\r' => normalized.push(' '),
            '\u{2018}' | '\u{2019}' | '\u{00b4}' | '`' => normalized.push('\''),
            '\u{2013}' | '\u{2014}' => normalized.push('—'),
            '\u{2026}' => normalized.push('…'),
            '"' | '(' | ')' | '[' | ']' | '{' | '}' | '/' | '\\' | '_' => normalized.push(' '),
            value if value.is_ascii_alphabetic() => {
                normalized.extend(transliterate_latin(value).chars());
            }
            value if value.is_alphabetic() && !is_supported_cyrillic(value) => {
                return Err(TtsError::invalid_input(format!(
                    "Silero V5 CIS Base Russian backend does not support character `{value}`"
                )));
            }
            value if value.is_ascii_digit() => {
                return Err(TtsError::internal(
                    "Silero number expansion unexpectedly left an ASCII digit",
                ));
            }
            value
                if value.is_alphabetic()
                    || value.is_whitespace()
                    || matches!(
                        value,
                        '!' | '\'' | '+' | ',' | '-' | '.' | ':' | ';' | '?' | '—' | '…'
                    ) =>
            {
                normalized.push(value)
            }
            _ => normalized.push(' '),
        }
    }

    let mut result = normalized
        .into_iter()
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if result.is_empty() {
        return Err(TtsError::invalid_input(
            "Silero text is empty after preprocessing",
        ));
    }
    if !result
        .chars()
        .next_back()
        .is_some_and(|character| matches!(character, '.' | '!' | '?' | '…'))
    {
        result.push('.');
    }
    Ok(result)
}

fn expand_ascii_integers(text: &str) -> TtsResult<String> {
    let mut result = String::with_capacity(text.len());
    let mut digits = String::new();

    let flush_digits = |digits: &mut String, result: &mut String| -> TtsResult<()> {
        if digits.is_empty() {
            return Ok(());
        }
        if digits.len() > 15 {
            return Err(TtsError::invalid_input(format!(
                "Silero cannot normalize an integer with {} digits",
                digits.len()
            )));
        }
        let value: i64 = digits.parse().map_err(|error| {
            TtsError::normalization(format!("failed to parse integer `{digits}`: {error}"))
        })?;
        result.push_str(&num2words::num_to_words(value, Lang::Ru));
        digits.clear();
        Ok(())
    };

    for character in text.chars() {
        if character.is_ascii_digit() {
            digits.push(character);
        } else {
            flush_digits(&mut digits, &mut result)?;
            result.push(character);
        }
    }
    flush_digits(&mut digits, &mut result)?;
    Ok(result)
}

fn is_supported_cyrillic(character: char) -> bool {
    matches!(character, '\u{0400}'..='\u{04ff}')
}

fn transliterate_latin(character: char) -> &'static str {
    match character {
        'a' => "а",
        'b' => "б",
        'c' => "к",
        'd' => "д",
        'e' => "е",
        'f' => "ф",
        'g' => "г",
        'h' => "х",
        'i' => "и",
        'j' => "дж",
        'k' => "к",
        'l' => "л",
        'm' => "м",
        'n' => "н",
        'o' => "о",
        'p' => "п",
        'q' => "к",
        'r' => "р",
        's' => "с",
        't' => "т",
        'u' => "у",
        'v' => "в",
        'w' => "в",
        'x' => "кс",
        'y' => "й",
        'z' => "з",
        _ => "",
    }
}

fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let characters: Vec<char> = text.chars().collect();
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < characters.len() {
        let nominal_end = start.saturating_add(max_chars).min(characters.len());
        let mut end = nominal_end;
        if nominal_end < characters.len() {
            let preferred_start = start + max_chars / 2;
            if let Some(boundary) = (preferred_start..nominal_end).rev().find(|index| {
                characters[*index].is_whitespace()
                    || matches!(characters[*index], '.' | '!' | '?' | ';' | ':' | ',')
            }) {
                end = boundary + 1;
            }
        }
        let chunk: String = characters[start..end].iter().collect();
        let chunk = chunk.trim();
        if !chunk.is_empty() {
            chunks.push(chunk.to_string());
        }
        start = end;
        while start < characters.len() && characters[start].is_whitespace() {
            start += 1;
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYMBOLS: &str =
        "|||!'+,-.:;?hабвгдежзийклмнопрстуфхцчшщъыьэюяёєіїјўґғҕҗҙқҝҡңҥҫүұҳҷҹһӑӗәӝӟӣӥӧөӯӱӳӵӏ—… ";

    #[test]
    fn tokenizes_official_russian_format() {
        let tokenizer = Tokenizer::new(SYMBOLS, 2, 1).expect("tokenizer");
        let chunks = tokenizer
            .prepare_chunks("Прив+ет, мир!")
            .expect("token chunks");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].first(), Some(&2));
        assert_eq!(chunks[0].last(), Some(&1));
    }

    #[test]
    fn converts_combining_stress_and_numbers() {
        let normalized = normalize_russian("В 2026 году молоко\u{301}").expect("normalization");
        assert!(normalized.contains("две тысячи"));
        assert!(normalized.contains("молок+о"));
        assert!(normalized.ends_with('.'));
    }

    #[test]
    fn transliterates_latin_product_names() {
        assert_eq!(
            normalize_russian("Silero").expect("normalization"),
            "силеро."
        );
    }

    #[test]
    fn chunks_long_text_without_losing_characters() {
        let text = "слово ".repeat(120);
        let normalized = normalize_russian(&text).expect("normalization");
        let chunks = chunk_text(&normalized, 100);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 100));
    }
}
