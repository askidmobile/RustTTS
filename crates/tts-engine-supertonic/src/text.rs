use std::sync::OnceLock;

use regex::Regex;
use tts_core::{TtsError, TtsResult};
use unicode_normalization::UnicodeNormalization;

pub(crate) const MAX_CHUNK_CHARS: usize = 300;

const ABBREVIATIONS: &[&str] = &[
    "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Sr.", "Jr.", "St.", "Ave.", "Rd.", "Blvd.", "Dept.",
    "Inc.", "Ltd.", "Co.", "Corp.", "etc.", "vs.", "i.e.", "e.g.", "Ph.D.",
];

pub(crate) fn preprocess_text(text: &str, language: &str) -> TtsResult<String> {
    if !matches!(language, "ru" | "en" | "na") {
        return Err(TtsError::invalid_input(format!(
            "unsupported Supertonic language tag `{language}`; expected ru, en, or na"
        )));
    }

    let mut normalized: String = text.nfkd().collect();
    normalized = emoji_regex().replace_all(&normalized, "").into_owned();

    for (from, to) in [
        ("–", "-"),
        ("‑", "-"),
        ("—", "-"),
        ("_", " "),
        ("\u{201c}", "\""),
        ("\u{201d}", "\""),
        ("\u{2018}", "'"),
        ("\u{2019}", "'"),
        ("´", "'"),
        ("`", "'"),
        ("[", " "),
        ("]", " "),
        ("|", " "),
        ("/", " "),
        ("#", " "),
        ("→", " "),
        ("←", " "),
    ] {
        normalized = normalized.replace(from, to);
    }
    for symbol in ["♥", "☆", "♡", "©", "\\"] {
        normalized = normalized.replace(symbol, "");
    }
    for (from, to) in [
        ("@", " at "),
        ("e.g.,", "for example, "),
        ("i.e.,", "that is, "),
    ] {
        normalized = normalized.replace(from, to);
    }

    normalized = punctuation_spacing_regex()
        .replace_all(&normalized, "$1")
        .into_owned();
    while normalized.contains("\"\"") {
        normalized = normalized.replace("\"\"", "\"");
    }
    while normalized.contains("''") {
        normalized = normalized.replace("''", "'");
    }
    normalized = whitespace_regex()
        .replace_all(&normalized, " ")
        .trim()
        .to_string();

    if normalized.is_empty() {
        return Err(TtsError::invalid_input(
            "Supertonic text is empty after preprocessing",
        ));
    }
    if !normalized
        .chars()
        .next_back()
        .is_some_and(is_terminal_character)
    {
        normalized.push('.');
    }

    Ok(format!("<{language}>{normalized}</{language}>"))
}

pub(crate) fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    for paragraph in paragraph_regex().split(trimmed) {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() {
            continue;
        }

        let mut current = String::new();
        for sentence in split_sentences(paragraph) {
            for unit in split_oversized_piece(&sentence, max_chars) {
                append_unit(&mut chunks, &mut current, &unit, max_chars);
            }
        }
        flush_current(&mut chunks, &mut current);
    }
    chunks
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();

    while let Some((index, character)) = chars.next() {
        if !matches!(character, '.' | '!' | '?') {
            continue;
        }
        let end = index + character.len_utf8();
        let at_boundary = chars.peek().is_none_or(|(_, next)| next.is_whitespace());
        if !at_boundary {
            continue;
        }

        let candidate = text[start..end].trim();
        if character == '.' && ABBREVIATIONS.iter().any(|item| candidate.ends_with(item)) {
            continue;
        }
        if !candidate.is_empty() {
            sentences.push(candidate.to_string());
        }
        start = end;
        while text[start..]
            .chars()
            .next()
            .is_some_and(char::is_whitespace)
        {
            start += text[start..]
                .chars()
                .next()
                .map(char::len_utf8)
                .unwrap_or(0);
        }
    }

    if start < text.len() {
        let remainder = text[start..].trim();
        if !remainder.is_empty() {
            sentences.push(remainder.to_string());
        }
    }
    if sentences.is_empty() {
        vec![text.trim().to_string()]
    } else {
        sentences
    }
}

fn split_oversized_piece(piece: &str, max_chars: usize) -> Vec<String> {
    if char_len(piece) <= max_chars {
        return vec![piece.trim().to_string()];
    }

    let mut units = Vec::new();
    for clause in piece.split_inclusive([',', ';', ':']) {
        let clause = clause.trim();
        if clause.is_empty() {
            continue;
        }
        if char_len(clause) <= max_chars {
            units.push(clause.to_string());
            continue;
        }

        let mut word_group = String::new();
        for word in clause.split_whitespace() {
            if char_len(word) > max_chars {
                if !word_group.is_empty() {
                    units.push(std::mem::take(&mut word_group));
                }
                units.extend(hard_split(word, max_chars));
            } else if word_group.is_empty() {
                word_group.push_str(word);
            } else if char_len(&word_group) + 1 + char_len(word) <= max_chars {
                word_group.push(' ');
                word_group.push_str(word);
            } else {
                units.push(std::mem::take(&mut word_group));
                word_group.push_str(word);
            }
        }
        if !word_group.is_empty() {
            units.push(word_group);
        }
    }
    units
}

fn hard_split(value: &str, max_chars: usize) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    for character in value.chars() {
        if char_len(&current) == max_chars {
            result.push(std::mem::take(&mut current));
        }
        current.push(character);
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

fn append_unit(chunks: &mut Vec<String>, current: &mut String, unit: &str, max_chars: usize) {
    let unit = unit.trim();
    if unit.is_empty() {
        return;
    }
    if current.is_empty() {
        current.push_str(unit);
    } else if char_len(current) + 1 + char_len(unit) <= max_chars {
        current.push(' ');
        current.push_str(unit);
    } else {
        flush_current(chunks, current);
        current.push_str(unit);
    }
}

fn flush_current(chunks: &mut Vec<String>, current: &mut String) {
    if !current.is_empty() {
        chunks.push(std::mem::take(current));
    }
}

fn char_len(value: &str) -> usize {
    value.chars().count()
}

fn is_terminal_character(character: char) -> bool {
    matches!(
        character,
        '.' | '!'
            | '?'
            | ';'
            | ':'
            | ','
            | '\''
            | '"'
            | ')'
            | ']'
            | '}'
            | '…'
            | '。'
            | '」'
            | '』'
            | '】'
            | '〉'
            | '》'
            | '›'
            | '»'
    )
}

fn emoji_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(concat!(
            r"[\x{1F600}-\x{1F64F}\x{1F300}-\x{1F5FF}\x{1F680}-\x{1F6FF}",
            r"\x{1F700}-\x{1F77F}\x{1F780}-\x{1F7FF}\x{1F800}-\x{1F8FF}",
            r"\x{1F900}-\x{1F9FF}\x{1FA00}-\x{1FA6F}\x{1FA70}-\x{1FAFF}",
            r"\x{2600}-\x{26FF}\x{2700}-\x{27BF}\x{1F1E6}-\x{1F1FF}]+"
        ))
        .expect("static emoji regular expression must compile")
    })
}

fn punctuation_spacing_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r#"\s+([,.!?;:'])"#)
            .expect("static punctuation-spacing regular expression must compile")
    })
}

fn whitespace_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"\s+").expect("static whitespace regex must compile"))
}

fn paragraph_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r"\n\s*\n").expect("static paragraph regular expression must compile")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocesses_symbols_and_wraps_language() {
        let result = preprocess_text("  Hello—world 😀 @ home  ", "en").expect("preprocess");
        assert_eq!(result, "<en>Hello-world at home.</en>");

        let russian = preprocess_text("Привет", "ru").expect("preprocess Russian");
        assert_eq!(russian, "<ru>Привет.</ru>");
    }

    #[test]
    fn rejects_invalid_language_and_empty_processed_text() {
        assert!(preprocess_text("hello", "mixed").is_err());
        assert!(preprocess_text("😀", "na").is_err());
    }

    #[test]
    fn keeps_abbreviations_inside_sentence() {
        let chunks = chunk_text(
            "Dr. Smith arrived early. The meeting started immediately.",
            35,
        );
        assert_eq!(
            chunks,
            vec![
                "Dr. Smith arrived early.",
                "The meeting started immediately."
            ]
        );
    }

    #[test]
    fn chunks_by_unicode_characters_and_hard_splits_long_words() {
        let chunks = chunk_text("Приветмирбезпробелов ещё слова", 10);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 10));
        assert_eq!(
            chunks.concat().replace(' ', ""),
            "Приветмирбезпробеловещёслова"
        );
    }

    #[test]
    fn separates_paragraphs_and_never_returns_empty_chunks() {
        let chunks = chunk_text("First paragraph.\n\nSecond paragraph.", MAX_CHUNK_CHARS);
        assert_eq!(chunks, vec!["First paragraph.", "Second paragraph."]);
        assert!(chunk_text("  \n\n  ", MAX_CHUNK_CHARS).is_empty());
    }
}
