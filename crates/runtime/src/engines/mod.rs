//! TTS engine implementations.
//!
//! Every engine implements the `TtsEngine` trait from `tts-core`. Qwen3-TTS,
//! Supertonic 3, Kokoro-82M, and Silero V5 CIS Base share the same runtime
//! selection surface.

pub mod kokoro;
pub mod qwen3;
pub mod silero;
pub mod supertonic;
pub mod xtts;

use tts_core::{EngineInfo, EngineKind, TtsEngine};

/// Создать движок по типу.
pub fn create_engine(kind: EngineKind) -> Box<dyn TtsEngine> {
    match kind {
        EngineKind::Qwen3 => Box::new(qwen3::Qwen3Engine::new()),
        EngineKind::Supertonic3 => {
            #[cfg(feature = "supertonic")]
            {
                Box::new(tts_engine_supertonic::SupertonicEngine::new())
            }
            #[cfg(not(feature = "supertonic"))]
            {
                Box::new(supertonic::SupertonicEngine::new())
            }
        }
        EngineKind::Kokoro => {
            #[cfg(feature = "kokoro")]
            {
                Box::new(tts_engine_kokoro::KokoroEngine::new())
            }
            #[cfg(not(feature = "kokoro"))]
            {
                Box::new(kokoro::KokoroEngine::new())
            }
        }
        EngineKind::Silero => {
            #[cfg(feature = "silero")]
            {
                Box::new(tts_engine_silero::SileroEngine::new())
            }
            #[cfg(not(feature = "silero"))]
            {
                Box::new(silero::SileroEngine::new())
            }
        }
        EngineKind::XTTSv2 => Box::new(xtts::XTTSEngine::new()),
    }
}

/// Информация о всех доступных движках.
pub fn get_engines_info(engines: &[Box<dyn TtsEngine>]) -> Vec<EngineInfo> {
    engines
        .iter()
        .map(|e| {
            let kind = e.kind();
            EngineInfo {
                kind,
                loaded: e.is_loaded(),
                speakers: e.supported_speakers(),
                languages: e
                    .supported_languages()
                    .into_iter()
                    .map(|l| format!("{l:?}"))
                    .collect(),
            }
        })
        .collect()
}
