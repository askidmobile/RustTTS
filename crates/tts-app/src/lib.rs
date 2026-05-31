//! TTS Desktop Application Library
//!
//! Provides Tauri commands for text-to-speech synthesis.

mod tts;

pub use tts::{
    AppMetrics, AppState, get_available_languages, get_available_models, get_available_speakers,
    get_engines, get_engines_info, get_metrics, init_tts, set_engine, set_sampling, speak,
    stop_audio,
};

/// Run the Tauri application.
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("tts_app=info".parse().unwrap())
                .add_directive("runtime=info".parse().unwrap()),
        )
        .init();

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            init_tts,
            speak,
            stop_audio,
            set_sampling,
            get_metrics,
            get_engines,
            get_engines_info,
            set_engine,
            get_available_models,
            get_available_speakers,
            get_available_languages,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
