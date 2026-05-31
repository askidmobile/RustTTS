//! TTS Pipeline - full text-to-speech processing pipeline.
//!
//! Combines all components: normalizer → tokenizer → acoustic model → codec.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device};
use tracing::{debug, info, instrument};

use acoustic_model::{CodePredictor, CodePredictorConfig, Model as AcousticModel, SamplingConfig};
use audio_codec_12hz::{
    Codec12Hz, DEFAULT_CROSSFADE_MS, StreamingDecoder, smooth_frame_boundaries_default,
    smooth_silence_transitions_default,
};
use text_normalizer::Normalizer;
use text_tokenizer::{MockTokenizer, Qwen3TTSTokens, Tokenizer};
use tts_core::{
    AudioChunk, AudioCodec, Lang, NormText, SynthesisRequest, TextNormalizer, TextTokenizer,
    TtsError, TtsResult,
};

use crate::profiler::Profiler;

/// Backend selection for the pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineBackend {
    /// Use mock components (for testing without model weights).
    Mock,
    /// Use real neural network components.
    Neural,
}

/// Configuration for the TTS pipeline.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Backend selection.
    pub backend: PipelineBackend,
    /// Default language for text normalization.
    pub default_lang: Lang,
    /// Crossfade duration in milliseconds for streaming.
    pub crossfade_ms: f32,
    /// Default chunk size in tokens for streaming.
    pub chunk_tokens: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Default speaker for CustomVoice models (e.g., "vivian", "ryan").
    pub default_speaker: Option<String>,
    /// Whether the model is a CustomVoice model (requires speaker prompt format).
    pub is_custom_voice: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            backend: PipelineBackend::Mock,
            default_lang: Lang::Ru,
            crossfade_ms: DEFAULT_CROSSFADE_MS,
            chunk_tokens: 10,
            max_seq_len: 400,
            default_speaker: None,
            is_custom_voice: false,
        }
    }
}

impl PipelineConfig {
    /// Create a mock pipeline configuration.
    pub fn mock() -> Self {
        Self {
            backend: PipelineBackend::Mock,
            ..Default::default()
        }
    }

    /// Create a neural pipeline configuration.
    pub fn neural() -> Self {
        Self {
            backend: PipelineBackend::Neural,
            ..Default::default()
        }
    }
}

/// Tokenizer backend - either mock or real.
enum TokenizerBackend {
    Mock(MockTokenizer),
    Real(Box<Tokenizer>),
}

impl std::fmt::Debug for TokenizerBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mock(_) => write!(f, "MockTokenizer"),
            Self::Real(_) => write!(f, "Tokenizer"),
        }
    }
}

/// Acoustic model backend - either mock or real neural model.
enum AcousticBackend {
    /// Mock acoustic generation (no model weights needed).
    Mock,
    /// Real neural acoustic model with optional CodePredictor.
    Neural {
        model: Arc<AcousticModel>,
        code_predictor: Option<Arc<CodePredictor>>,
    },
}

impl std::fmt::Debug for AcousticBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mock => write!(f, "MockAcoustic"),
            Self::Neural { code_predictor, .. } => {
                if code_predictor.is_some() {
                    write!(f, "NeuralAcoustic(with CodePredictor)")
                } else {
                    write!(f, "NeuralAcoustic(zeroth only)")
                }
            }
        }
    }
}

/// The main TTS pipeline combining all processing stages.
///
/// Supports both mock (for testing) and real (with model weights) backends.
#[derive(Debug)]
pub struct TtsPipeline {
    normalizer: Normalizer,
    tokenizer: TokenizerBackend,
    acoustic: AcousticBackend,
    codec: Codec12Hz,
    config: PipelineConfig,
    /// Special token IDs for Qwen3-TTS.
    special_tokens: Qwen3TTSTokens,
    /// Device for tensor operations.
    device: Device,
    /// Dynamic sampling config (can be changed at runtime without &mut self).
    sampling: Arc<parking_lot::Mutex<DynamicSampling>>,
}

/// Dynamic sampling configuration for runtime changes.
#[derive(Debug, Clone)]
struct DynamicSampling {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
}

impl Default for DynamicSampling {
    fn default() -> Self {
        Self {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
        }
    }
}

impl TtsPipeline {
    /// Update sampling parameters at runtime.
    pub fn set_sampling(
        &self,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
    ) {
        let mut s = self.sampling.lock();
        s.temperature = temperature;
        s.top_k = top_k;
        s.top_p = top_p;
        s.repetition_penalty = repetition_penalty;
    }

    fn dynamic_sampling(&self) -> DynamicSampling {
        self.sampling.lock().clone()
    }

    /// Create a new mock pipeline for testing.
    pub fn new_mock() -> TtsResult<Self> {
        let config = PipelineConfig::mock();

        info!("Creating mock TTS pipeline");

        Ok(Self {
            normalizer: Normalizer::new(),
            tokenizer: TokenizerBackend::Mock(MockTokenizer::new(65536)),
            acoustic: AcousticBackend::Mock,
            codec: Codec12Hz::new_mock(),
            config,
            special_tokens: Qwen3TTSTokens::default(),
            device: Device::Cpu,
            sampling: Arc::new(parking_lot::Mutex::new(DynamicSampling::default())),
        })
    }

    /// Load pipeline from pretrained model directories.
    ///
    /// # Arguments
    /// * `talker_dir` - Path to Qwen3-TTS talker model directory
    /// * `tokenizer_dir` - Path to tokenizer directory (or same as talker_dir)
    /// * `codec_dir` - Path to Qwen3-TTS-Tokenizer-12Hz directory
    /// * `device` - Device to load models on (CPU or CUDA)
    #[instrument(skip_all)]
    pub fn from_pretrained(
        talker_dir: impl AsRef<Path>,
        tokenizer_dir: impl AsRef<Path>,
        codec_dir: impl AsRef<Path>,
        device: &Device,
    ) -> TtsResult<Self> {
        Self::from_pretrained_with_dtype(talker_dir, tokenizer_dir, codec_dir, device, None)
    }

    /// Load pipeline with optional dtype override (F16 for Metal optimization).
    #[instrument(skip_all)]
    pub fn from_pretrained_with_dtype(
        talker_dir: impl AsRef<Path>,
        tokenizer_dir: impl AsRef<Path>,
        codec_dir: impl AsRef<Path>,
        device: &Device,
        dtype: Option<DType>,
    ) -> TtsResult<Self> {
        let talker_dir = talker_dir.as_ref();
        let tokenizer_dir = tokenizer_dir.as_ref();
        let codec_dir = codec_dir.as_ref();

        info!(
            "Loading pipeline from: talker={}, tokenizer={}, codec={}",
            talker_dir.display(),
            tokenizer_dir.display(),
            codec_dir.display()
        );

        // Load tokenizer
        let tokenizer = Tokenizer::from_pretrained(tokenizer_dir)?;
        info!(vocab_size = tokenizer.vocab_size(), "Tokenizer loaded");

        // Load audio codec
        let codec = Codec12Hz::from_pretrained(codec_dir, device)?;
        info!("Audio codec loaded");

        // Try to load acoustic model if weights exist
        let weights_path = Self::find_talker_weights(talker_dir);
        let acoustic = if let Some(weights_path) = weights_path {
            info!("Loading acoustic model from {}", talker_dir.display());
            match Self::load_acoustic_model(talker_dir, device, dtype) {
                Ok(model) => {
                    info!(
                        layers = model.config().num_layers,
                        hidden = model.config().hidden_size,
                        "Acoustic model loaded"
                    );

                    // Try to load CodePredictor from the same weights file
                    let code_predictor =
                        Self::try_load_code_predictor(&weights_path, model.config(), device);

                    AcousticBackend::Neural {
                        model: Arc::new(model),
                        code_predictor,
                    }
                }
                Err(e) => {
                    info!("Failed to load acoustic model: {}, using mock", e);
                    AcousticBackend::Mock
                }
            }
        } else {
            info!("No model weights found, using mock acoustic backend");
            AcousticBackend::Mock
        };

        // Check if this is a CustomVoice model by looking for spk_id in config.json
        let is_custom_voice = Self::detect_custom_voice_model(talker_dir);

        let mut config = PipelineConfig::neural();
        config.is_custom_voice = is_custom_voice;

        info!(
            "Pipeline created with {:?} acoustic backend, is_custom_voice={}",
            acoustic, is_custom_voice
        );

        Ok(Self {
            normalizer: Normalizer::new(),
            tokenizer: TokenizerBackend::Real(Box::new(tokenizer)),
            acoustic,
            codec,
            config,
            special_tokens: Qwen3TTSTokens::default(),
            device: device.clone(),
            sampling: Arc::new(parking_lot::Mutex::new(DynamicSampling::default())),
        })
    }

    fn load_acoustic_model(
        talker_dir: &Path,
        device: &Device,
        dtype: Option<DType>,
    ) -> std::result::Result<AcousticModel, candle_core::Error> {
        match dtype {
            Some(dt) => AcousticModel::from_pretrained_with_dtype(talker_dir, device, dt),
            None => AcousticModel::from_pretrained(talker_dir, device),
        }
    }

    fn find_talker_weights(model_dir: &Path) -> Option<PathBuf> {
        let candidates = [
            "model.gguf",
            "model-q8_0.gguf",
            "model-q4_0.gguf",
            "model.safetensors",
        ];

        candidates
            .iter()
            .map(|name| model_dir.join(name))
            .find(|path| path.exists())
    }

    /// Detect if this is a CustomVoice model by checking config.json for spk_id.
    fn detect_custom_voice_model(model_dir: &Path) -> bool {
        let config_path = model_dir.join("config.json");
        if let Ok(content) = std::fs::read_to_string(&config_path) {
            if let Ok(config) = serde_json::from_str::<serde_json::Value>(&content) {
                // CustomVoice models have talker_config.spk_id object with speaker mappings
                if let Some(spk_id) = config
                    .get("talker_config")
                    .and_then(|t| t.get("spk_id"))
                    .and_then(|s| s.as_object())
                {
                    if !spk_id.is_empty() {
                        info!("Detected CustomVoice model with {} speakers", spk_id.len());
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Try to load CodePredictor from the same weights file as the main model.
    fn try_load_code_predictor(
        weights_path: &Path,
        model_config: &acoustic_model::AcousticModelConfig,
        device: &Device,
    ) -> Option<Arc<CodePredictor>> {
        // Attempt to read parsing code_predictor_config from config.json
        // to get correct hidden_size (which may differ from talker hidden_size)
        let mut hidden_size = model_config.hidden_size;
        let mut num_layers = 5;
        let mut num_attention_heads = model_config.num_attention_heads;
        let mut num_kv_heads = model_config.num_kv_heads;
        let mut intermediate_size = model_config.intermediate_size;
        let mut head_dim = model_config.head_dim;
        let mut num_code_groups = model_config.num_code_groups;
        let mut codebook_size = model_config.codebook_size;
        let mut max_position_embeddings = model_config.max_position_embeddings;
        let mut rope_theta = model_config.rope_theta;
        let mut rms_norm_eps = model_config.rms_norm_eps;

        if let Some(model_dir) = weights_path.parent() {
            let config_path = model_dir.join("config.json");
            if let Ok(content) = std::fs::read_to_string(&config_path) {
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(&content) {
                    if let Some(cp_config) = json
                        .get("talker_config")
                        .and_then(|t| t.get("code_predictor_config"))
                    {
                        if let Some(v) = cp_config.get("hidden_size").and_then(|v| v.as_u64()) {
                            hidden_size = v as usize;
                        }
                        if let Some(v) = cp_config.get("num_hidden_layers").and_then(|v| v.as_u64())
                        {
                            num_layers = v as usize;
                        }
                        if let Some(v) = cp_config
                            .get("num_attention_heads")
                            .and_then(|v| v.as_u64())
                        {
                            num_attention_heads = v as usize;
                        }
                        if let Some(v) = cp_config
                            .get("num_key_value_heads")
                            .and_then(|v| v.as_u64())
                        {
                            num_kv_heads = v as usize;
                        }
                        if let Some(v) = cp_config.get("intermediate_size").and_then(|v| v.as_u64())
                        {
                            intermediate_size = v as usize;
                        }
                        if let Some(v) = cp_config.get("head_dim").and_then(|v| v.as_u64()) {
                            head_dim = v as usize;
                        }
                        if let Some(v) = cp_config.get("num_code_groups").and_then(|v| v.as_u64()) {
                            num_code_groups = v as usize;
                        }
                        if let Some(v) = cp_config.get("codebook_size").and_then(|v| v.as_u64()) {
                            codebook_size = v as usize;
                        }
                        if let Some(v) = cp_config
                            .get("max_position_embeddings")
                            .and_then(|v| v.as_u64())
                        {
                            max_position_embeddings = v as usize;
                        }
                        if let Some(v) = cp_config.get("rope_theta").and_then(|v| v.as_f64()) {
                            rope_theta = v;
                        }
                        if let Some(v) = cp_config.get("rms_norm_eps").and_then(|v| v.as_f64()) {
                            rms_norm_eps = v;
                        }

                        info!(
                            "Found code_predictor_config in config.json, using hidden_size={}",
                            hidden_size
                        );
                    }
                }
            }
        }

        // Create CodePredictor config
        let cp_config = CodePredictorConfig {
            hidden_size,
            num_layers,
            num_attention_heads,
            num_kv_heads,
            intermediate_size,
            head_dim,
            num_code_groups,
            codebook_size,
            max_position_embeddings,
            rope_theta,
            rms_norm_eps,
        };

        match CodePredictor::load(weights_path, cp_config, device) {
            Ok(cp) => {
                info!(
                    "CodePredictor loaded: {} layers, {} residual codebooks",
                    5,
                    model_config.num_code_groups - 1
                );
                Some(Arc::new(cp))
            }
            Err(e) => {
                info!(
                    "CodePredictor not found or failed to load: {}, will use zeroth codebook only",
                    e
                );
                None
            }
        }
    }

    /// Create a neural pipeline with loaded models (legacy API).
    ///
    /// Note: Prefer using `from_pretrained()` instead.
    #[instrument(skip(_acoustic_model_path, _tokenizer_path, _codec_path))]
    #[deprecated(since = "0.2.0", note = "Use from_pretrained() instead")]
    pub fn new_neural(
        _acoustic_model_path: impl AsRef<std::path::Path>,
        _tokenizer_path: impl AsRef<std::path::Path>,
        _codec_path: impl AsRef<std::path::Path>,
    ) -> TtsResult<Self> {
        // For now, return mock pipeline
        info!("Legacy neural pipeline API called, using mock");
        Self::new_mock()
    }

    /// Get the pipeline configuration.
    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Normalize text for the given language.
    pub fn normalize(&self, text: &str, lang: Option<Lang>) -> TtsResult<NormText> {
        let lang = lang.unwrap_or(self.config.default_lang);
        self.normalizer.normalize(text, Some(lang))
    }

    /// Tokenize normalized text.
    pub fn tokenize(&self, text: &NormText) -> TtsResult<Vec<u32>> {
        let seq = match &self.tokenizer {
            TokenizerBackend::Mock(t) => t.encode(text)?,
            TokenizerBackend::Real(t) => t.encode(text)?,
        };
        Ok(seq.ids)
    }

    /// Check if using real (non-mock) tokenizer.
    pub fn has_real_tokenizer(&self) -> bool {
        matches!(self.tokenizer, TokenizerBackend::Real(_))
    }

    /// Check if using real (non-mock) acoustic model.
    pub fn has_real_acoustic(&self) -> bool {
        matches!(self.acoustic, AcousticBackend::Neural { .. })
    }

    /// Check if CodePredictor is loaded for multi-codebook generation.
    pub fn has_code_predictor(&self) -> bool {
        matches!(
            &self.acoustic,
            AcousticBackend::Neural {
                code_predictor: Some(_),
                ..
            }
        )
    }

    /// Check if using real (non-mock) codec.
    pub fn has_real_codec(&self) -> bool {
        self.codec.is_neural()
    }

    /// Check if all components are using real (non-mock) backends.
    pub fn is_fully_neural(&self) -> bool {
        self.has_real_tokenizer() && self.has_real_acoustic() && self.has_real_codec()
    }

    /// Get the device this pipeline is running on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Generate acoustic tokens from text tokens.
    ///
    /// Uses real acoustic model if available, otherwise falls back to mock.
    /// If CodePredictor is available, generates all 16 codebooks;
    /// otherwise, generates only the zeroth codebook.
    pub fn generate_acoustic(&self, text_tokens: &[u32], max_tokens: usize) -> TtsResult<Vec<u32>> {
        if text_tokens.is_empty() {
            return Err(TtsError::invalid_input("empty text tokens"));
        }

        match &self.acoustic {
            AcousticBackend::Neural {
                model,
                code_predictor,
            } => self.generate_acoustic_neural(
                model,
                code_predictor.as_deref(),
                text_tokens,
                max_tokens,
            ),
            AcousticBackend::Mock => self.generate_acoustic_mock(text_tokens, max_tokens),
        }
    }

    /// Generate acoustic tokens using the neural model.
    ///
    /// If CodePredictor is provided, generates all 16 codebooks and returns
    /// them in interleaved format. Otherwise, returns only zeroth codebook.
    ///
    /// This is a simplified version that uses basic prompt format.
    /// For CustomVoice models with speaker/language support, use
    /// `generate_acoustic_with_speaker` instead.
    fn generate_acoustic_neural(
        &self,
        model: &AcousticModel,
        code_predictor: Option<&CodePredictor>,
        text_tokens: &[u32],
        max_tokens: usize,
    ) -> TtsResult<Vec<u32>> {
        use candle_core::Tensor;

        let st = &self.special_tokens;

        debug!(
            text_len = text_tokens.len(),
            codec_bos = st.codec_bos_id,
            codec_eos = st.codec_eos_id,
            max_tokens = max_tokens,
            has_code_predictor = code_predictor.is_some(),
            "Starting neural acoustic generation"
        );

        // Build simple prompt format:
        // Text track: [tts_bos, text_tokens..., tts_eos, tts_pad]
        // Codec track: [codec_pad × (len(text)+2), codec_bos]
        // Combined: text_embed + codec_embed at each position

        // Text track
        let mut text_track: Vec<u32> = Vec::with_capacity(text_tokens.len() + 3);
        text_track.push(st.tts_bos_token_id);
        text_track.extend_from_slice(text_tokens);
        text_track.push(st.tts_eos_token_id);
        text_track.push(st.tts_pad_token_id); // trigger position

        // Codec track (all pad except last is bos)
        let mut codec_track: Vec<u32> = vec![st.codec_pad_id; text_track.len() - 1];
        codec_track.push(st.codec_bos_id); // trigger position

        // Create tensors
        let text_tensor = Tensor::new(text_track.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let codec_tensor = Tensor::new(codec_track.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        // Get embeddings
        let text_embed = model
            .get_text_embedding(&text_tensor)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        let codec_embed = model
            .get_codec_embedding(&codec_tensor)
            .map_err(|e| TtsError::inference(format!("codec embed failed: {e}")))?;

        // Combine embeddings (sum as in Qwen3-TTS dual-track format)
        let combined_embeds = (&text_embed + &codec_embed)
            .map_err(|e| TtsError::inference(format!("embed add failed: {e}")))?;

        debug!(
            text_track_len = text_track.len(),
            codec_track_len = codec_track.len(),
            combined_shape = ?combined_embeds.dims(),
            "Combined embeddings built"
        );

        // Configure sampling - use pipeline config parameters
        let sc = self.dynamic_sampling();
        let sampling_config = SamplingConfig {
            temperature: sc.temperature,
            top_p: sc.top_p,
            top_k: sc.top_k,
            repetition_penalty: sc.repetition_penalty,
            seed: None,
        };

        // WORKAROUND: Calculate min_tokens based on text length to prevent premature EOS
        // TODO: Investigate root cause - model generates EOS too early for some texts
        // ~12 audio tokens/sec at 12Hz, estimate ~0.1s per text token
        let estimated_duration_s = (text_tokens.len() as f32 * 0.1).max(0.5);
        let min_tokens = (estimated_duration_s * 12.0) as usize;

        // Generate using embeddings
        if let Some(cp) = code_predictor {
            // With CodePredictor - generate all 16 codebooks
            let (zeroth_tokens, all_frames, _hidden) = model
                .generate_from_embeds_with_predictor(
                    &combined_embeds,
                    st.tts_pad_token_id,
                    cp,
                    max_tokens,
                    sampling_config,
                    Some(st.codec_eos_id),
                    min_tokens,
                    None, // No trailing text hidden in simple mode
                )
                .map_err(|e| TtsError::inference(format!("generation failed: {e}")))?;

            debug!(
                zeroth_tokens = zeroth_tokens.len(),
                all_frames = all_frames.len(),
                "Generation complete with CodePredictor"
            );

            if zeroth_tokens.is_empty() {
                return Ok(zeroth_tokens);
            }

            // Flatten all frames to interleaved format
            let all_codes_flat: Vec<u32> = all_frames.into_iter().flatten().collect();
            return Ok(all_codes_flat);
        }

        // Without CodePredictor - generate zeroth codebook only
        let (zeroth_tokens, _hidden) = model
            .generate_from_embeds(
                &combined_embeds,
                st.tts_pad_token_id,
                max_tokens,
                sampling_config,
                Some(st.codec_eos_id),
                min_tokens,
            )
            .map_err(|e| TtsError::inference(format!("generation failed: {e}")))?;

        debug!(
            zeroth_tokens = zeroth_tokens.len(),
            "Zeroth codebook generation complete"
        );

        Ok(zeroth_tokens)
    }

    /// Generate acoustic tokens with speaker for CustomVoice models.
    ///
    /// This builds the proper prompt format following Python implementation:
    /// 1. Role prefix: [im_start, assistant, newline] - combined with codec_pad embeddings
    /// 2. Codec prefix: [think, think_bos, lang_id?, think_eos, speaker_id?]
    ///    with text: [tts_pad, ...] - combined embeddings  
    /// 3. Text tokens: [tts_bos, text_tokens..., tts_eos] with [codec_pad, codec_pad..., codec_pad]
    /// 4. Final trigger: [tts_pad] + [codec_bos] to start generation
    fn generate_acoustic_with_speaker(
        &self,
        model: &AcousticModel,
        code_predictor: Option<&CodePredictor>,
        text_tokens: &[u32],
        speaker: Option<&str>,
        lang: Lang,
        max_tokens: usize,
    ) -> TtsResult<Vec<u32>> {
        use candle_core::Tensor;

        let st = &self.special_tokens;

        // Get speaker token ID (optional - for CustomVoice models)
        let speaker_id = speaker.and_then(|s| st.speaker_ids.by_name(s));

        // Get language token ID
        let lang_name = match lang {
            Lang::Ru => "russian",
            Lang::En => "english",
            Lang::Mixed => "english", // Default to English for mixed
        };
        let lang_id = st.language_ids.by_name(lang_name);

        info!(
            "Building CustomVoice prompt: speaker={:?} (id={:?}), lang={} (id={:?}), text_tokens={}",
            speaker,
            speaker_id,
            lang_name,
            lang_id,
            text_tokens.len()
        );

        // ========== Qwen3-TTS CustomVoice non_streaming_mode prompt format ==========
        // From Python SDK analysis:
        // 1. Role prefix: text_projection(im_start, assistant, \n) - NO codec embedding!
        // 2. Codec prefix: (tts_pad × N + tts_bos) + codec[think, think_bos, lang, think_eos, speaker][:-1]
        // 3. Text block: (text + tts_eos) + codec_pad × (len+1)
        // 4. Trigger: tts_pad + codec_bos

        // ========== PART 1: Role prefix - ONLY text_projection, no codec ==========
        let role_prefix: Vec<u32> = vec![
            st.im_start_token_id,  // 151644
            st.assistant_token_id, // 77091
            st.newline_token_id,   // 198
        ];

        let role_prefix_tensor = Tensor::new(role_prefix.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        // Role is ONLY text_projection, no codec embedding added
        let role_embed = model
            .get_text_embedding(&role_prefix_tensor)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        // ========== PART 2: Codec prefix with tts_pad/tts_bos ==========
        // Build codec prefix: [think, think_bos, (lang_id), think_eos, (speaker_id), codec_pad, codec_bos]
        // The last element (codec_bos) will be used in trigger, so we take [:-1] for this part
        let mut codec_prefix_full: Vec<u32> = vec![st.codec_think_id, st.codec_think_bos_id];
        if let Some(lid) = lang_id {
            codec_prefix_full.push(lid);
        }
        codec_prefix_full.push(st.codec_think_eos_id);
        if let Some(sid) = speaker_id {
            codec_prefix_full.push(sid);
        }
        // These two are for the trigger position, but we include codec_pad here
        codec_prefix_full.push(st.codec_pad_id);
        codec_prefix_full.push(st.codec_bos_id);

        // Split: codec_prefix[:-1] for this part
        let codec_prefix: Vec<u32> = codec_prefix_full[..codec_prefix_full.len() - 1].to_vec();

        // Text side for codec prefix: tts_pad × (N-1) + tts_bos
        // Where N = len(codec_prefix)
        let mut text_for_codec: Vec<u32> = vec![st.tts_pad_token_id; codec_prefix.len() - 1];
        text_for_codec.push(st.tts_bos_token_id);

        let codec_prefix_tensor = Tensor::new(codec_prefix.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let text_for_codec_tensor = Tensor::new(text_for_codec.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let codec_prefix_embed = model
            .get_codec_embedding(&codec_prefix_tensor)
            .map_err(|e| TtsError::inference(format!("codec embed failed: {e}")))?;

        let text_for_codec_embed = model
            .get_text_embedding(&text_for_codec_tensor)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        // Combine: text_projection(tts_pad×N + tts_bos) + codec_embed(prefix[:-1])
        let codec_prefix_combined = (&text_for_codec_embed + &codec_prefix_embed)
            .map_err(|e| TtsError::inference(format!("embed add failed: {e}")))?;

        // ========== PART 3: Text tokens with codec_pad ==========
        // Text: [text_tokens..., tts_eos] (tts_bos is already in codec_prefix part)
        // Codec: [codec_pad × (len+1)] - one extra for tts_eos
        let mut text_seq: Vec<u32> = Vec::with_capacity(text_tokens.len() + 1);
        text_seq.extend_from_slice(text_tokens);
        text_seq.push(st.tts_eos_token_id);

        info!(
            "Text tokens for position 9+: {:?}, codec_seq: {:?}",
            text_seq,
            vec![st.codec_pad_id; text_seq.len()]
        );

        // All codec_pad for text tokens
        let codec_seq: Vec<u32> = vec![st.codec_pad_id; text_seq.len()];

        let text_seq_tensor = Tensor::new(text_seq.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let codec_seq_tensor = Tensor::new(codec_seq.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let text_seq_embed = model
            .get_text_embedding(&text_seq_tensor)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        let codec_seq_embed = model
            .get_codec_embedding(&codec_seq_tensor)
            .map_err(|e| TtsError::inference(format!("codec embed failed: {e}")))?;

        // Combine text + codec embeddings
        let text_combined = (&text_seq_embed + &codec_seq_embed)
            .map_err(|e| TtsError::inference(format!("embed add failed: {e}")))?;

        // ========== PART 4: Generation trigger ==========
        // Final position: tts_pad + codec_bos - this triggers audio generation
        let trigger_text = Tensor::new(&[st.tts_pad_token_id], &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let trigger_codec = Tensor::new(&[st.codec_bos_id], &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let trigger_text_embed = model
            .get_text_embedding(&trigger_text)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        let trigger_codec_embed = model
            .get_codec_embedding(&trigger_codec)
            .map_err(|e| TtsError::inference(format!("codec embed failed: {e}")))?;

        let trigger_combined = (&trigger_text_embed + &trigger_codec_embed)
            .map_err(|e| TtsError::inference(format!("embed add failed: {e}")))?;

        // ========== PART 5: Concatenate all parts ==========
        // [role_embed] + [codec_prefix_combined] + [text_combined] + [trigger_combined]
        let combined_embeds = Tensor::cat(
            &[
                role_embed,
                codec_prefix_combined,
                text_combined,
                trigger_combined,
            ],
            1,
        )
        .map_err(|e| TtsError::inference(format!("cat failed: {e}")))?;

        debug!(
            role_len = role_prefix.len(),
            codec_prefix_len = codec_prefix.len(),
            text_seq_len = text_seq.len(),
            trigger_len = 1,
            combined_shape = ?combined_embeds.dims(),
            "Combined embeddings built (non_streaming format)"
        );

        // Configure sampling - use dynamic sampling config
        let sc = self.dynamic_sampling();
        let sampling_config = SamplingConfig {
            temperature: sc.temperature,
            top_p: sc.top_p,
            top_k: sc.top_k,
            repetition_penalty: sc.repetition_penalty,
            seed: None,
        };

        // WORKAROUND: Calculate min_tokens based on text length to prevent premature EOS
        // TODO: Investigate root cause - model generates EOS too early for some texts
        // ~12 audio tokens/sec at 12Hz, estimate ~0.1s per text token
        let estimated_duration_s = (text_tokens.len() as f32 * 0.1).max(0.5);
        let min_tokens = (estimated_duration_s * 12.0) as usize;

        // ========== COMPUTE trailing_text_hidden ==========
        // In non_streaming_mode (which we use), ALL text tokens are already in prefill.
        // Python SDK (modeling_qwen3_tts.py:2227):
        //     trailing_text_hidden = tts_pad_embed
        //
        // This is just a single tts_pad embedding that gets used for ALL generation steps.
        // The text conditioning comes from the prefill, not from trailing_text_hidden.
        //
        // IMPORTANT: In non_streaming_mode, trailing_text_hidden is NOT the remaining text!
        // It's just tts_pad because all text is already encoded in the prefill.
        let tts_pad_tensor = Tensor::new(&[st.tts_pad_token_id], &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let tts_pad_embed = model
            .get_text_embedding(&tts_pad_tensor)
            .map_err(|e| TtsError::inference(format!("tts_pad embed failed: {e}")))?;

        info!(
            "non_streaming_mode: trailing_text_hidden = tts_pad_embed only, shape: {:?}",
            tts_pad_embed.dims()
        );

        let trailing_text_hidden = Some(tts_pad_embed);

        // Use new method with CodePredictor if available
        // This correctly sums all 16 codebook embeddings at each generation step
        if let Some(cp) = code_predictor {
            info!("Using generate_from_embeds_with_predictor (sum of all 16 codebook embeddings)");
            let (zeroth_tokens, all_frames, _hidden_states) = model
                .generate_from_embeds_with_predictor(
                    &combined_embeds,
                    st.tts_pad_token_id,
                    cp,
                    max_tokens,
                    sampling_config.clone(),
                    Some(st.codec_eos_id),
                    min_tokens,
                    trailing_text_hidden.as_ref(),
                )
                .map_err(|e| TtsError::inference(format!("generation failed: {e}")))?;

            debug!(
                zeroth_tokens = zeroth_tokens.len(),
                all_frames = all_frames.len(),
                "Generation complete with CodePredictor"
            );

            if zeroth_tokens.is_empty() {
                return Ok(zeroth_tokens);
            }

            // Convert all_frames to interleaved format for codec decoder
            // all_frames: Vec<Vec<u32>> where each inner Vec is [zeroth, r1, r2, ..., r15]
            let all_codes_flat: Vec<u32> = all_frames.into_iter().flatten().collect();

            debug!(
                total_codes = all_codes_flat.len(),
                "Multi-codebook generation complete (with predictor in loop)"
            );

            return Ok(all_codes_flat);
        }

        // Fallback: no CodePredictor - use old method
        info!("Using generate_from_embeds (zeroth codebook only)");
        let (zeroth_tokens, _hidden_states) = model
            .generate_from_embeds(
                &combined_embeds,
                st.tts_pad_token_id,
                max_tokens,
                sampling_config.clone(),
                Some(st.codec_eos_id),
                min_tokens,
            )
            .map_err(|e| TtsError::inference(format!("generation failed: {e}")))?;

        debug!(
            zeroth_tokens = zeroth_tokens.len(),
            "Zeroth codebook generation complete (no CodePredictor)"
        );

        Ok(zeroth_tokens)
    }

    /// Generate all 16 codebooks using CodePredictor.
    ///
    /// Returns `[16][seq_len]` array of tokens for all codebooks.
    /// If CodePredictor is not available, only zeroth codebook is filled,
    /// others are set to zero.
    fn generate_acoustic_multi_codebook(
        &self,
        model: &AcousticModel,
        code_predictor: Option<&CodePredictor>,
        text_tokens: &[u32],
        speaker: Option<&str>,
        lang: Lang,
        max_tokens: usize,
    ) -> TtsResult<Vec<Vec<u32>>> {
        use candle_core::Tensor;

        let st = &self.special_tokens;

        // Get speaker and language IDs
        let speaker_id = speaker.and_then(|s| st.speaker_ids.by_name(s));
        let lang_name = match lang {
            Lang::Ru => "russian",
            Lang::En => "english",
            Lang::Mixed => "english",
        };
        let lang_id = st.language_ids.by_name(lang_name);

        // ========== Qwen3-TTS CustomVoice non_streaming_mode prompt format ==========
        // (Same as generate_acoustic_with_speaker)

        // ========== PART 1: Role prefix - ONLY text_projection, no codec ==========
        let role_prefix: Vec<u32> = vec![
            st.im_start_token_id,
            st.assistant_token_id,
            st.newline_token_id,
        ];

        let role_prefix_tensor = Tensor::new(role_prefix.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let role_embed = model
            .get_text_embedding(&role_prefix_tensor)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        // ========== PART 2: Codec prefix with tts_pad/tts_bos ==========
        let mut codec_prefix_full: Vec<u32> = vec![st.codec_think_id, st.codec_think_bos_id];
        if let Some(lid) = lang_id {
            codec_prefix_full.push(lid);
        }
        codec_prefix_full.push(st.codec_think_eos_id);
        if let Some(sid) = speaker_id {
            codec_prefix_full.push(sid);
        }
        codec_prefix_full.push(st.codec_pad_id);
        codec_prefix_full.push(st.codec_bos_id);

        let codec_prefix: Vec<u32> = codec_prefix_full[..codec_prefix_full.len() - 1].to_vec();

        let mut text_for_codec: Vec<u32> = vec![st.tts_pad_token_id; codec_prefix.len() - 1];
        text_for_codec.push(st.tts_bos_token_id);

        let codec_prefix_tensor = Tensor::new(codec_prefix.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let text_for_codec_tensor = Tensor::new(text_for_codec.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let codec_prefix_embed = model
            .get_codec_embedding(&codec_prefix_tensor)
            .map_err(|e| TtsError::inference(format!("codec embed failed: {e}")))?;

        let text_for_codec_embed = model
            .get_text_embedding(&text_for_codec_tensor)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        let codec_prefix_combined = (&text_for_codec_embed + &codec_prefix_embed)
            .map_err(|e| TtsError::inference(format!("embed add failed: {e}")))?;

        // ========== PART 3: Text tokens with codec_pad ==========
        let mut text_seq: Vec<u32> = Vec::with_capacity(text_tokens.len() + 1);
        text_seq.extend_from_slice(text_tokens);
        text_seq.push(st.tts_eos_token_id);

        let codec_seq: Vec<u32> = vec![st.codec_pad_id; text_seq.len()];

        debug!(
            "Multi-codebook text tokens: {:?}, codec_seq: {:?}",
            text_seq, codec_seq
        );

        let text_seq_tensor = Tensor::new(text_seq.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let codec_seq_tensor = Tensor::new(codec_seq.as_slice(), &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let text_seq_embed = model
            .get_text_embedding(&text_seq_tensor)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        let codec_seq_embed = model
            .get_codec_embedding(&codec_seq_tensor)
            .map_err(|e| TtsError::inference(format!("codec embed failed: {e}")))?;

        let text_combined = (&text_seq_embed + &codec_seq_embed)
            .map_err(|e| TtsError::inference(format!("embed add failed: {e}")))?;

        // ========== PART 4: Generation trigger ==========
        let trigger_text = Tensor::new(&[st.tts_pad_token_id], &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let trigger_codec = Tensor::new(&[st.codec_bos_id], &self.device)
            .map_err(|e| TtsError::inference(format!("tensor creation failed: {e}")))?
            .unsqueeze(0)
            .map_err(|e| TtsError::inference(format!("unsqueeze failed: {e}")))?;

        let trigger_text_embed = model
            .get_text_embedding(&trigger_text)
            .map_err(|e| TtsError::inference(format!("text embed failed: {e}")))?;

        let trigger_codec_embed = model
            .get_codec_embedding(&trigger_codec)
            .map_err(|e| TtsError::inference(format!("codec embed failed: {e}")))?;

        let trigger_combined = (&trigger_text_embed + &trigger_codec_embed)
            .map_err(|e| TtsError::inference(format!("embed add failed: {e}")))?;

        // ========== PART 5: Concatenate all parts ==========
        let combined_embeds = Tensor::cat(
            &[
                role_embed,
                codec_prefix_combined,
                text_combined,
                trigger_combined,
            ],
            1,
        )
        .map_err(|e| TtsError::inference(format!("cat failed: {e}")))?;

        // Configure sampling - use dynamic sampling config
        let sc = self.dynamic_sampling();
        let sampling_config = SamplingConfig {
            temperature: sc.temperature,
            top_p: sc.top_p,
            top_k: sc.top_k,
            repetition_penalty: sc.repetition_penalty,
            seed: None,
        };

        // WORKAROUND: Calculate min_tokens based on text length to prevent premature EOS
        // TODO: Investigate root cause - model generates EOS too early for some texts
        // ~12 audio tokens/sec at 12Hz, estimate ~0.1s per text token
        let estimated_duration_s = (text_tokens.len() as f32 * 0.1).max(0.5);
        let min_tokens = (estimated_duration_s * 12.0) as usize;

        // If no CodePredictor, generate only zeroth codebook
        let Some(cp) = code_predictor else {
            let (zeroth_tokens, _hidden_states) = model
                .generate_from_embeds(
                    &combined_embeds,
                    st.tts_pad_token_id,
                    max_tokens,
                    sampling_config.clone(),
                    Some(st.codec_eos_id),
                    min_tokens,
                )
                .map_err(|e| TtsError::inference(format!("generation failed: {e}")))?;

            let zeroth_filtered: Vec<u32> = zeroth_tokens
                .iter()
                .filter(|&&t| t < 2048)
                .copied()
                .collect();

            if zeroth_filtered.is_empty() {
                return Err(TtsError::inference(
                    "no valid audio tokens generated".to_string(),
                ));
            }

            let seq_len = zeroth_filtered.len();
            let mut result = Vec::with_capacity(16);
            result.push(zeroth_filtered);
            for _ in 1..16 {
                result.push(vec![0u32; seq_len]);
            }
            return Ok(result);
        };

        // Use generate_from_embeds_with_predictor which correctly sums all 16 codebook embeddings
        // at each generation step (matching Python SDK behavior)
        info!("Using generate_from_embeds_with_predictor for multi-codebook generation");

        // In non_streaming_mode (which we use), the full text is already in the prefill embeddings.
        // Python SDK sets trailing_text_hidden = tts_pad_embed (just pad, no text content).
        // This is different from streaming mode where trailing_text_hidden contains text[1:] + eos.
        //
        // IMPORTANT: We must NOT include text in trailing_text_hidden, otherwise text is processed twice!
        // Just pass None and let the model use tts_pad_embed internally.
        let trailing_text_hidden: Option<Tensor> = None;
        info!("Non-streaming mode: trailing_text_hidden = None (text already in prefill)");

        let (_zeroth_tokens, all_frames, _hidden_states) = model
            .generate_from_embeds_with_predictor(
                &combined_embeds,
                st.tts_pad_token_id,
                cp,
                max_tokens,
                sampling_config.clone(),
                Some(st.codec_eos_id),
                min_tokens,
                trailing_text_hidden.as_ref(),
            )
            .map_err(|e| TtsError::inference(format!("generation failed: {e}")))?;

        if all_frames.is_empty() {
            return Err(TtsError::inference(
                "no valid audio tokens generated".to_string(),
            ));
        }

        // Convert all_frames from Vec<[zeroth, r1..r15]> to Vec<Vec<u32>> by codebook
        // all_frames: Vec<Vec<u32>> where each inner Vec is [zeroth, r1, r2, ..., r15] (16 elements)
        let seq_len = all_frames.len();
        let num_codebooks = 16;
        let mut result: Vec<Vec<u32>> = (0..num_codebooks)
            .map(|_| Vec::with_capacity(seq_len))
            .collect();

        for frame in all_frames.iter() {
            for (cb_idx, &token) in frame.iter().enumerate() {
                if cb_idx < num_codebooks {
                    // Filter special tokens (>= 2048) for each codebook
                    let filtered_token = if token < 2048 { token } else { 0 };
                    result[cb_idx].push(filtered_token);
                }
            }
        }

        info!(
            "Multi-codebook generation complete: {} codebooks x {} tokens",
            result.len(),
            result[0].len()
        );

        // Debug: print first few tokens of each codebook
        debug!("Generated codec tokens (first 10 per codebook):");
        for (i, cb) in result.iter().enumerate() {
            let preview: Vec<_> = cb.iter().take(10).collect();
            debug!("  Codebook {}: {:?}", i, preview);
        }

        Ok(result)
    }

    /// Generate acoustic tokens from text tokens with optional speaker.
    ///
    /// Uses real acoustic model if available, otherwise falls back to mock.
    /// If speaker is provided, uses CustomVoice prompt format.
    pub fn generate_acoustic_with_options(
        &self,
        text_tokens: &[u32],
        speaker: Option<&str>,
        lang: Lang,
        max_tokens: usize,
    ) -> TtsResult<Vec<u32>> {
        if text_tokens.is_empty() {
            return Err(TtsError::invalid_input("empty text tokens"));
        }

        match &self.acoustic {
            AcousticBackend::Neural {
                model,
                code_predictor,
            } => {
                // Use CustomVoice format if:
                // 1. Speaker is explicitly provided, OR
                // 2. We have a default speaker configured, OR
                // 3. The model is a CustomVoice model (even without speaker, needs proper prompt format)
                let use_speaker_format = speaker.is_some()
                    || self.config.default_speaker.is_some()
                    || self.config.is_custom_voice;

                let actual_speaker = speaker.or(self.config.default_speaker.as_deref());

                if use_speaker_format {
                    info!(
                        "Using CustomVoice format: speaker={:?}, is_custom_voice={}",
                        actual_speaker, self.config.is_custom_voice
                    );
                    self.generate_acoustic_with_speaker(
                        model,
                        code_predictor.as_deref(),
                        text_tokens,
                        actual_speaker,
                        lang,
                        max_tokens,
                    )
                } else {
                    info!("Using simple format (non-CustomVoice model)");
                    self.generate_acoustic_neural(
                        model,
                        code_predictor.as_deref(),
                        text_tokens,
                        max_tokens,
                    )
                }
            }
            AcousticBackend::Mock => self.generate_acoustic_mock(text_tokens, max_tokens),
        }
    }

    /// Generate mock acoustic tokens (for testing without model weights).
    fn generate_acoustic_mock(
        &self,
        text_tokens: &[u32],
        max_tokens: usize,
    ) -> TtsResult<Vec<u32>> {
        // Mock: generate acoustic tokens based on input
        // Tokens must be < 2048 (codebook size for Qwen3-TTS)
        const CODEBOOK_SIZE: u32 = 2048;
        const NUM_CODEBOOKS: usize = 16;

        // Ensure we generate at least NUM_CODEBOOKS tokens (one full frame)
        let num_tokens = ((text_tokens.len() * 2).max(NUM_CODEBOOKS)).min(max_tokens);
        // Round down to multiple of NUM_CODEBOOKS
        let num_tokens = (num_tokens / NUM_CODEBOOKS) * NUM_CODEBOOKS;
        let num_tokens = num_tokens.max(NUM_CODEBOOKS);

        let acoustic_tokens: Vec<u32> = text_tokens
            .iter()
            .cycle()
            .take(num_tokens)
            .map(|&t| (t * 7 + 13) % CODEBOOK_SIZE)
            .collect();

        debug!(
            input_tokens = text_tokens.len(),
            output_tokens = acoustic_tokens.len(),
            "Generated acoustic tokens (mock)"
        );

        Ok(acoustic_tokens)
    }

    /// Decode acoustic tokens to audio.
    pub fn decode_audio(&self, tokens: &[u32]) -> TtsResult<AudioChunk> {
        self.codec.decode(tokens)
    }

    /// Full synthesis: text → audio.
    #[instrument(skip(self), fields(text_len = text.len()))]
    pub fn synthesize(&self, text: &str, lang: Option<Lang>) -> TtsResult<AudioChunk> {
        self.synthesize_with_speaker(text, lang, None)
    }

    /// Full synthesis with speaker: text → audio.
    ///
    /// # Arguments
    /// * `text` - Text to synthesize
    /// * `lang` - Language (optional, defaults to pipeline default)
    /// * `speaker` - Speaker name for CustomVoice models (e.g., "vivian", "ryan")
    #[instrument(skip(self), fields(text_len = text.len(), speaker))]
    pub fn synthesize_with_speaker(
        &self,
        text: &str,
        lang: Option<Lang>,
        speaker: Option<&str>,
    ) -> TtsResult<AudioChunk> {
        let mut profiler = Profiler::default();
        let lang = lang.unwrap_or(self.config.default_lang);

        // 1. Normalize
        let normalized = {
            let _p = profiler.section("normalization");
            let normalized = self.normalize(text, Some(lang))?;
            debug!(normalized = %normalized.text, "Text normalized");
            normalized
        };

        // 2. Tokenize
        let text_tokens = {
            let _p = profiler.section("tokenization");
            let tokens = self.tokenize(&normalized)?;
            debug!(num_tokens = tokens.len(), "Text tokenized");
            tokens
        };

        // 3. Generate acoustic tokens with speaker
        let acoustic_tokens = {
            let _p = profiler.section("acoustic_generation");
            let tokens = self.generate_acoustic_with_options(
                &text_tokens,
                speaker,
                lang,
                self.config.max_seq_len,
            )?;
            debug!(num_acoustic = tokens.len(), "Acoustic tokens generated");
            tokens
        };

        // 4. acoustic_tokens is in interleaved format: [c0_f0, c1_f0, ..., c15_f0, c0_f1, ...]
        // Convert to multi-codebook format: Vec<Vec<u32>> where each inner Vec is one codebook
        const NUM_CODEBOOKS: usize = 16;
        let num_frames = acoustic_tokens.len() / NUM_CODEBOOKS;

        if num_frames == 0 {
            return Err(TtsError::inference("no audio frames generated".to_string()));
        }

        // Reshape interleaved to [num_codebooks][num_frames]
        let multi_tokens = {
            let _p = profiler.section("token_reshape");
            let mut tokens: Vec<Vec<u32>> = (0..NUM_CODEBOOKS)
                .map(|_| Vec::with_capacity(num_frames))
                .collect();
            for frame_idx in 0..num_frames {
                for cb_idx in 0..NUM_CODEBOOKS {
                    let token = acoustic_tokens[frame_idx * NUM_CODEBOOKS + cb_idx];
                    // Clamp tokens to valid range (0-2047)
                    let clamped = if token >= 2048 { 0 } else { token };
                    tokens[cb_idx].push(clamped);
                }
            }
            debug!(
                num_frames = num_frames,
                codebooks = NUM_CODEBOOKS,
                "Converted interleaved to multi-codebook format"
            );
            tokens
        };

        // 5. Decode using multi-codebook decoder
        let audio = {
            let _p = profiler.section("codec_decode");
            self.codec.decode_multi(&multi_tokens)?
        };

        // 6. Apply post-processing to smooth frame boundary discontinuities
        let audio = {
            let _p = profiler.section("post_process");
            let mut pcm: Vec<f32> = audio.pcm.to_vec();
            smooth_frame_boundaries_default(&mut pcm);
            smooth_silence_transitions_default(&mut pcm, audio.sample_rate);
            let audio = AudioChunk::new(pcm, audio.sample_rate, audio.start_ms, audio.end_ms);
            debug!(
                samples = audio.num_samples(),
                duration_ms = audio.duration_ms(),
                "Audio decoded"
            );
            audio
        };

        // Print profiling summary
        profiler.summary();

        Ok(audio)
    }

    /// Full synthesis with multi-codebook decoding (higher quality).
    ///
    /// Uses CodePredictor to generate all 16 codebooks for better audio quality.
    /// Falls back to zeroth codebook only if CodePredictor is not available.
    #[instrument(skip(self), fields(text_len = text.len(), speaker))]
    pub fn synthesize_with_multi_codebook(
        &self,
        text: &str,
        lang: Option<Lang>,
        speaker: Option<&str>,
    ) -> TtsResult<AudioChunk> {
        let mut profiler = Profiler::default();
        let lang = lang.unwrap_or(self.config.default_lang);

        // 1. Normalize
        let normalized = {
            let _p = profiler.section("normalization");
            let normalized = self.normalize(text, Some(lang))?;
            debug!(normalized = %normalized.text, "Text normalized");
            normalized
        };

        // 2. Tokenize
        let text_tokens = {
            let _p = profiler.section("tokenization");
            let tokens = self.tokenize(&normalized)?;
            debug!(num_tokens = tokens.len(), "Text tokenized");
            tokens
        };

        // 3. Generate multi-codebook acoustic tokens
        let multi_tokens = {
            let _p = profiler.section("acoustic_generation");
            match &self.acoustic {
                AcousticBackend::Neural {
                    model,
                    code_predictor,
                } => {
                    let actual_speaker = speaker.or(self.config.default_speaker.as_deref());
                    self.generate_acoustic_multi_codebook(
                        model,
                        code_predictor.as_deref(),
                        &text_tokens,
                        actual_speaker,
                        lang,
                        self.config.max_seq_len,
                    )?
                }
                AcousticBackend::Mock => {
                    // Mock: generate single codebook and pad
                    let tokens =
                        self.generate_acoustic_mock(&text_tokens, self.config.max_seq_len)?;
                    let seq_len = tokens.len();
                    let mut result = Vec::with_capacity(16);
                    result.push(tokens);
                    for _ in 1..16 {
                        result.push(vec![0u32; seq_len]);
                    }
                    result
                }
            }
        };

        debug!(
            codebooks = multi_tokens.len(),
            seq_len = multi_tokens.first().map(|v| v.len()).unwrap_or(0),
            "Multi-codebook tokens generated"
        );

        // 4. Decode using multi-codebook decoder
        let audio = {
            let _p = profiler.section("codec_decode");
            self.codec.decode_multi(&multi_tokens)?
        };

        // 5. Apply post-processing to smooth frame boundary discontinuities
        let audio = {
            let _p = profiler.section("post_process");
            let mut pcm: Vec<f32> = audio.pcm.to_vec();
            smooth_frame_boundaries_default(&mut pcm);
            smooth_silence_transitions_default(&mut pcm, audio.sample_rate);
            let audio = AudioChunk::new(pcm, audio.sample_rate, audio.start_ms, audio.end_ms);

            debug!(
                samples = audio.num_samples(),
                duration_ms = audio.duration_ms(),
                "Audio decoded (multi-codebook)"
            );

            audio
        };

        profiler.summary();

        Ok(audio)
    }

    /// Synthesize from a SynthesisRequest.
    pub fn synthesize_request(&self, request: &SynthesisRequest) -> TtsResult<AudioChunk> {
        self.synthesize(&request.text, Some(request.lang))
    }

    /// Synthesize from a SynthesisRequest with speaker.
    pub fn synthesize_request_with_speaker(
        &self,
        request: &SynthesisRequest,
        speaker: Option<&str>,
    ) -> TtsResult<AudioChunk> {
        self.synthesize_with_speaker(&request.text, Some(request.lang), speaker)
    }

    /// Get list of available speakers for CustomVoice models.
    pub fn available_speakers(&self) -> &'static [&'static str] {
        text_tokenizer::SpeakerIds::available_speakers()
    }

    /// Create a streaming session for incremental synthesis.
    pub fn streaming_session(&self) -> TtsResult<StreamingSession<'_>> {
        StreamingSession::new(self)
    }
}

/// A streaming synthesis session for incremental audio generation.
pub struct StreamingSession<'a> {
    pipeline: &'a TtsPipeline,
    decoder: StreamingDecoder,
    text_tokens: Vec<u32>,
    generated_acoustic: Vec<u32>,
    position: usize,
    finished: bool,
}

impl<'a> StreamingSession<'a> {
    /// Create a new streaming session.
    fn new(pipeline: &'a TtsPipeline) -> TtsResult<Self> {
        let decoder = StreamingDecoder::new(Codec12Hz::new_mock(), pipeline.config.crossfade_ms);

        Ok(Self {
            pipeline,
            decoder,
            text_tokens: Vec::new(),
            generated_acoustic: Vec::new(),
            position: 0,
            finished: false,
        })
    }

    /// Set the text to synthesize.
    #[instrument(skip(self), fields(text_len = text.len()))]
    pub fn set_text(&mut self, text: &str, lang: Option<Lang>) -> TtsResult<()> {
        // Normalize and tokenize
        let normalized = self.pipeline.normalize(text, lang)?;
        self.text_tokens = self.pipeline.tokenize(&normalized)?;

        // Pre-generate all acoustic tokens for streaming
        self.generated_acoustic = self
            .pipeline
            .generate_acoustic(&self.text_tokens, self.pipeline.config.max_seq_len)?;

        debug!(
            text_tokens = self.text_tokens.len(),
            acoustic_tokens = self.generated_acoustic.len(),
            "Streaming session initialized"
        );

        self.position = 0;
        self.finished = false;

        Ok(())
    }

    /// Generate the next audio chunk.
    pub fn next_chunk(&mut self) -> TtsResult<Option<AudioChunk>> {
        if self.finished {
            return Ok(None);
        }

        if self.generated_acoustic.is_empty() {
            return Err(TtsError::invalid_input("call set_text() first"));
        }

        let chunk_tokens = self.pipeline.config.chunk_tokens;
        let end_pos = (self.position + chunk_tokens).min(self.generated_acoustic.len());

        if self.position >= end_pos {
            // No more tokens, flush the decoder
            self.finished = true;
            return match self.decoder.flush() {
                Ok(chunk) => Ok(Some(chunk)),
                Err(_) => Ok(None),
            };
        }

        let acoustic_chunk = &self.generated_acoustic[self.position..end_pos];
        self.position = end_pos;

        // Decode to audio with crossfade
        let audio = self.decoder.process(acoustic_chunk)?;

        debug!(
            position = self.position,
            total = self.generated_acoustic.len(),
            samples = audio.num_samples(),
            "Generated streaming chunk"
        );

        // Check if we've processed all tokens
        if self.position >= self.generated_acoustic.len() {
            self.finished = true;
        }

        Ok(Some(audio))
    }

    /// Check if all tokens have been processed.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Get total acoustic tokens generated.
    pub fn total_acoustic_tokens(&self) -> usize {
        self.generated_acoustic.len()
    }

    /// Get current position in token stream.
    pub fn current_position(&self) -> usize {
        self.position
    }

    /// Get total audio samples produced so far.
    pub fn total_samples(&self) -> usize {
        self.decoder.total_samples()
    }

    /// Reset the session for reuse.
    pub fn reset(&mut self) {
        self.decoder.reset();
        self.text_tokens.clear();
        self.generated_acoustic.clear();
        self.position = 0;
        self.finished = false;
    }
}

impl std::fmt::Debug for StreamingSession<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingSession")
            .field("text_tokens", &self.text_tokens.len())
            .field("generated_acoustic", &self.generated_acoustic.len())
            .field("position", &self.position)
            .field("finished", &self.finished)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_config_default() {
        let config = PipelineConfig::default();
        assert_eq!(config.backend, PipelineBackend::Mock);
        assert_eq!(config.default_lang, Lang::Ru);
    }

    #[test]
    fn test_pipeline_mock_creation() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        assert_eq!(pipeline.config().backend, PipelineBackend::Mock);
    }

    #[test]
    fn test_pipeline_normalize() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let normalized = pipeline.normalize("Привет мир", Some(Lang::Ru)).unwrap();
        assert!(!normalized.text.is_empty());
    }

    #[test]
    fn test_pipeline_tokenize() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let normalized = pipeline.normalize("Hello world", Some(Lang::En)).unwrap();
        let tokens = pipeline.tokenize(&normalized).unwrap();
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_pipeline_generate_acoustic() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let text_tokens = vec![1, 2, 3, 4, 5];
        let acoustic = pipeline.generate_acoustic(&text_tokens, 100).unwrap();

        assert!(!acoustic.is_empty());
        assert!(acoustic.len() <= 100);
    }

    #[test]
    fn test_pipeline_full_synthesis() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let audio = pipeline.synthesize("Тест синтеза", Some(Lang::Ru)).unwrap();

        assert!(audio.num_samples() > 0);
        assert_eq!(audio.sample_rate, 24000);
    }

    #[test]
    fn test_pipeline_synthesis_request() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let request = SynthesisRequest::new("Test synthesis").with_lang(Lang::En);

        let audio = pipeline.synthesize_request(&request).unwrap();
        assert!(audio.num_samples() > 0);
    }

    #[test]
    fn test_streaming_session_creation() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let session = pipeline.streaming_session();
        assert!(session.is_ok());
    }

    #[test]
    fn test_streaming_session_set_text() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let mut session = pipeline.streaming_session().unwrap();

        let result = session.set_text("Привет", Some(Lang::Ru));
        assert!(result.is_ok());
        assert!(session.total_acoustic_tokens() > 0);
    }

    #[test]
    fn test_streaming_session_next_chunk() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let mut session = pipeline.streaming_session().unwrap();

        session.set_text("Привет мир", Some(Lang::Ru)).unwrap();

        // Get first chunk
        let chunk = session.next_chunk().unwrap();
        assert!(chunk.is_some());

        let audio = chunk.unwrap();
        assert!(audio.num_samples() > 0);
    }

    #[test]
    fn test_streaming_session_full_iteration() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let mut session = pipeline.streaming_session().unwrap();

        session.set_text("Test", Some(Lang::En)).unwrap();

        let mut chunks = Vec::new();
        while let Some(chunk) = session.next_chunk().unwrap() {
            chunks.push(chunk);
            if session.is_finished() {
                break;
            }
        }

        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_streaming_session_reset() {
        let pipeline = TtsPipeline::new_mock().unwrap();
        let mut session = pipeline.streaming_session().unwrap();

        session.set_text("Test", Some(Lang::En)).unwrap();
        session.next_chunk().unwrap();

        session.reset();
        assert_eq!(session.total_acoustic_tokens(), 0);
        assert_eq!(session.total_samples(), 0);
        assert!(!session.is_finished());
    }
}
