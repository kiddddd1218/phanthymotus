#pragma once

#include "qwen3asr_win_export.h"

#include "mel_spectrogram.h"
#include "audio_encoder.h"
#include "text_decoder.h"

#include <string>
#include <vector>
#include <functional>

namespace qwen3_asr {

// Transcription parameters
struct transcribe_params {
    // Maximum number of tokens to generate
    int32_t max_tokens = 1024;
    
    // Language code (optional, for prompting)
    std::string language = "";
    
    // Number of threads for mel computation
    int32_t n_threads = 4;
    
    // Print progress during transcription
    bool print_progress = false;
    
    // Print timing information
    bool print_timing = true;

    // Optional pre-tokenized context tokens placed inside <|im_start|>system\n...<|im_end|>\n
    std::vector<int32_t> context_tokens;

    // Optional native 8-lang LID masking on step 1 after token 11528 ('language')
    std::vector<int32_t> restrict_lang_tokens;
    int32_t en_token_id = 6364;
    float en_scale = 1.0f;
    float en_min_p2 = 0.15f;

    // Optional forced language token ID (appends language <id> <asr_text> to prompt)
    int32_t force_lang_token = 0;

    // Optional repetition penalty (> 1.0 penalizes repeated generated tokens) and RMS silence gate
    float repetition_penalty = 1.0f;
    float silence_rms_threshold = 0.0f;

    // Optional logprob-gated top-2 LID rescue (reuses encoded audio features, 0 extra encoder cost)
    float lid_rescue_p1_max = 0.0f;   // e.g. 0.80f to enable
    float lid_rescue_p2_min = 0.08f;
    float lid_rescue_margin = 0.05f;

    // Optional beam search (num_beams > 1; beam_skip_thai keeps greedy for Thai UTF-8 BPE)
    int32_t num_beams = 1;
    float length_penalty = 1.0f;
    bool beam_skip_thai = true;
};

// Transcription result
struct transcribe_result {
    std::string text;
    std::string language;
    std::vector<int32_t> tokens;
    bool success = false;
    bool loop_detected = false;
    bool lid_rescued = false;
    float avg_logprob = 0.0f;
    float lid_p1 = 0.0f;
    float lid_p2 = 0.0f;
    std::string error_msg;
    
    // Timing info (in milliseconds)
    int64_t t_load_ms = 0;
    int64_t t_mel_ms = 0;
    int64_t t_encode_ms = 0;
    int64_t t_decode_ms = 0;
    int64_t t_total_ms = 0;
};

// Progress callback type
using progress_callback_t = std::function<void(int tokens_generated, int max_tokens)>;

// Main ASR class that orchestrates the full pipeline
class Qwen3ASR {
public:
    Qwen3ASR();
    ~Qwen3ASR();
    
    // Load model from GGUF file
    // Returns true on success, false on failure (check get_error())
    bool load_model(const std::string & model_path);
    
    // Transcribe audio file (WAV format, 16kHz mono)
    // Returns transcription result
    transcribe_result transcribe(const std::string & audio_path, 
                                  const transcribe_params & params = transcribe_params());
    
    // Transcribe raw audio samples
    // samples: audio samples normalized to [-1, 1]
    // n_samples: number of samples
    transcribe_result transcribe(const float * samples, int n_samples,
                                  const transcribe_params & params = transcribe_params());
    
    // Set progress callback
    void set_progress_callback(progress_callback_t callback);
    
    // Get error message
    const std::string & get_error() const { return error_msg_; }
    
    // Check if model is loaded
    bool is_loaded() const { return model_loaded_; }

    // Check if GPU backend is active
    bool using_gpu() const { return backends_.gpu != nullptr; }
    
    // Get model config
    const text_decoder_config & get_config() const { return decoder_.get_config(); }
    
private:
    // Internal transcription implementation
    transcribe_result transcribe_internal(const float * samples, int n_samples,
                                           const transcribe_params & params);
    
    // Build input token sequence for audio
    std::vector<int32_t> build_input_tokens(int32_t n_audio_frames,
                                             const transcribe_params & params);
    
    // Greedy decoding loop
    struct decode_stats {
        bool loop_detected = false;
        float avg_logprob = 0.0f;
        int32_t n_text_tokens = 0;
        int32_t lid_tid1 = 0;
        int32_t lid_tid2 = 0;
        float lid_p1 = 0.0f;
        float lid_p2 = 0.0f;
    };
    bool decode_greedy(const std::vector<int32_t> & input_tokens,
                       const std::vector<float> & audio_features,
                       int32_t n_audio_frames,
                       const transcribe_params & params,
                       std::vector<int32_t> & output_tokens,
                       decode_stats & stats);

    bool decode_beam_suffix(int32_t n_prefix,
                            const std::vector<float> & init_logits,
                            const std::vector<int32_t> & prefix_out,
                            const transcribe_params & params,
                            std::vector<int32_t> & output_tokens,
                            decode_stats & stats);
    
    // Sample next token (greedy: argmax)
    int32_t sample_greedy(const float * logits, int32_t vocab_size);

    // Shared RAII backend holder — declared BEFORE encoder_/decoder_ so it outlives their weights/KV cache
    struct SharedBackends {
        ggml_backend_t cpu = nullptr;
        ggml_backend_t gpu = nullptr;
        ggml_backend_sched_t sched = nullptr;
        void reset();
        ~SharedBackends() { reset(); }
    };
    SharedBackends backends_;

    // Components
    AudioEncoder encoder_;
    TextDecoder decoder_;
    MelFilters mel_filters_;
    
    // State
    bool model_loaded_ = false;
    std::string error_msg_;
    progress_callback_t progress_callback_;
};

bool load_audio_file(const std::string & path, std::vector<float> & samples, int & sample_rate);

} // namespace qwen3_asr
