#include "qwen3_asr.h"
#include "timing.h"

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <ggml-impl.h>

namespace qwen3_asr {

static int64_t get_time_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Qwen3ASR::SharedBackends::reset() {
    if (sched) { ggml_backend_sched_free(sched); sched = nullptr; }
    if (gpu)   { ggml_backend_free(gpu);         gpu   = nullptr; }
    if (cpu)   { ggml_backend_free(cpu);         cpu   = nullptr; }
}

Qwen3ASR::Qwen3ASR() = default;
Qwen3ASR::~Qwen3ASR() = default;

bool Qwen3ASR::load_model(const std::string & model_path) {
    int64_t t_start = get_time_ms();

    backends_.reset();
    backends_.cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backends_.cpu) {
        error_msg_ = "Failed to initialize shared CPU backend";
        return false;
    }
    backends_.gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);

    std::vector<ggml_backend_t> be_list;
    std::vector<ggml_backend_buffer_type_t> buft_list;
    if (backends_.gpu) {
        be_list.push_back(backends_.gpu);
        buft_list.push_back(ggml_backend_get_default_buffer_type(backends_.gpu));
    }
    be_list.push_back(backends_.cpu);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(backends_.cpu);
    if (backends_.gpu) {
        ggml_backend_dev_t gpu_dev = ggml_backend_get_device(backends_.gpu);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
        if (host_buft) cpu_buft = host_buft;
    }
    buft_list.push_back(cpu_buft);
    backends_.sched = ggml_backend_sched_new(be_list.data(), buft_list.data(), be_list.size(), 8192, false, true);
    if (!backends_.sched) {
        error_msg_ = "Failed to create shared backend scheduler";
        return false;
    }

    if (!encoder_.load_model(model_path, backends_.cpu, backends_.gpu, backends_.sched)) {
        error_msg_ = "Failed to load audio encoder: " + encoder_.get_error();
        return false;
    }

    if (!decoder_.load_model(model_path, backends_.cpu, backends_.gpu, backends_.sched)) {
        error_msg_ = "Failed to load text decoder: " + decoder_.get_error();
        return false;
    }

    generate_mel_filters(mel_filters_, QWEN_N_MELS, QWEN_N_FFT, QWEN_SAMPLE_RATE);

    model_loaded_ = true;
    int64_t t_end = get_time_ms();

    GGML_LOG_INFO("%s: Qwen3ASR loaded in %lld ms\n", __func__, (long long)(t_end - t_start));
    return true;
}

transcribe_result Qwen3ASR::transcribe(const std::string & audio_path,
                                        const transcribe_params & params) {
    transcribe_result result;
    
    if (!model_loaded_) {
        result.error_msg = "Model not loaded";
        return result;
    }
    
    std::vector<float> samples;
    int sample_rate;
    
    if (!load_wav(audio_path, samples, sample_rate)) {
        result.error_msg = "Failed to load audio file: " + audio_path;
        return result;
    }
    
    if (sample_rate != QWEN_SAMPLE_RATE) {
        result.error_msg = "Audio must be 16kHz, got " + std::to_string(sample_rate) + " Hz";
        return result;
    }
    
    return transcribe_internal(samples.data(), samples.size(), params);
}

transcribe_result Qwen3ASR::transcribe(const float * samples, int n_samples,
                                        const transcribe_params & params) {
    transcribe_result result;
    
    if (!model_loaded_) {
        result.error_msg = "Model not loaded";
        return result;
    }
    
    return transcribe_internal(samples, n_samples, params);
}

transcribe_result Qwen3ASR::transcribe_internal(const float * samples, int n_samples,
                                                 const transcribe_params & params) {
    transcribe_result result;
    int64_t t_total_start = get_time_ms();

    encoder_.set_n_threads(params.n_threads);
    decoder_.set_n_threads(params.n_threads);

    double audio_rms = 0.0;
    if (n_samples > 0) {
        double sum_sq = 0.0;
        for (int i = 0; i < n_samples; ++i) sum_sq += double(samples[i]) * double(samples[i]);
        audio_rms = std::sqrt(sum_sq / double(n_samples));
        if (params.silence_rms_threshold > 0.0f && audio_rms < params.silence_rms_threshold) {
            result.success = true;
            result.t_total_ms = get_time_ms() - t_total_start;
            return result;
        }
    }

    transcribe_params eff_params = params;
    // Allow native 'None' (2240) only on quiet/silent clips (RMS < 0.003, ~-50 dBFS)
    // so clearly audible speech can never be dropped by quantization jitter while
    // silence and low-level noise still emit empty output cleanly.
    if (audio_rms >= 0.003 && eff_params.restrict_lang_tokens.size() > 1) {
        eff_params.restrict_lang_tokens.erase(
            std::remove(eff_params.restrict_lang_tokens.begin(),
                        eff_params.restrict_lang_tokens.end(), 2240),
            eff_params.restrict_lang_tokens.end());
    }
    
    int64_t t_mel_start = get_time_ms();
    MelSpectrogram mel;
    {
        QWEN3_TIMER("mel_spectrogram");
        if (!log_mel_spectrogram(samples, n_samples, mel_filters_, mel, params.n_threads)) {
            result.error_msg = "Failed to compute mel spectrogram";
            return result;
        }
    }
    result.t_mel_ms = get_time_ms() - t_mel_start;
    
    if (params.print_progress) {
        GGML_LOG_INFO("%s: Mel spectrogram: [%d, %d]\n", __func__, mel.n_mel, mel.n_len);
    }
    
    int64_t t_encode_start = get_time_ms();
    std::vector<float> audio_features;
    {
        QWEN3_TIMER("audio_encoding");
        if (!encoder_.encode(mel.data.data(), mel.n_mel, mel.n_len, audio_features)) {
            result.error_msg = "Failed to encode audio: " + encoder_.get_error();
            return result;
        }
    }
    result.t_encode_ms = get_time_ms() - t_encode_start;
    
    const auto & text_hparams = encoder_.get_text_hparams();
    int32_t n_audio_frames = audio_features.size() / text_hparams.hidden_size;
    
    if (params.print_progress) {
        GGML_LOG_INFO("%s: Audio features: [%d, %d]\n", __func__, n_audio_frames, text_hparams.hidden_size);
    }
    
    std::vector<int32_t> input_tokens = build_input_tokens(n_audio_frames, params);
    
    if (params.print_progress) {
        GGML_LOG_INFO("%s: Input tokens: %zu\n", __func__, input_tokens.size());
    }
    
    int64_t t_decode_start = get_time_ms();
    std::vector<int32_t> output_tokens;
    decode_stats st;
    if (!decode_greedy(input_tokens, audio_features, n_audio_frames, eff_params, output_tokens, st)) {
        result.error_msg = "Decoding failed: " + error_msg_;
        return result;
    }

    int32_t effective_force_lang = params.force_lang_token;
    if (params.force_lang_token <= 0 && params.lid_rescue_p1_max > 0.0f &&
        st.n_text_tokens >= 6 &&
        st.lid_tid1 > 0 && st.lid_tid1 != 2240 && st.lid_tid2 > 0 && st.lid_tid2 != 2240 &&
        st.lid_p1 < params.lid_rescue_p1_max && st.lid_p2 >= params.lid_rescue_p2_min) {
        transcribe_params p2 = params;
        p2.force_lang_token = st.lid_tid2;
        p2.lid_rescue_p1_max = 0.0f;
        std::vector<int32_t> in2 = build_input_tokens(n_audio_frames, p2);
        std::vector<int32_t> out2;
        decode_stats st2;
        if (decode_greedy(in2, audio_features, n_audio_frames, p2, out2, st2)) {
            int32_t min_toks = std::max<int32_t>(2, st.n_text_tokens / 2);
            if (!st2.loop_detected && st2.n_text_tokens >= min_toks &&
                (st.loop_detected || st2.avg_logprob > st.avg_logprob + params.lid_rescue_margin)) {
                output_tokens = std::move(out2);
                effective_force_lang = st.lid_tid2;
                st.loop_detected = st2.loop_detected;
                st.avg_logprob = st2.avg_logprob;
                result.lid_rescued = true;
            }
        }
    }
    result.loop_detected = st.loop_detected;
    result.avg_logprob = st.avg_logprob;
    result.lid_p1 = st.lid_p1;
    result.lid_p2 = st.lid_p2;
    result.t_decode_ms = get_time_ms() - t_decode_start;
    
    result.tokens = output_tokens;
    if (effective_force_lang > 0) {
        result.language = decoder_.decode_token(effective_force_lang);
        result.text = decoder_.decode_tokens(output_tokens);
    } else {
        size_t text_start = 0;
        for (size_t i = 0; i < output_tokens.size() && i < 6; ++i) {
            if (output_tokens[i] == 151704) {
                text_start = i + 1;
                if (i >= 1) result.language = decoder_.decode_token(output_tokens[i - 1]);
                break;
            }
        }
        if (text_start == 0 && output_tokens.size() >= 2) {
            text_start = 2;
            result.language = decoder_.decode_token(output_tokens[1]);
        }
        std::vector<int32_t> text_tokens(output_tokens.begin() + text_start, output_tokens.end());
        result.text = decoder_.decode_tokens(text_tokens);
    }
    result.success = true;
    
    result.t_total_ms = get_time_ms() - t_total_start;
    
    if (params.print_timing) {
        GGML_LOG_INFO("%s: [Timing]\n", __func__);
        GGML_LOG_INFO("    Mel spectrogram: %lld ms\n", static_cast<long long>(result.t_mel_ms));
        GGML_LOG_INFO("    Audio encoding:  %lld ms\n", static_cast<long long>(result.t_encode_ms));
        GGML_LOG_INFO("    Text decoding:   %lld ms\n", static_cast<long long>(result.t_decode_ms));
        GGML_LOG_INFO("    Total:           %lld ms\n", static_cast<long long>(result.t_total_ms));
        GGML_LOG_INFO("    Tokens generated: %zu\n", output_tokens.size());
    }
    
    return result;
}

std::vector<int32_t> Qwen3ASR::build_input_tokens(int32_t n_audio_frames,
                                                   const transcribe_params & params) {
    const auto & cfg = decoder_.get_config();
    
    std::vector<int32_t> tokens;
    tokens.reserve(n_audio_frames + params.context_tokens.size() + 24);
    
    const int32_t im_start = 151644;
    const int32_t im_end = 151645;
    const int32_t system_token = 8948;
    const int32_t user_token = 872;
    const int32_t assistant_token = 77091;
    const int32_t newline = 198;
    
    // <|im_start|>system\n [context_tokens] <|im_end|>\n
    tokens.push_back(im_start);
    tokens.push_back(system_token);
    tokens.push_back(newline);
    for (int32_t ct : params.context_tokens) {
        tokens.push_back(ct);
    }
    tokens.push_back(im_end);
    tokens.push_back(newline);
    
    // <|im_start|>user\n
    tokens.push_back(im_start);
    tokens.push_back(user_token);
    tokens.push_back(newline);
    
    // <|audio_start|><|audio_pad|>...<|audio_end|>
    tokens.push_back(cfg.audio_start_token_id);
    for (int32_t i = 0; i < n_audio_frames; ++i) {
        tokens.push_back(cfg.audio_pad_token_id);
    }
    tokens.push_back(cfg.audio_end_token_id);
    
    // <|im_end|>\n<|im_start|>assistant\n
    tokens.push_back(im_end);
    tokens.push_back(newline);
    tokens.push_back(im_start);
    tokens.push_back(assistant_token);
    tokens.push_back(newline);

    if (params.force_lang_token > 0) {
        tokens.push_back(11528);  // 'language'
        tokens.push_back(params.force_lang_token);
        tokens.push_back(151704); // '<asr_text>'
    }
    
    return tokens;
}

static bool has_token_loop(const std::vector<int32_t> & toks) {
    const size_t n = toks.size();
    if (n >= 8) {
        bool same8 = true;
        for (size_t i = n - 8; i < n - 1; ++i) {
            if (toks[i] != toks[n - 1]) { same8 = false; break; }
        }
        if (same8) return true;
    }
    for (size_t p = 2; p <= 8; ++p) {
        if (n >= p * 5) {
            bool rep = true;
            for (size_t k = 1; k < 5 && rep; ++k) {
                for (size_t j = 0; j < p; ++j) {
                    if (toks[n - p + j] != toks[n - (k + 1) * p + j]) { rep = false; break; }
                }
            }
            if (rep) return true;
        }
    }
    return false;
}

static float token_logprob(const float * logits, int32_t vocab_size, int32_t chosen) {
    float max_v = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_e = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        sum_e += std::exp(double(logits[i] - max_v));
    }
    return float((logits[chosen] - max_v) - std::log(sum_e));
}

static void topk_logprobs(const float * logits, int32_t vocab_size, int k,
                          std::vector<std::pair<float, int32_t>> & out) {
    float max_v = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_e = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        sum_e += std::exp(double(logits[i] - max_v));
    }
    const float log_z = float(std::log(sum_e));
    out.clear();
    out.reserve(k + 1);
    for (int32_t i = 0; i < vocab_size; ++i) {
        float v = logits[i];
        if ((int)out.size() < k) {
            out.push_back({v, i});
            if ((int)out.size() == k) {
                std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            }
        } else if (v > out.back().first) {
            out.back() = {v, i};
            for (int j = k - 1; j > 0 && out[j].first > out[j - 1].first; --j) {
                std::swap(out[j], out[j - 1]);
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    for (auto & kv : out) {
        kv.first = (kv.first - max_v) - log_z;
    }
}

bool Qwen3ASR::decode_beam_suffix(int32_t n_prefix,
                                  const std::vector<float> & init_logits,
                                  const std::vector<int32_t> & prefix_out,
                                  const transcribe_params & params,
                                  std::vector<int32_t> & output_tokens,
                                  decode_stats & stats) {
    const auto & cfg = decoder_.get_config();
    const int32_t vocab_size = cfg.vocab_size;
    const int B = std::max(2, std::min(params.num_beams, 6));
    const float lp = params.length_penalty;
    const int32_t max_text_toks = std::max<int32_t>(1, params.max_tokens - (int32_t)prefix_out.size());

    struct Beam {
        std::vector<int32_t> toks;
        double sum_logp = 0.0;
        std::vector<uint8_t> kv_suffix;
        int32_t kv_len = 0;
        int32_t parent_idx = -1;
        bool finished = false;
        bool looped = false;
    };

    auto beam_score = [lp](const Beam & b) -> double {
        double denom = std::pow(std::max(1.0, double(b.toks.size())), double(lp));
        return b.sum_logp / denom;
    };

    std::vector<std::pair<float, int32_t>> topk;
    topk_logprobs(init_logits.data(), vocab_size, B, topk);

    std::vector<Beam> active;
    std::vector<Beam> finished;
    for (const auto & kv : topk) {
        Beam bm;
        bm.sum_logp = kv.first;
        if (kv.second == cfg.eos_token_id || kv.second == 151643) {
            bm.finished = true;
            finished.push_back(std::move(bm));
        } else {
            bm.toks.push_back(kv.second);
            active.push_back(std::move(bm));
        }
    }

    std::vector<float> logits;
    for (int32_t step = 1; step < max_text_toks && !active.empty(); ++step) {
        std::vector<Beam> all_cands;
        all_cands.reserve(active.size() * B * 2);
        std::vector<std::vector<uint8_t>> step_kvs(active.size());
        for (size_t bi = 0; bi < active.size(); ++bi) {
            auto & bm = active[bi];
            if (bm.kv_len > 0) {
                if (!decoder_.set_kv_slice(n_prefix, bm.kv_len, bm.kv_suffix.data(), bm.kv_suffix.size())) {
                    error_msg_ = "Beam KV restore failed";
                    return false;
                }
            }
            int32_t last_tok = bm.toks.back();
            if (!decoder_.forward(&last_tok, 1, n_prefix + bm.kv_len, logits)) {
                error_msg_ = "Beam forward failed: " + decoder_.get_error();
                return false;
            }
            if (!decoder_.get_kv_slice(n_prefix, bm.kv_len + 1, step_kvs[bi])) {
                error_msg_ = "Beam KV snapshot failed";
                return false;
            }
            if (params.repetition_penalty > 1.0f && !bm.toks.empty()) {
                const float rp = params.repetition_penalty;
                std::vector<int32_t> seen = bm.toks;
                std::sort(seen.begin(), seen.end());
                seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
                for (int32_t tid : seen) {
                    if (tid >= 0 && tid < vocab_size) {
                        logits[tid] = (logits[tid] < 0.0f) ? (logits[tid] * rp) : (logits[tid] / rp);
                    }
                }
            }
            topk_logprobs(logits.data(), vocab_size, B * 2, topk);
            for (const auto & kv : topk) {
                Beam nb;
                nb.toks = bm.toks;
                nb.sum_logp = bm.sum_logp + kv.first;
                if (kv.second == cfg.eos_token_id || kv.second == 151643) {
                    nb.finished = true;
                } else {
                    nb.toks.push_back(kv.second);
                    if (has_token_loop(nb.toks)) {
                        nb.looped = true;
                        nb.finished = true;
                    } else {
                        nb.parent_idx = (int32_t)bi;
                        nb.kv_len = bm.kv_len + 1;
                    }
                }
                all_cands.push_back(std::move(nb));
            }
        }
        // Standard HuggingFace beam selection: rank ALL candidates together by raw cumulative logprob;
        // only EOS candidates inside the top-B overall slots qualify as finished beams!
        std::sort(all_cands.begin(), all_cands.end(),
                  [](const Beam & a, const Beam & b) { return a.sum_logp > b.sum_logp; });
        std::vector<Beam> next_active;
        next_active.reserve(B);
        for (size_t rank = 0; rank < all_cands.size() && (int)next_active.size() < B; ++rank) {
            auto & c = all_cands[rank];
            if (c.finished) {
                if ((int)rank < B && !c.looped) {
                    finished.push_back(std::move(c));
                }
            } else {
                c.kv_suffix = step_kvs[c.parent_idx];
                next_active.push_back(std::move(c));
            }
        }
        active = std::move(next_active);
        if (!finished.empty()) {
            std::sort(finished.begin(), finished.end(),
                      [&](const Beam & a, const Beam & b) { return beam_score(a) > beam_score(b); });
            if ((int)finished.size() > B) finished.resize(B);
            if (active.empty()) break;
            // HuggingFace BeamHypotheses.is_done (early_stopping=False) plus dead-continuation
            // cutoff: if best active beam is >150x less likely than finished[0] (post-EOS tail),
            // stop immediately instead of dragging dead beams to max_text_toks.
            double cur_len = double(std::max<size_t>(1, active[0].toks.size()));
            double best_active_upper = active[0].sum_logp / std::pow(cur_len, double(lp));
            if (active[0].sum_logp < finished[0].sum_logp - 5.0 &&
                beam_score(finished[0]) >= best_active_upper) {
                break;
            }
            if ((int)finished.size() >= B && beam_score(finished.back()) >= best_active_upper) {
                break;
            }
        }
    }

    for (auto & bm : active) finished.push_back(std::move(bm));
    std::sort(finished.begin(), finished.end(),
              [&](const Beam & a, const Beam & b) {
                  if (a.looped != b.looped) return !a.looped;
                  return beam_score(a) > beam_score(b);
              });

    output_tokens = prefix_out;
    if (!finished.empty()) {
        const auto & best = finished[0];
        output_tokens.insert(output_tokens.end(), best.toks.begin(), best.toks.end());
        stats.n_text_tokens = (int32_t)best.toks.size();
        stats.avg_logprob = best.toks.empty() ? -10.0f : float(best.sum_logp / double(best.toks.size()));
        stats.loop_detected = best.looped;
    }
    return true;
}

bool Qwen3ASR::decode_greedy(const std::vector<int32_t> & input_tokens,
                              const std::vector<float> & audio_features,
                              int32_t n_audio_frames,
                              const transcribe_params & params,
                              std::vector<int32_t> & output_tokens,
                              decode_stats & stats) {
    stats = decode_stats{};
    const auto & cfg = decoder_.get_config();
    
    int32_t n_ctx_needed = input_tokens.size() + params.max_tokens;
    if (!decoder_.init_kv_cache(n_ctx_needed)) {
        error_msg_ = "Failed to initialize KV cache: " + decoder_.get_error();
        return false;
    }
    
    std::vector<float> logits;
    
    // Audio pad tokens start after: <|im_start|>system\n [ctx] <|im_end|>\n<|im_start|>user\n<|audio_start|>
    int32_t audio_start_pos = 9 + static_cast<int32_t>(params.context_tokens.size());
    
    {
        QWEN3_TIMER("decode.initial_forward");
        if (!decoder_.forward_with_audio(
                input_tokens.data(), input_tokens.size(),
                audio_features.data(), n_audio_frames,
                audio_start_pos, 0, logits)) {
            error_msg_ = "Initial forward pass failed: " + decoder_.get_error();
            return false;
        }
    }
    
    int32_t vocab_size = cfg.vocab_size;
    int32_t n_input = input_tokens.size();

    if (params.force_lang_token > 0 && params.num_beams > 1 &&
        !(params.beam_skip_thai && params.force_lang_token == 26392)) {
        std::vector<int32_t> empty_prefix;
        return decode_beam_suffix(n_input, logits, empty_prefix, params, output_tokens, stats);
    }

    int32_t next_token = sample_greedy(logits.data(), vocab_size);
    double sum_logp = 0.0;
    int32_t n_text_toks = 0;
    bool in_text = (params.force_lang_token > 0);
    if (in_text && next_token != cfg.eos_token_id && next_token != 151643) {
        sum_logp += token_logprob(logits.data(), vocab_size, next_token);
        n_text_toks += 1;
    }

    output_tokens.clear();
    output_tokens.push_back(next_token);
    
    if (progress_callback_) {
        progress_callback_(1, params.max_tokens);
    }
    
    int32_t n_past = n_input;
    
    while (next_token != cfg.eos_token_id && next_token != 151643 &&
           (int32_t)output_tokens.size() < params.max_tokens) {
        
        std::vector single_token = {next_token};
        
        {
            QWEN3_TIMER("decode.token");
            if (!decoder_.forward(single_token.data(), 1, n_past, logits)) {
                error_msg_ = "Forward pass failed at token " + 
                             std::to_string(output_tokens.size()) + ": " + decoder_.get_error();
                return false;
            }
        }
        
        if (params.force_lang_token <= 0 && !params.restrict_lang_tokens.empty() &&
            output_tokens.size() == 1 && output_tokens[0] == 11528) {
            float max_l = -1e30f;
            for (int32_t tid : params.restrict_lang_tokens) {
                if (tid >= 0 && tid < vocab_size) max_l = std::max(max_l, logits[tid]);
            }
            float sum_e = 0.0f;
            std::vector<float> probs(params.restrict_lang_tokens.size(), 0.0f);
            for (size_t j = 0; j < params.restrict_lang_tokens.size(); ++j) {
                int32_t tid = params.restrict_lang_tokens[j];
                if (tid >= 0 && tid < vocab_size) {
                    probs[j] = std::exp(logits[tid] - max_l);
                    sum_e += probs[j];
                }
            }
            float max_non_en = 0.0f;
            for (size_t j = 0; j < params.restrict_lang_tokens.size(); ++j) {
                probs[j] /= std::max(1e-12f, sum_e);
                if (params.restrict_lang_tokens[j] != params.en_token_id &&
                    params.restrict_lang_tokens[j] != 2240) {
                    max_non_en = std::max(max_non_en, probs[j]);
                }
            }
            float best_val = -1e30f;
            int32_t best_tid = params.restrict_lang_tokens[0];
            // Track top-2 calibrated probabilities (excluding 2240 'None' for runner-up)
            std::vector<std::pair<float, int32_t>> scored;
            scored.reserve(params.restrict_lang_tokens.size());
            for (size_t j = 0; j < params.restrict_lang_tokens.size(); ++j) {
                int32_t tid = params.restrict_lang_tokens[j];
                if (tid < 0 || tid >= vocab_size) continue;
                float v = logits[tid];
                if (tid == params.en_token_id && params.en_scale < 1.0f && max_non_en >= params.en_min_p2) {
                    v += std::log(std::max(1e-6f, params.en_scale));
                }
                scored.push_back({v, tid});
                if (v > best_val) { best_val = v; best_tid = tid; }
            }
            std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            if (!scored.empty()) {
                double se2 = 0.0;
                for (const auto & kv : scored) se2 += std::exp(double(kv.first - scored[0].first));
                stats.lid_tid1 = scored[0].second;
                stats.lid_p1 = float(1.0 / se2);
                for (size_t j = 1; j < scored.size(); ++j) {
                    if (scored[j].second != 2240) {
                        stats.lid_tid2 = scored[j].second;
                        stats.lid_p2 = float(std::exp(double(scored[j].first - scored[0].first)) / se2);
                        break;
                    }
                }
            }
            next_token = best_tid;
        } else {
            if (params.num_beams > 1 && in_text && n_text_toks == 0 &&
                stats.lid_tid1 != 2240 && !(params.beam_skip_thai && stats.lid_tid1 == 26392)) {
                std::vector<int32_t> pref = output_tokens;
                return decode_beam_suffix(n_past + 1, logits, pref, params, output_tokens, stats);
            }
            if (params.repetition_penalty > 1.0f && output_tokens.size() > 3) {
                const float rp = params.repetition_penalty;
                size_t start_idx = (params.force_lang_token > 0) ? 0 : 3;
                std::vector<int32_t> seen(output_tokens.begin() + start_idx, output_tokens.end());
                std::sort(seen.begin(), seen.end());
                seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
                for (int32_t tid : seen) {
                    if (tid >= 0 && tid < vocab_size) {
                        logits[tid] = (logits[tid] < 0.0f) ? (logits[tid] * rp) : (logits[tid] / rp);
                    }
                }
            }
            next_token = sample_greedy(logits.data(), vocab_size);
            if (in_text && next_token != cfg.eos_token_id && next_token != 151643) {
                sum_logp += token_logprob(logits.data(), vocab_size, next_token);
                n_text_toks += 1;
            }
            if (!in_text && next_token == 151704) {
                in_text = true;
            }
        }
        output_tokens.push_back(next_token);
        if (has_token_loop(output_tokens)) {
            stats.loop_detected = true;
            break;
        }
        
        n_past += 1;
        
        if (progress_callback_) {
            progress_callback_(output_tokens.size(), params.max_tokens);
        }
        
        if (params.print_progress && output_tokens.size() % 10 == 0) {
            GGML_LOG_INFO("Generated %zu tokens...\n", output_tokens.size());
        }
    }
    
    if (!output_tokens.empty() && (output_tokens.back() == cfg.eos_token_id || output_tokens.back() == 151643)) {
        output_tokens.pop_back();
    }
    stats.n_text_tokens = n_text_toks;
    stats.avg_logprob = (n_text_toks > 0) ? float(sum_logp / double(n_text_toks)) : -10.0f;

    return true;
}

int32_t Qwen3ASR::sample_greedy(const float * logits, int32_t vocab_size) {
    int32_t max_idx = 0;
    float max_val = logits[0];
    
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            max_idx = i;
        }
    }
    
    return max_idx;
}

void Qwen3ASR::set_progress_callback(progress_callback_t callback) {
    progress_callback_ = std::move(callback);
}

bool load_audio_file(const std::string & path, std::vector<float> & samples, int & sample_rate) {
    return load_wav(path, samples, sample_rate);
}

} // namespace qwen3_asr
