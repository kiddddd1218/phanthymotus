// Persistent CUDA Whisper context; automatic language per independent PCM16 packet.
// Optional per-language LoRA adapters: <model_dir>/lora/<lang>.wslr (e.g. ja.wslr,
// th.wslr, ru.wslr) are loaded at startup; each packet runs a base encoder pass for
// 8-language restricted language ID (with conservative English-prior calibration),
// then decodes with the adapter whose language matches the detection.
// Missing or empty lora/ dir keeps the exact base behavior.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>
#include "whisper.h"
#include "json.hpp"

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static const std::vector<std::string> kDefaultLangs = {
    "zh", "en", "ja", "th", "fr", "de", "es", "ru"
};
static constexpr size_t kMaxAudioSamples = 16000ULL * 600ULL; // 10 min cap
static constexpr size_t kMaxTailSamples = 16000ULL * 10ULL;   // 10 s cap
static constexpr float kSilencePeakThreshold = 1e-6f; // digital zero (PCM16 peak == 0)
static constexpr double kLidRescueMaxLp = -0.50;
static constexpr double kLidRescueMinP2 = 0.005;
static constexpr double kLidRescueHighP2 = 0.02;
static constexpr double kLidRescueLowP2MinAltLp = -0.45;
static constexpr double kLidRescueEarlyStopLp = -0.40;
static constexpr double kLidRescueMargin = 0.25;
static constexpr int kLidRescueMinTokens = 6;
static constexpr int kLidRescueMinAltTokens = 5;
static constexpr int kLidRescueMaxCandidates = 2;
static constexpr double kPacketTimeoutS = 120.0;
static constexpr double kLidRescueMinRemainingS = 15.0;

struct DecodeResult {
    std::string text;
    Json segments = Json::array();
    int final_lang = -1;
    int n_text_tokens = 0;
    double avg_logprob = 0.0;
    bool has_nonfinite_lp = false;
};

static DecodeResult CollectDecodeResult(whisper_context *ctx) {
    DecodeResult r;
    const whisper_token eot = whisper_token_eot(ctx);
    double sum_lp = 0.0;
    for (int i = 0; i < whisper_full_n_segments(ctx); ++i) {
        std::string st = whisper_full_get_segment_text(ctx, i);
        r.text += st;
        const int n_tok = whisper_full_n_tokens(ctx, i);
        r.segments.push_back({
            {"t0", whisper_full_get_segment_t0(ctx, i)},
            {"t1", whisper_full_get_segment_t1(ctx, i)},
            {"n_tokens", n_tok}
        });
        for (int t = 0; t < n_tok; ++t) {
            auto td = whisper_full_get_token_data(ctx, i, t);
            if (td.id >= eot) continue;
            if (std::isfinite(td.plog)) {
                sum_lp += static_cast<double>(td.plog);
                ++r.n_text_tokens;
            } else {
                r.has_nonfinite_lp = true;
            }
        }
    }
    if (r.n_text_tokens > 0) r.avg_logprob = sum_lp / static_cast<double>(r.n_text_tokens);
    r.final_lang = whisper_full_lang_id(ctx);
    return r;
}

static double ParseBoundedDouble(const Json &q, const char *key, double def, double lo, double hi) {
    if (!q.contains(key)) return def;
    const auto &v = q.at(key);
    if (!v.is_number() || v.is_boolean()) throw std::runtime_error(std::string("invalid_") + key);
    double val = v.get<double>();
    if (!std::isfinite(val) || val < lo || val > hi) throw std::runtime_error(std::string(key) + "_out_of_range");
    return val;
}

static int ParseBoundedInt(const Json &q, const char *key, int def, int lo, int hi) {
    if (!q.contains(key)) return def;
    const auto &v = q.at(key);
    if (!v.is_number_integer() || v.is_boolean()) throw std::runtime_error(std::string("invalid_") + key);
    int64_t val = v.get<int64_t>();
    if (val < lo || val > hi) throw std::runtime_error(std::string(key) + "_out_of_range");
    return static_cast<int>(val);
}

static float ParseTempInc(const Json &q, const char *key, double def) {
    double val = ParseBoundedDouble(q, key, def, 0.0, 1.0);
    if (val > 0.0 && val < 0.05) throw std::runtime_error(std::string(key) + "_out_of_range");
    return static_cast<float>(val);
}

static bool ParseStrictBool(const Json &q, const char *key, bool def) {
    if (!q.contains(key)) return def;
    if (!q.at(key).is_boolean()) throw std::runtime_error(std::string("invalid_") + key);
    return q.at(key).get<bool>();
}

static Json ErrorReply(const std::string &err) {
    return Json({
        {"worker_pid", getpid()}, {"decode_s", nullptr}, {"hwm_mib", nullptr},
        {"input_samples", nullptr}, {"padded_samples", nullptr}, {"tail_samples", nullptr},
        {"return_code", -1}, {"timeout", false}, {"silence_skipped", false},
        {"lora", ""}, {"base_lid", ""}, {"decode_language", ""}, {"lid_s", ""},
        {"lid_rescue_attempted", false}, {"lid_rescue_accepted", false},
        {"lid_rescue_lang", ""}, {"lid_rescue_timeout", false},
        {"lid_rescue_return_code", 0},
        {"avg_logprob", nullptr}, {"n_text_tokens", 0},
        {"segments", Json::array()}, {"raw_text", ""},
        {"predicted_language_id", -1}, {"predicted_language", nullptr},
        {"error", err}
    });
}

std::vector<float> Wave(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    char header[12]; f.read(header, 12);
    if (!f || std::memcmp(header, "RIFF", 4) || std::memcmp(header + 8, "WAVE", 4))
        throw std::runtime_error("Expected WAV");
    bool valid = false;
    while (f) {
        char tag[4]; uint32_t n = 0;
        f.read(tag, 4); f.read(reinterpret_cast<char *>(&n), 4);
        if (!f) break;
        auto end = f.tellg() + std::streamoff(n + (n % 2));
        if (!std::memcmp(tag, "fmt ", 4)) {
            uint16_t fmt, channels, bits, align; uint32_t rate, bytes;
            f.read(reinterpret_cast<char *>(&fmt), 2); f.read(reinterpret_cast<char *>(&channels), 2);
            f.read(reinterpret_cast<char *>(&rate), 4); f.read(reinterpret_cast<char *>(&bytes), 4);
            f.read(reinterpret_cast<char *>(&align), 2); f.read(reinterpret_cast<char *>(&bits), 2);
            valid = fmt == 1 && channels == 1 && rate == 16000 && bits == 16;
        } else if (!std::memcmp(tag, "data", 4)) {
            if (!valid || n % 2) throw std::runtime_error("Expected mono16k PCM16");
            const size_t n_samples = static_cast<size_t>(n) / 2;
            if (n_samples > kMaxAudioSamples)
                throw std::runtime_error("audio_too_long");
            std::vector<int16_t> raw(n_samples);
            f.read(reinterpret_cast<char *>(raw.data()), n);
            if (!f) throw std::runtime_error("Truncated PCM");
            std::vector<float> x(raw.size());
            for (size_t i = 0; i < x.size(); ++i) x[i] = raw[i] / 32768.0f;
            return x;
        }
        f.seekg(end);
    }
    throw std::runtime_error("Missing PCM data");
}

struct Deadline {
    Clock::time_point started;
    bool expired = false;
    double RemainingSeconds() const {
        return kPacketTimeoutS - std::chrono::duration<double>(Clock::now() - started).count();
    }
};
bool Abort(void *opaque) {
    auto *d = static_cast<Deadline *>(opaque);
    d->expired = std::chrono::duration<double>(Clock::now() - d->started).count() >= kPacketTimeoutS;
    return d->expired;
}

static std::map<std::string, int> LoadAdapters(whisper_context *ctx, const char *model_path) {
    std::map<std::string, int> loaded;
    std::string dir(model_path);
    auto slash = dir.find_last_of('/');
    if (slash != std::string::npos) dir.resize(slash);
    dir += "/lora";
    DIR *d = opendir(dir.c_str());
    if (!d) return loaded;
    while (dirent *e = readdir(d)) {
        std::string name(e->d_name);
        if (name.size() != 7 || name.substr(2) != ".wslr") continue;  // <2-letter-lang>.wslr
        std::string lang = name.substr(0, 2);
        std::string full = dir + "/" + name;
        int idx = whisper_lora_load(ctx, full.c_str());
        if (idx < 0) {
            closedir(d);
            throw std::runtime_error("lora_load_failed:" + full);
        }
        loaded[lang] = idx;
    }
    closedir(d);
    return loaded;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    auto started = Clock::now();
    auto cp = whisper_context_default_params(); cp.use_gpu = true;
    auto *ctx = whisper_init_from_file_with_params(argv[1], cp);
    if (!ctx) return 3;
    std::map<std::string, int> adapters;
    try {
        adapters = LoadAdapters(ctx, argv[1]);
    } catch (const std::exception &e) {
        std::cout << Json({{"ready", false}, {"error", e.what()}, {"worker_pid", getpid()}}).dump() << std::endl;
        std::cerr << "[whisper_turbo_worker] " << e.what() << std::endl;
        whisper_free(ctx);
        return 4;
    }
    whisper_lora_set(ctx, -1);
    std::vector<std::string> lora_langs;
    for (const auto &kv : adapters) lora_langs.push_back(kv.first);
    const int max_lang = whisper_lang_max_id() + 1;
    std::cout << Json({{"ready", true}, {"worker_pid", getpid()},
        {"load_s", std::chrono::duration<double>(Clock::now() - started).count()},
        {"language", "auto"}, {"threads", 2}, {"tail_samples", 4800},
        {"no_context", true}, {"translate", false}, {"temperature", 0},
        {"temperature_inc", 0.2}, {"th_temperature_inc", 0.0},
        {"en_scale", 0.50}, {"en_min_p2", 0.22},
        {"lid_rescue", true}, {"lid_rescue_max_lp", kLidRescueMaxLp},
        {"lid_rescue_min_p2", kLidRescueMinP2}, {"lid_rescue_high_p2", kLidRescueHighP2},
        {"lid_rescue_low_p2_min_alt_lp", kLidRescueLowP2MinAltLp},
        {"lid_rescue_early_stop_lp", kLidRescueEarlyStopLp},
        {"lid_rescue_max_candidates", kLidRescueMaxCandidates},
        {"lid_rescue_margin", kLidRescueMargin},
        {"lid_rescue_min_tokens", kLidRescueMinTokens},
        {"lid_rescue_min_alt_tokens", kLidRescueMinAltTokens},
        {"silence_peak_thold", kSilencePeakThreshold},
        {"restrict_langs", kDefaultLangs},
        {"sampling", "greedy"}, {"best_of", 1}, {"no_timestamps", false},
        {"lora_adapters", adapters.size()},
        {"lora_languages", lora_langs},
        {"gpu", true}, {"timeout_s", 120}}).dump() << std::endl;

    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            Deadline deadline{Clock::now()};
            auto q = Json::parse(line);
            setenv("ASR_RESET_RNG", q.value("reset_rng", true) ? "1" : "0", 1);
            auto x = Wave(q.at("audio"));
            const size_t original_samples = x.size();
            int64_t tail_raw = 4800;
            if (q.contains("tail_samples")) {
                if (!q.at("tail_samples").is_number_integer())
                    throw std::runtime_error("invalid_tail_samples");
                tail_raw = q.at("tail_samples").get<int64_t>();
            }
            if (tail_raw < 0 || static_cast<uint64_t>(tail_raw) > kMaxTailSamples)
                throw std::runtime_error("tail_samples_out_of_range");
            const size_t tail = static_cast<size_t>(tail_raw);
            if (original_samples > kMaxAudioSamples ||
                original_samples + tail > static_cast<size_t>(INT_MAX))
                throw std::runtime_error("audio_too_long");

            double sil_thold_d = static_cast<double>(kSilencePeakThreshold);
            if (q.contains("silence_peak_thold")) {
                const auto &sv = q.at("silence_peak_thold");
                if (!sv.is_number() || sv.is_boolean())
                    throw std::runtime_error("invalid_silence_peak_thold");
                sil_thold_d = sv.get<double>();
                if (!std::isfinite(sil_thold_d) || sil_thold_d < 0.0 || sil_thold_d > 1.0)
                    throw std::runtime_error("silence_peak_thold_out_of_range");
            }
            const bool lid_rescue_enabled = ParseStrictBool(q, "lid_rescue", true);
            const double lid_rescue_max_lp = ParseBoundedDouble(q, "lid_rescue_max_lp", kLidRescueMaxLp, -10.0, 0.0);
            const double lid_rescue_min_p2 = ParseBoundedDouble(q, "lid_rescue_min_p2", kLidRescueMinP2, 0.0, 1.0);
            const double lid_rescue_high_p2 = ParseBoundedDouble(q, "lid_rescue_high_p2", kLidRescueHighP2, 0.0, 1.0);
            const double lid_rescue_low_p2_min_alt_lp = ParseBoundedDouble(q, "lid_rescue_low_p2_min_alt_lp", kLidRescueLowP2MinAltLp, -10.0, 0.0);
            const double lid_rescue_early_stop_lp = ParseBoundedDouble(q, "lid_rescue_early_stop_lp", kLidRescueEarlyStopLp, -10.0, 0.0);
            const int lid_rescue_max_candidates = ParseBoundedInt(q, "lid_rescue_max_candidates", kLidRescueMaxCandidates, 1, 2);
            const double lid_rescue_margin = ParseBoundedDouble(q, "lid_rescue_margin", kLidRescueMargin, 0.0, 10.0);
            const int lid_rescue_min_tokens = ParseBoundedInt(q, "lid_rescue_min_tokens", kLidRescueMinTokens, 1, 1000);
            const int lid_rescue_min_alt_tokens = ParseBoundedInt(q, "lid_rescue_min_alt_tokens", kLidRescueMinAltTokens, 1, 1000);
            const bool no_context = ParseStrictBool(q, "no_context", true);
            const bool no_timestamps = ParseStrictBool(q, "no_timestamps", false);
            const float temperature = static_cast<float>(ParseBoundedDouble(q, "temperature", 0.0, 0.0, 1.0));
            const bool has_temp_inc = q.contains("temperature_inc");
            const float temperature_inc = ParseTempInc(q, "temperature_inc", 0.2);
            const float th_temperature_inc = ParseTempInc(q, "th_temperature_inc", 0.0);
            float peak = 0.0f;
            for (float s : x) {
                float a = std::fabs(s);
                if (a > peak) peak = a;
            }
            if (original_samples == 0 || (sil_thold_d > 0.0 && static_cast<double>(peak) < sil_thold_d)) {
                const double decode_s = std::chrono::duration<double>(Clock::now() - deadline.started).count();
                struct rusage usage{}; getrusage(RUSAGE_SELF, &usage);
                const std::string req_decode = q.value("decode_language", std::string("auto"));
                std::cout << Json({
                    {"worker_pid", getpid()}, {"decode_s", decode_s},
                    {"hwm_mib", usage.ru_maxrss / 1024.0},
                    {"input_samples", original_samples},
                    {"padded_samples", original_samples}, {"tail_samples", 0},
                    {"return_code", 0}, {"timeout", false}, {"silence_skipped", true},
                    {"lora", ""}, {"base_lid", ""}, {"decode_language", req_decode},
                    {"lid_s", ""}, {"lid_rescue_attempted", false},
                    {"lid_rescue_accepted", false}, {"lid_rescue_lang", ""},
                    {"lid_rescue_timeout", false}, {"lid_rescue_return_code", 0},
                    {"avg_logprob", nullptr}, {"n_text_tokens", 0},
                    {"segments", Json::array()},
                    {"raw_text", ""}, {"predicted_language_id", -1},
                    {"predicted_language", "unknown"}
                }).dump() << std::endl;
                continue;
            }
            x.resize(original_samples + tail, 0.0f); // Exactly one 300ms tail by default.

            std::string det;
            float best_non_en_p = 0.0f;
            std::string best_non_en_l;
            float second_non_en_p = 0.0f;
            std::string second_non_en_l;
            if (!q.contains("decode_language") || q.value("run_lid", false)) {
                // Base encoder pass for language ID; whisper_full re-encodes with
                // the selected adapter for transcription.
                whisper_lora_set(ctx, -1);
                if (whisper_pcm_to_mel(ctx, x.data(), static_cast<int>(x.size()), 4) != 0)
                    throw std::runtime_error("mel_failed");
                std::vector<float> probs(max_lang, 0.0f);
                const int lang_id = whisper_lang_auto_detect(ctx, 0, 2, probs.data());
                if (lang_id >= 0) {
                    det = whisper_lang_str(lang_id);
                    std::vector<std::string> allowed = kDefaultLangs;
                    if (q.contains("restrict_langs") && q.at("restrict_langs").is_array()) {
                        allowed.clear();
                        for (const auto &item : q.at("restrict_langs")) {
                            allowed.push_back(item.get<std::string>());
                        }
                    }
                    if (!allowed.empty()) {
                        const float en_scale = q.value("en_scale", 0.50f);
                        const float en_min_p2 = q.value("en_min_p2", 0.22f);
                        float p_en = 0.0f;
                        float best_p = 0.0f;
                        std::string best_l;
                        int matched_allowed = 0;
                        for (const auto &cand : allowed) {
                            std::string norm_cand = cand;
                            for (char &ch : norm_cand) {
                                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                            }
                            int cid = whisper_lang_id(norm_cand.c_str());
                            if (cid >= 0 && cid < max_lang) {
                                ++matched_allowed;
                                const std::string canon = whisper_lang_str(cid);
                                float pr = probs[cid];
                                if (!std::isfinite(pr) || pr < 0.0f || pr > 1.0f) continue;
                                if (pr > best_p) {
                                    best_p = pr;
                                    best_l = canon;
                                }
                                if (canon == "en") {
                                    p_en = pr;
                                } else if (pr > best_non_en_p) {
                                    if (canon != best_non_en_l) {
                                        second_non_en_p = best_non_en_p;
                                        second_non_en_l = best_non_en_l;
                                    }
                                    best_non_en_p = pr;
                                    best_non_en_l = canon;
                                } else if (canon != best_non_en_l && pr > second_non_en_p) {
                                    second_non_en_p = pr;
                                    second_non_en_l = canon;
                                }
                            }
                        }
                        if (matched_allowed == 0) {
                            throw std::runtime_error("invalid_restrict_langs");
                        }
                        if (!best_l.empty()) {
                            det = best_l;
                            if (det == "en" && en_scale < 1.0f && !best_non_en_l.empty() &&
                                best_non_en_p >= en_min_p2 && best_non_en_p > p_en * en_scale) {
                                det = best_non_en_l;
                            }
                        }
                    }
                }
            }

            const std::string adapter_lang = q.value("adapter_language", det);
            const std::string decode_lang = q.value("decode_language", det.empty() ? "auto" : det);
            int adapter = -1;
            auto it = adapters.find(adapter_lang);
            if (it != adapters.end()) adapter = it->second;
            whisper_lora_set(ctx, adapter);

            auto p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
            p.n_threads = 2;
            p.translate = false;
            p.no_context = no_context;
            p.language = decode_lang.c_str();
            p.print_realtime = false;
            p.print_progress = false;
            p.print_timestamps = false;
            p.print_special = false;
            p.no_timestamps = no_timestamps;
            p.temperature = temperature;
            p.temperature_inc = (!has_temp_inc && decode_lang == "th") ? th_temperature_inc : temperature_inc;
            p.greedy.best_of = 1;
            p.abort_callback = Abort;
            p.abort_callback_user_data = &deadline;
            int code = whisper_full(ctx, p, x.data(), static_cast<int>(x.size()));
            DecodeResult res;
            std::string used_adapter_lang = adapter_lang;
            std::string used_decode_lang = decode_lang;
            int used_adapter = adapter;
            bool lid_rescue_attempted = false;
            bool lid_rescue_accepted = false;
            bool lid_rescue_timeout = false;
            int lid_rescue_rc = 0;
            std::string lid_rescue_lang;
            const bool p1_expired = Abort(&deadline);
            bool pass1_timeout = p1_expired || (code != 0 && deadline.expired);
            if (code == 0 && !p1_expired) {
                res = CollectDecodeResult(ctx);
                const bool auto_mode = !q.contains("decode_language") && !q.contains("adapter_language");
                if (lid_rescue_enabled && auto_mode && no_context &&
                    det == "en" && !best_non_en_l.empty() &&
                    best_non_en_p >= static_cast<float>(lid_rescue_min_p2) &&
                    !res.has_nonfinite_lp && std::isfinite(res.avg_logprob) &&
                    res.n_text_tokens >= lid_rescue_min_tokens &&
                    res.avg_logprob <= lid_rescue_max_lp &&
                    deadline.RemainingSeconds() >= kLidRescueMinRemainingS) {
                    const double pass1_lp = res.avg_logprob;
                    std::vector<std::pair<std::string, float>> cands;
                    cands.push_back({best_non_en_l, best_non_en_p});
                    if (lid_rescue_max_candidates >= 2 && !second_non_en_l.empty() &&
                        second_non_en_p >= static_cast<float>(lid_rescue_min_p2)) {
                        cands.push_back({second_non_en_l, second_non_en_p});
                    }
                    double best_acc_lp = -1e9;
                    for (const auto &cand : cands) {
                        if (deadline.RemainingSeconds() < kLidRescueMinRemainingS) break;
                        const std::string &cl = cand.first;
                        const float cp = cand.second;
                        lid_rescue_attempted = true;
                        if (!lid_rescue_accepted) lid_rescue_lang = cl;
                        try {
                            int alt_adapter = -1;
                            auto ait = adapters.find(cl);
                            if (ait != adapters.end()) alt_adapter = ait->second;
                            whisper_lora_set(ctx, alt_adapter);
                            auto p2 = p;
                            p2.no_context = true;
                            p2.language = cl.c_str();
                            p2.temperature_inc = (!has_temp_inc && cl == "th") ? th_temperature_inc : temperature_inc;
                            const int cand_rc = whisper_full(ctx, p2, x.data(), static_cast<int>(x.size()));
                            const bool p2_expired = Abort(&deadline);
                            const bool cand_timeout = p2_expired || (cand_rc != 0 && deadline.expired);
                            if (!lid_rescue_accepted) {
                                lid_rescue_rc = cand_rc;
                                lid_rescue_timeout = cand_timeout;
                            }
                            if (cand_rc == 0 && !p2_expired) {
                                DecodeResult r2 = CollectDecodeResult(ctx);
                                const bool lp2_ok = (cp >= static_cast<float>(lid_rescue_high_p2)) || (r2.avg_logprob >= lid_rescue_low_p2_min_alt_lp);
                                if (!r2.has_nonfinite_lp && std::isfinite(r2.avg_logprob) &&
                                    lp2_ok && r2.n_text_tokens >= lid_rescue_min_alt_tokens &&
                                    (r2.avg_logprob - pass1_lp) >= lid_rescue_margin &&
                                    r2.avg_logprob > best_acc_lp) {
                                    best_acc_lp = r2.avg_logprob;
                                    res = std::move(r2);
                                    used_adapter = alt_adapter;
                                    used_adapter_lang = cl;
                                    used_decode_lang = cl;
                                    lid_rescue_lang = cl;
                                    lid_rescue_rc = 0;
                                    lid_rescue_timeout = false;
                                    lid_rescue_accepted = true;
                                    if (best_acc_lp >= lid_rescue_early_stop_lp) break;
                                }
                            }
                        } catch (const std::bad_alloc &) {
                            if (!lid_rescue_accepted) lid_rescue_rc = -1;
                            break;
                        } catch (...) {
                            if (!lid_rescue_accepted) lid_rescue_rc = -1;
                        }
                    }
                }
            } else if (code == 0 && p1_expired) {
                code = -1;
            }
            const double decode_s = std::chrono::duration<double>(Clock::now() - deadline.started).count();
            struct rusage usage{}; getrusage(RUSAGE_SELF, &usage);
            Json out{{"worker_pid", getpid()}, {"decode_s", decode_s},
                {"hwm_mib", usage.ru_maxrss / 1024.0}, {"input_samples", original_samples},
                {"padded_samples", x.size()}, {"tail_samples", tail}, {"return_code", code},
                {"timeout", pass1_timeout}, {"silence_skipped", false},
                {"lora", used_adapter >= 0 ? used_adapter_lang : ""},
                {"base_lid", det}, {"decode_language", used_decode_lang}, {"lid_s", det},
                {"lid_rescue_attempted", lid_rescue_attempted},
                {"lid_rescue_accepted", lid_rescue_accepted},
                {"lid_rescue_lang", lid_rescue_lang},
                {"lid_rescue_timeout", lid_rescue_timeout},
                {"lid_rescue_return_code", lid_rescue_rc}};
            if (code) {
                out["error"] = pass1_timeout ? "packet_timeout" : "whisper_full_failed";
                out["avg_logprob"] = nullptr;
                out["n_text_tokens"] = 0;
                out["segments"] = Json::array();
                out["raw_text"] = "";
                out["predicted_language_id"] = -1;
                out["predicted_language"] = nullptr;
            } else {
                out["avg_logprob"] = res.n_text_tokens > 0 ? Json(res.avg_logprob) : Json(nullptr);
                out["n_text_tokens"] = res.n_text_tokens;
                out["segments"] = res.segments;
                out["raw_text"] = res.text;
                out["predicted_language_id"] = res.final_lang;
                out["predicted_language"] = res.final_lang >= 0 ? whisper_lang_str(res.final_lang) : "unknown";
            }
            std::cout << out.dump(-1, ' ', false, Json::error_handler_t::replace) << std::endl;
        } catch (const std::exception &e) {
            std::cout << ErrorReply(e.what()).dump(-1, ' ', false,
                Json::error_handler_t::replace) << std::endl;
        }
    }
    whisper_free(ctx);
    return 0;
}
