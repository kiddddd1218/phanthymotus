// Persistent CUDA Whisper context; automatic language per independent PCM16 packet.
// Optional per-language LoRA adapters: <model_dir>/lora/<lang>.wslr (e.g. ja.wslr,
// th.wslr, ru.wslr) are loaded at startup; each packet runs a base encoder pass for
// 8-language restricted language ID (with conservative English-prior calibration),
// then decodes with the adapter whose language matches the detection.
// Missing or empty lora/ dir keeps the exact base behavior.
#include <algorithm>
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
};
bool Abort(void *opaque) {
    auto *d = static_cast<Deadline *>(opaque);
    d->expired = std::chrono::duration<double>(Clock::now() - d->started).count() >= 120.0;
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
                    {"lid_s", ""}, {"segments", Json::array()},
                    {"raw_text", ""}, {"predicted_language_id", -1},
                    {"predicted_language", "unknown"}
                }).dump() << std::endl;
                continue;
            }
            x.resize(original_samples + tail, 0.0f); // Exactly one 300ms tail by default.

            std::string det;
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
                        float best_non_en_p = 0.0f;
                        std::string best_non_en_l;
                        float best_p = 0.0f;
                        std::string best_l;
                        for (const auto &cand : allowed) {
                            int cid = whisper_lang_id(cand.c_str());
                            if (cid >= 0 && cid < max_lang) {
                                float pr = probs[cid];
                                if (pr > best_p) {
                                    best_p = pr;
                                    best_l = cand;
                                }
                                if (cand == "en") {
                                    p_en = pr;
                                } else if (pr > best_non_en_p) {
                                    best_non_en_p = pr;
                                    best_non_en_l = cand;
                                }
                            }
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
            p.no_context = q.value("no_context", true);
            p.language = decode_lang.c_str();
            p.print_realtime = false;
            p.print_progress = false;
            p.print_timestamps = false;
            p.print_special = false;
            p.no_timestamps = q.value("no_timestamps", false);
            p.temperature = q.value("temperature", 0.0f);
            p.temperature_inc = q.value("temperature_inc", 0.2f);
            if (!q.contains("temperature_inc") && decode_lang == "th") {
                p.temperature_inc = q.value("th_temperature_inc", 0.0f);
            }
            p.greedy.best_of = 1;
            p.abort_callback = Abort;
            p.abort_callback_user_data = &deadline;
            int code = whisper_full(ctx, p, x.data(), static_cast<int>(x.size()));
            const double decode_s = std::chrono::duration<double>(Clock::now() - deadline.started).count();
            struct rusage usage{}; getrusage(RUSAGE_SELF, &usage);
            Json out{{"worker_pid", getpid()}, {"decode_s", decode_s},
                {"hwm_mib", usage.ru_maxrss / 1024.0}, {"input_samples", original_samples},
                {"padded_samples", x.size()}, {"tail_samples", tail}, {"return_code", code},
                {"timeout", deadline.expired}, {"lora", adapter >= 0 ? adapter_lang : ""},
                {"base_lid", det}, {"decode_language", decode_lang}, {"lid_s", det}};
            if (code) {
                out["error"] = deadline.expired ? "packet_timeout" : "whisper_full_failed";
                out["raw_text"] = "";
                out["predicted_language"] = nullptr;
            } else {
                std::string text;
                Json segs = Json::array();
                for (int i = 0; i < whisper_full_n_segments(ctx); ++i) {
                    std::string st = whisper_full_get_segment_text(ctx, i);
                    text += st;
                    segs.push_back({
                        {"t0", whisper_full_get_segment_t0(ctx, i)},
                        {"t1", whisper_full_get_segment_t1(ctx, i)},
                        {"n_tokens", whisper_full_n_tokens(ctx, i)}
                    });
                }
                const int final_lang = whisper_full_lang_id(ctx);
                out["segments"] = segs;
                out["raw_text"] = text;
                out["predicted_language_id"] = final_lang;
                out["predicted_language"] = final_lang >= 0 ? whisper_lang_str(final_lang) : "unknown";
            }
            std::cout << out.dump(-1, ' ', false, Json::error_handler_t::replace) << std::endl;
        } catch (const std::exception &e) {
            std::cout << Json({{"error", e.what()}, {"worker_pid", getpid()},
                {"raw_text", ""}, {"predicted_language", nullptr}}).dump(-1, ' ', false,
                Json::error_handler_t::replace) << std::endl;
        }
    }
    whisper_free(ctx);
    return 0;
}
