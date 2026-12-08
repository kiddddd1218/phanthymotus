#include "qwen3_asr.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static double read_vmhwm_mib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [n_threads]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    int n_threads = (argc >= 3) ? std::atoi(argv[2]) : 4;

    auto t0 = std::chrono::steady_clock::now();
    qwen3_asr::Qwen3ASR asr;
    if (!asr.load_model(model_path)) {
        std::fprintf(stderr, "Load failed: %s\n", asr.get_error().c_str());
        return 2;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("{\"ready\":true,\"gpu\":%s,\"load_s\":%.3f,\"hwm_mib\":%.1f}\n",
                asr.using_gpu() ? "true" : "false", load_s, read_vmhwm_mib());
    std::fflush(stdout);

    const std::vector<int32_t> langs8 = {8453, 6364, 10769, 26392, 8522, 8585, 5938, 15154, 2240};
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::vector<std::string> cols;
        size_t start = 0;
        while (true) {
            size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                cols.push_back(line.substr(start));
                break;
            }
            cols.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
        qwen3_asr::transcribe_params p;
        p.n_threads = n_threads;
        p.max_tokens = 512;
        p.print_timing = false;
        p.print_progress = false;
        p.restrict_lang_tokens = langs8;
        p.en_token_id = 6364;
        if (cols.size() >= 2 && !cols[1].empty()) p.force_lang_token = std::atoi(cols[1].c_str());
        if (cols.size() >= 3 && !cols[2].empty()) p.en_scale = std::atof(cols[2].c_str());
        if (cols.size() >= 4 && !cols[3].empty()) p.en_min_p2 = std::atof(cols[3].c_str());
        if (cols.size() >= 5 && !cols[4].empty()) {
            std::istringstream iss(cols[4]);
            std::string tok;
            while (std::getline(iss, tok, ',')) {
                if (!tok.empty()) p.context_tokens.push_back(std::atoi(tok.c_str()));
            }
        }
        if (cols.size() >= 6 && !cols[5].empty()) p.repetition_penalty = std::atof(cols[5].c_str());
        if (cols.size() >= 7 && !cols[6].empty()) p.silence_rms_threshold = std::atof(cols[6].c_str());
        if (cols.size() >= 8 && !cols[7].empty()) p.lid_rescue_p1_max = std::atof(cols[7].c_str());
        if (cols.size() >= 9 && !cols[8].empty()) p.lid_rescue_p2_min = std::atof(cols[8].c_str());
        if (cols.size() >= 10 && !cols[9].empty()) p.lid_rescue_margin = std::atof(cols[9].c_str());
        if (cols.size() >= 11 && !cols[10].empty()) p.num_beams = std::atoi(cols[10].c_str());
        if (cols.size() >= 12 && !cols[11].empty()) p.length_penalty = std::atof(cols[11].c_str());
        if (cols.size() >= 13 && !cols[12].empty()) p.beam_skip_thai = (std::atoi(cols[12].c_str()) != 0);
        auto r = asr.transcribe(cols[0], p);
        std::printf("{\"ok\":%s,\"text\":\"%s\",\"lang\":\"%s\",\"loop\":%s,\"rescued\":%s,\"avg_lp\":%.4f,\"p1\":%.4f,\"p2\":%.4f,\"n_tok\":%zu,\"enc_ms\":%lld,\"dec_ms\":%lld,\"tot_ms\":%lld,\"hwm_mib\":%.1f,\"err\":\"%s\"}\n",
                    r.success ? "true" : "false",
                    json_escape(r.text).c_str(),
                    json_escape(r.language).c_str(),
                    r.loop_detected ? "true" : "false",
                    r.lid_rescued ? "true" : "false",
                    r.avg_logprob,
                    r.lid_p1,
                    r.lid_p2,
                    r.tokens.size(),
                    (long long)r.t_encode_ms,
                    (long long)r.t_decode_ms,
                    (long long)r.t_total_ms,
                    read_vmhwm_mib(),
                    json_escape(r.error_msg).c_str());
        std::fflush(stdout);
    }
    return 0;
}
