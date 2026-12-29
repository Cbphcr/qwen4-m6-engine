#include "http_server.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace q4 {

namespace {

static std::atomic<bool> g_stop{false};
static int g_listen_fd = -1;

static void handle_signal(int) {
    g_stop.store(true);
    if (g_listen_fd >= 0) {
        shutdown(g_listen_fd, SHUT_RDWR);
        close(g_listen_fd);
        g_listen_fd = -1;
    }
}

// ----------------------------------------------------------------------------
// Minimal Self-Contained JSON Value + Parser + Escaper (Zero External Deps!)
// ----------------------------------------------------------------------------
struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal *get(const std::string &k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

struct JsonParser {
    const std::string &s;
    size_t p = 0;

    void skip_ws() {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }

    bool parse_str(std::string &out) {
        skip_ws();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < s.size()) {
                char e = s[p++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 <= s.size()) {
                            uint32_t cp = static_cast<uint32_t>(std::strtoul(s.substr(p, 4).c_str(), nullptr, 16));
                            p += 4;
                            if (cp < 0x80) out.push_back(static_cast<char>(cp));
                            else if (cp < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JsonVal &v) {
        skip_ws();
        if (p >= s.size()) return false;
        char c = s[p];
        if (c == '"') {
            v.type = JsonVal::Str;
            return parse_str(v.str);
        }
        if (c == '{') {
            ++p;
            v.type = JsonVal::Obj;
            skip_ws();
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            while (p < s.size()) {
                std::string key;
                if (!parse_str(key)) return false;
                skip_ws();
                if (p >= s.size() || s[p] != ':') return false;
                ++p;
                JsonVal child;
                if (!parse_val(child)) return false;
                v.obj[std::move(key)] = std::move(child);
                skip_ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            v.type = JsonVal::Arr;
            skip_ws();
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            while (p < s.size()) {
                JsonVal item;
                if (!parse_val(item)) return false;
                v.arr.push_back(std::move(item));
                skip_ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (s.compare(p, 4, "true") == 0)  { v.type = JsonVal::Bool; v.b = true;  p += 4; return true; }
        if (s.compare(p, 5, "false") == 0) { v.type = JsonVal::Bool; v.b = false; p += 5; return true; }
        if (s.compare(p, 4, "null") == 0)  { v.type = JsonVal::Null; p += 4; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            char *endp = nullptr;
            v.type = JsonVal::Num;
            v.num = std::strtod(s.c_str() + p, &endp);
            if (!endp || endp == s.c_str() + p) return false;
            p = static_cast<size_t>(endp - s.c_str());
            return true;
        }
        return false;
    }
};

static std::string json_escape(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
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

static bool send_all(int fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool send_str(int fd, const std::string &s) {
    return send_all(fd, s.data(), s.size());
}

static void send_json(int fd, int code, const char *status, const std::string &body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

static bool read_http_request(int fd, std::string &method, std::string &path, std::string &body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (hdr_end == std::string::npos) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 64 * 1024 * 1024) return false;
    }

    // Parse request line
    size_t line_end = raw.find("\r\n");
    std::string req_line = raw.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> method >> path;
    }

    // Parse Content-Length (case-insensitive)
    std::string hdrs = raw.substr(0, hdr_end);
    std::string low = hdrs;
    for (char &c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    size_t cl_pos = low.find("content-length:");
    if (cl_pos != std::string::npos) {
        content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
    }

    body = raw.substr(hdr_end + 4);
    while (body.size() < content_len) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_len && content_len > 0) body.resize(content_len);
    return true;
}

} // namespace

int run_http_server(Qwen4Engine &engine, const ServerConfig &cfg) {
    g_stop.store(false);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        std::perror("[server] socket");
        return 1;
    }
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "[server] invalid host: %s\n", cfg.host.c_str());
        close(lfd);
        return 1;
    }
    if (bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::perror("[server] bind");
        close(lfd);
        return 1;
    }
    if (listen(lfd, 16) < 0) {
        std::perror("[server] listen");
        close(lfd);
        return 1;
    }
    g_listen_fd = lfd;

    // Warm up both M=1 decode and M=16 prefill Metal 4 pipelines so request #1 has zero JIT delay!
    {
        int32_t w[16];
        for (int i = 0; i < 16; ++i) w[i] = 9419;
        engine.forward(w, 1, true, nullptr, false, true);
        engine.reset_state();
        engine.forward(w, 16, true, nullptr, false, true);
        engine.reset_state();
    }

    std::printf("[server] qwen4-m6-engine OpenAI API listening on http://%s:%u (ctx=%u, spec_mode=%d, MTP_k=%u, SAM_k=%u)\n",
                cfg.host.c_str(), cfg.port, engine.max_ctx(),
                cfg.default_spec_mode, cfg.default_mtp_k, cfg.default_sam_k);
    std::fflush(stdout);

    std::mutex eng_mu;
    uint64_t req_seq = 0;

    while (!g_stop.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = accept(lfd, reinterpret_cast<sockaddr *>(&cli), &clen);
        if (cfd < 0) {
            if (g_stop.load()) break;
            continue;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            close(cfd);
            continue;
        }

        if (method == "OPTIONS") {
            send_json(cfd, 200, "OK", "{}");
            close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/health" || path == "/")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"engine\":\"qwen4-m6-engine\",\"backend\":\"Metal 4.0\","
                << "\"model\":\"" << json_escape(cfg.model_name) << "\","
                << "\"max_ctx\":" << engine.max_ctx() << "}";
            send_json(cfd, 200, "OK", oss.str());
            close(cfd);
            continue;
        }

        if (method == "GET" && path == "/v1/models") {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg.model_name)
                << "\",\"object\":\"model\",\"owned_by\":\"qwen4-m6-engine\"}]}";
            send_json(cfd, 200, "OK", oss.str());
            close(cfd);
            continue;
        }

        if (method == "POST" && path == "/v1/chat/completions") {
            JsonVal root;
            JsonParser jp{body, 0};
            if (!jp.parse_val(root) || root.type != JsonVal::Obj) {
                send_json(cfd, 400, "Bad Request", "{\"error\":\"invalid JSON body\"}");
                close(cfd);
                continue;
            }

            std::vector<ChatMessage> msgs;
            if (const auto *jm = root.get("messages"); jm && jm->type == JsonVal::Arr) {
                for (const auto &it : jm->arr) {
                    if (it.type != JsonVal::Obj) continue;
                    ChatMessage cm;
                    if (const auto *r = it.get("role"); r && r->type == JsonVal::Str) cm.role = r->str;
                    if (const auto *c = it.get("content"); c && c->type == JsonVal::Str) cm.content = c->str;
                    msgs.push_back(std::move(cm));
                }
            }
            if (msgs.empty()) {
                send_json(cfd, 400, "Bad Request", "{\"error\":\"messages array required\"}");
                close(cfd);
                continue;
            }

            uint32_t max_tokens = 1024;
            if (const auto *v = root.get("max_tokens"); v && v->type == JsonVal::Num && v->num > 0)
                max_tokens = static_cast<uint32_t>(v->num);
            if (const auto *v = root.get("max_completion_tokens"); v && v->type == JsonVal::Num && v->num > 0)
                max_tokens = static_cast<uint32_t>(v->num);

            bool stream = false;
            if (const auto *v = root.get("stream"); v && v->type == JsonVal::Bool) stream = v->b;

            bool enable_thinking = true;
            if (const auto *v = root.get("enable_thinking"); v && v->type == JsonVal::Bool)
                enable_thinking = v->b;
            if (const auto *v = root.get("reasoning_effort"); v && v->type == JsonVal::Str) {
                if (v->str == "off" || v->str == "none") enable_thinking = false;
            }

            SamplerParams sp{};
            sp.temperature = 0.0f;
            sp.top_p = 0.95f;
            sp.top_k = 20;
            sp.min_p = 0.0f;
            sp.seed = static_cast<uint64_t>(std::time(nullptr)) ^ (++req_seq * 2654435761ULL);
            if (const auto *v = root.get("temperature"); v && v->type == JsonVal::Num)
                sp.temperature = static_cast<float>(v->num);
            if (const auto *v = root.get("top_p"); v && v->type == JsonVal::Num)
                sp.top_p = static_cast<float>(v->num);
            if (const auto *v = root.get("top_k"); v && v->type == JsonVal::Num)
                sp.top_k = static_cast<int32_t>(v->num);
            if (const auto *v = root.get("min_p"); v && v->type == JsonVal::Num)
                sp.min_p = static_cast<float>(v->num);
            if (const auto *v = root.get("seed"); v && v->type == JsonVal::Num)
                sp.seed = static_cast<uint64_t>(v->num);

            int spec_mode = cfg.default_spec_mode;
            if (const auto *v = root.get("spec_mode"); v && v->type == JsonVal::Num)
                spec_mode = static_cast<int>(v->num);

            std::lock_guard<std::mutex> lk(eng_mu);
            const auto &tok = engine.tokenizer();
            std::string prompt_str = tok.format_chat(msgs, enable_thinking);
            std::vector<int32_t> prompt_ids = tok.encode(prompt_str, true);

            const uint64_t now_ts = static_cast<uint64_t>(std::time(nullptr));
            std::string comp_id = "chatcmpl-q4m6-" + std::to_string(now_ts) + "-" + std::to_string(req_seq);
            const int32_t eos_id = tok.eos_id();
            const int32_t im_end = tok.im_end_id();
            const int32_t think_end = tok.think_end_id();

            if (stream) {
                std::ostringstream hdr;
                hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream; charset=utf-8\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "Access-Control-Allow-Origin: *\r\n"
                    << "Connection: close\r\n\r\n";
                if (!send_str(cfd, hdr.str())) {
                    close(cfd);
                    continue;
                }

                bool in_think = enable_thinking;
                Utf8StreamDecoder utf8;
                auto send_delta = [&](const std::string &field, const std::string &text) -> bool {
                    if (text.empty()) return true;
                    std::ostringstream ev;
                    ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\","
                       << "\"created\":" << now_ts << ",\"model\":\"" << json_escape(cfg.model_name)
                       << "\",\"choices\":[{\"index\":0,\"delta\":{\"" << field << "\":\""
                       << json_escape(text) << "\"},\"finish_reason\":null}]}\n\n";
                    return send_str(cfd, ev.str());
                };

                SpecStats st = engine.generate_stream(
                    prompt_ids, max_tokens, sp, spec_mode, cfg.default_mtp_k, cfg.default_sam_k,
                    [&](int32_t tid) -> bool {
                        if (tid == eos_id || tid == im_end) return true;
                        if (in_think && tid == think_end) {
                            std::string rem = utf8.flush();
                            if (!rem.empty() && !send_delta("reasoning_content", rem)) return false;
                            in_think = false;
                            return true;
                        }
                        if (tok.is_special(tid)) return true;
                        std::string piece = utf8.push(tok.decode_piece(tid, true));
                        if (!piece.empty()) {
                            return send_delta(in_think ? "reasoning_content" : "content", piece);
                        }
                        return true;
                    });

                std::string tail = utf8.flush();
                if (!tail.empty()) send_delta(in_think ? "reasoning_content" : "content", tail);

                const size_t n_gen = st.generated.size();
                const double pf_tps = st.prefill_ms > 0.0 ? (prompt_ids.size() * 1000.0 / st.prefill_ms) : 0.0;
                const double dec_tps = (n_gen > 1 && st.decode_wall_ms > 0.0)
                                       ? ((n_gen - 1) * 1000.0 / st.decode_wall_ms) : 0.0;
                const double acc = st.total_drafted ? (100.0 * st.total_accepted / st.total_drafted) : 0.0;
                const double avg_step = st.target_steps ? (static_cast<double>(n_gen > 0 ? n_gen - 1 : 0) / st.target_steps) : 0.0;
                const char *finish = (!st.generated.empty() && (st.generated.back() == eos_id || st.generated.back() == im_end))
                                     ? "stop" : "length";

                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\","
                    << "\"created\":" << now_ts << ",\"model\":\"" << json_escape(cfg.model_name)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish << "\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                    << ",\"completion_tokens\":" << n_gen
                    << ",\"total_tokens\":" << (prompt_ids.size() + n_gen) << "},"
                    << "\"timings\":{\"prompt_n\":" << prompt_ids.size()
                    << ",\"prompt_ms\":" << st.prefill_ms
                    << ",\"prompt_per_second\":" << pf_tps
                    << ",\"predicted_n\":" << n_gen
                    << ",\"predicted_ms\":" << st.decode_wall_ms
                    << ",\"predicted_per_second\":" << dec_tps
                    << ",\"spec_acceptance_pct\":" << acc
                    << ",\"avg_tokens_per_step\":" << avg_step << "}}\n\n"
                    << "data: [DONE]\n\n";
                send_str(cfd, fin.str());
                std::printf("[server] SSE req#%llu | prompt=%zu (%.1f t/s) | gen=%zu (%.2f t/s, acc=%.1f%%, avg=%.2f tok/step)\n",
                            (unsigned long long)req_seq, prompt_ids.size(), pf_tps, n_gen, dec_tps, acc, avg_step);
                std::fflush(stdout);
            } else {
                std::string reasoning, content;
                bool in_think = enable_thinking;
                Utf8StreamDecoder utf8;
                SpecStats st = engine.generate_stream(
                    prompt_ids, max_tokens, sp, spec_mode, cfg.default_mtp_k, cfg.default_sam_k,
                    [&](int32_t tid) -> bool {
                        if (tid == eos_id || tid == im_end) return true;
                        if (in_think && tid == think_end) {
                            reasoning += utf8.flush();
                            in_think = false;
                            return true;
                        }
                        if (tok.is_special(tid)) return true;
                        std::string piece = utf8.push(tok.decode_piece(tid, true));
                        if (in_think) reasoning += piece;
                        else          content   += piece;
                        return true;
                    });
                if (in_think) reasoning += utf8.flush();
                else          content   += utf8.flush();

                const size_t n_gen = st.generated.size();
                const double pf_tps = st.prefill_ms > 0.0 ? (prompt_ids.size() * 1000.0 / st.prefill_ms) : 0.0;
                const double dec_tps = (n_gen > 1 && st.decode_wall_ms > 0.0)
                                       ? ((n_gen - 1) * 1000.0 / st.decode_wall_ms) : 0.0;
                const double acc = st.total_drafted ? (100.0 * st.total_accepted / st.total_drafted) : 0.0;
                const double avg_step = st.target_steps ? (static_cast<double>(n_gen > 0 ? n_gen - 1 : 0) / st.target_steps) : 0.0;
                const char *finish = (!st.generated.empty() && (st.generated.back() == eos_id || st.generated.back() == im_end))
                                     ? "stop" : "length";

                std::ostringstream resp;
                resp << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\","
                     << "\"created\":" << now_ts << ",\"model\":\"" << json_escape(cfg.model_name)
                     << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                     << "\"content\":\"" << json_escape(content) << "\"";
                if (!reasoning.empty()) {
                    resp << ",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
                }
                resp << "},\"finish_reason\":\"" << finish << "\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                     << ",\"completion_tokens\":" << n_gen
                     << ",\"total_tokens\":" << (prompt_ids.size() + n_gen) << "},"
                     << "\"timings\":{\"prompt_n\":" << prompt_ids.size()
                     << ",\"prompt_ms\":" << st.prefill_ms
                     << ",\"prompt_per_second\":" << pf_tps
                     << ",\"predicted_n\":" << n_gen
                     << ",\"predicted_ms\":" << st.decode_wall_ms
                     << ",\"predicted_per_second\":" << dec_tps
                     << ",\"spec_acceptance_pct\":" << acc
                     << ",\"avg_tokens_per_step\":" << avg_step << "}}";
                send_json(cfd, 200, "OK", resp.str());
                std::printf("[server] JSON req#%llu | prompt=%zu (%.1f t/s) | gen=%zu (%.2f t/s, acc=%.1f%%, avg=%.2f tok/step)\n",
                            (unsigned long long)req_seq, prompt_ids.size(), pf_tps, n_gen, dec_tps, acc, avg_step);
                std::fflush(stdout);
            }
            close(cfd);
            continue;
        }

        send_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
        close(cfd);
    }

    if (g_listen_fd >= 0) {
        close(g_listen_fd);
        g_listen_fd = -1;
    }
    std::printf("[server] Shutdown cleanly.\n");
    return 0;
}

} // namespace q4
