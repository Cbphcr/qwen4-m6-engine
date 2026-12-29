#pragma once
#include "qwen4_engine.hpp"

#include <cstdint>
#include <string>

namespace q4 {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t    port = 8081;
    std::string model_name = "Qwen4-35B-A3B-UD-IQ2_M";
    int         default_spec_mode = 2; // Hybrid SAM + MTP2
    uint32_t    default_mtp_k = 2;
    uint32_t    default_sam_k = 7;
};

// Zero-dependency OpenAI-compatible HTTP/1.1 + Streaming SSE server for qwen4-m6-engine.
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (stream: true SSE & stream: false JSON, reasoning_content split!)
int run_http_server(Qwen4Engine &engine, const ServerConfig &cfg);

} // namespace q4
