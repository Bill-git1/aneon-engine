#pragma once

#include <nlohmann/json.hpp>
#include <cstddef>
#include <string>

namespace ane_lm {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    int error_status = 0;
    std::string error;
};

HttpRequest read_http_request(int fd, size_t max_body = 2 * 1024 * 1024);
bool socket_send_all(int fd, const std::string& data);
bool write_http_json(int fd, int status, const nlohmann::json& payload);
bool write_sse_headers(int fd);
bool write_sse_data(int fd, const nlohmann::json& payload);
bool write_sse_done(int fd);
bool peer_disconnected(int fd);

struct ParsedToolCalls {
    nlohmann::json calls = nlohmann::json::array();
    std::string content;
};

ParsedToolCalls parse_qwen_tool_calls(const std::string& text,
                                     const std::string& response_id);

} // namespace ane_lm
