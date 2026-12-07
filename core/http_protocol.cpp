#include "http_protocol.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>

namespace ane_lm {

static std::string trim(const std::string& input) {
    size_t first = input.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    size_t last = input.find_last_not_of(" \t\r\n");
    return input.substr(first, last - first + 1);
}

static std::string lower(std::string input) {
    std::transform(input.begin(), input.end(), input.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return input;
}

bool socket_send_all(int fd, const std::string& data) {
    size_t offset = 0;
    while (offset < data.size()) {
        ssize_t count = send(fd, data.data() + offset, data.size() - offset, 0);
        if (count > 0) offset += (size_t)count;
        else if (count < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

HttpRequest read_http_request(int fd, size_t max_body) {
    HttpRequest request;
    timeval timeout{30, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    std::string bytes;
    char buffer[8192];
    size_t header_end = std::string::npos;
    while ((header_end = bytes.find("\r\n\r\n")) == std::string::npos) {
        if (bytes.size() >= 32768) {
            request.error_status = 431;
            request.error = "HTTP headers too large";
            return request;
        }
        ssize_t count = recv(fd, buffer, sizeof(buffer), 0);
        if (count <= 0) {
            request.error_status = 400;
            request.error = "incomplete HTTP headers";
            return request;
        }
        bytes.append(buffer, (size_t)count);
    }
    std::istringstream lines(bytes.substr(0, header_end));
    std::string line;
    if (!std::getline(lines, line)) {
        request.error_status = 400;
        request.error = "missing request line";
        return request;
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream first(line);
    std::string version;
    first >> request.method >> request.path >> version;
    if ((request.method != "GET" && request.method != "POST") ||
        request.path.empty() || version.rfind("HTTP/1.", 0) != 0) {
        request.error_status = 400;
        request.error = "invalid HTTP request line";
        return request;
    }
    size_t content_length = 0;
    bool has_length = false;
    bool expect_continue = false;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = lower(trim(line.substr(0, colon)));
        std::string value = trim(line.substr(colon + 1));
        if (key == "content-length") {
            if (has_length || value.empty() ||
                !std::all_of(value.begin(), value.end(),
                             [](unsigned char c) { return std::isdigit(c); })) {
                request.error_status = 400;
                request.error = "invalid Content-Length";
                return request;
            }
            has_length = true;
            try { content_length = std::stoull(value); }
            catch (...) {
                request.error_status = 400;
                request.error = "invalid Content-Length";
                return request;
            }
        } else if (key == "transfer-encoding" && lower(value) != "identity") {
            request.error_status = 501;
            request.error = "chunked requests are unsupported";
            return request;
        } else if (key == "expect" && lower(value) == "100-continue") {
            expect_continue = true;
        }
    }
    if (content_length > max_body) {
        request.error_status = 413;
        request.error = "request body too large";
        return request;
    }
    if (request.method == "POST" && !has_length) {
        request.error_status = 411;
        request.error = "Content-Length required";
        return request;
    }
    if (expect_continue && !socket_send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
        request.error_status = 400;
        request.error = "client disconnected";
        return request;
    }
    request.body = bytes.substr(header_end + 4);
    while (request.body.size() < content_length) {
        ssize_t count = recv(fd, buffer,
                             std::min(sizeof(buffer), content_length - request.body.size()), 0);
        if (count <= 0) {
            request.error_status = 400;
            request.error = "incomplete request body";
            return request;
        }
        request.body.append(buffer, (size_t)count);
    }
    request.body.resize(content_length);
    return request;
}

static const char* status_reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        default: return "Error";
    }
}

bool write_http_json(int fd, int status, const nlohmann::json& payload) {
    std::string body = payload.dump();
    std::string header = "HTTP/1.1 " + std::to_string(status) + " " +
        status_reason(status) + "\r\nContent-Type: application/json\r\n" +
        "Cache-Control: no-store\r\nConnection: close\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n";
    return socket_send_all(fd, header + body);
}

bool write_sse_headers(int fd) {
    return socket_send_all(fd, "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache, no-transform\r\n"
        "Connection: close\r\nX-Accel-Buffering: no\r\n\r\n");
}

bool write_sse_data(int fd, const nlohmann::json& payload) {
    return socket_send_all(fd, "data: " + payload.dump() + "\n\n");
}

bool write_sse_done(int fd) {
    return socket_send_all(fd, "data: [DONE]\n\n");
}

bool peer_disconnected(int fd) {
    char c;
    ssize_t count = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (count == 0) return true;
    return count < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

ParsedToolCalls parse_qwen_tool_calls(const std::string& text,
                                     const std::string& response_id) {
    ParsedToolCalls result;
    size_t cursor = 0;
    int index = 0;
    while (true) {
        size_t begin = text.find("<tool_call>", cursor);
        if (begin == std::string::npos) break;
        size_t end = text.find("</tool_call>", begin);
        if (end == std::string::npos) break;
        size_t function = text.find("<function=", begin);
        if (function == std::string::npos || function >= end) break;
        size_t name_end = text.find('>', function);
        size_t function_end = text.find("</function>", name_end);
        if (name_end == std::string::npos || function_end == std::string::npos ||
            function_end > end) break;
        std::string name = trim(text.substr(function + 10, name_end - function - 10));
        if (name.empty()) break;
        nlohmann::json arguments = nlohmann::json::object();
        size_t position = name_end + 1;
        while (true) {
            size_t param = text.find("<parameter=", position);
            if (param == std::string::npos || param >= function_end) break;
            size_t key_end = text.find('>', param);
            size_t close = text.find("</parameter>", key_end);
            if (key_end == std::string::npos || close == std::string::npos ||
                close > function_end) break;
            std::string key = trim(text.substr(param + 11, key_end - param - 11));
            std::string value = trim(text.substr(key_end + 1, close - key_end - 1));
            if (!key.empty()) {
                nlohmann::json parsed = nlohmann::json::parse(value, nullptr, false);
                arguments[key] = parsed.is_discarded() ? nlohmann::json(value) : parsed;
            }
            position = close + 12;
        }
        if (index == 0) result.content = trim(text.substr(0, begin));
        result.calls.push_back({{"id", "call_" + response_id + "_" + std::to_string(index)},
                                {"type", "function"},
                                {"function", {{"name", name},
                                              {"arguments", arguments.dump()}}}});
        index++;
        cursor = end + 12;
    }
    if (result.calls.empty()) result.content = text;
    return result;
}

} // namespace ane_lm
