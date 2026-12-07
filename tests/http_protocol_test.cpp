#include "core/http_protocol.h"

#include <cassert>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

using namespace ane_lm;

int main() {
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    const std::string body = R"({"model":"qwen3.5-4b-ane"})";
    const std::string request = "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost\r\nContent-Length: " + std::to_string(body.size()) +
        "\r\n\r\n" + body;
    assert(socket_send_all(pair[0], request));
    HttpRequest parsed = read_http_request(pair[1]);
    assert(parsed.error_status == 0);
    assert(parsed.method == "POST");
    assert(parsed.path == "/v1/chat/completions");
    assert(parsed.body == body);
    close(pair[0]);
    close(pair[1]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    assert(socket_send_all(pair[0], "POST /x HTTP/1.1\r\nContent-Length: bad\r\n\r\n"));
    parsed = read_http_request(pair[1]);
    assert(parsed.error_status == 400);
    close(pair[0]);
    close(pair[1]);

    auto calls = parse_qwen_tool_calls(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n"
        "</parameter>\n<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>", "test");
    assert(calls.calls.size() == 1);
    assert(calls.calls[0]["function"]["name"] == "get_weather");
    auto args = nlohmann::json::parse(calls.calls[0]["function"]["arguments"].get<std::string>());
    assert(args["city"] == "London");
    assert(args["days"] == 3);
    assert(parse_qwen_tool_calls("<tool_call><function=x>", "test").calls.empty());
}
