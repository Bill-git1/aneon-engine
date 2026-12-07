// main.cpp — ANEon Engine: Apple Neural Engine LLM inference tool
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <ane_lm/common.h>
#include <nlohmann/json.hpp>
#include "utils.h"
#include "generate.h"
#include "core/model_loader.h"
#include "core/sampling.h"
#include "core/http_protocol.h"

// ObjC autorelease pool via C runtime API
extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void  objc_autoreleasePoolPop(void*);

using namespace ane_lm;

static volatile sig_atomic_t g_server_stop = 0;
static volatile sig_atomic_t g_server_socket = -1;

static void request_server_stop(int) {
    g_server_stop = 1;
    int fd = (int)g_server_socket;
    g_server_socket = -1;
    if (fd >= 0) close(fd);
}

static void print_usage(const char* prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  %s generate --model <path> [--prompt <text>] [options]\n", prog);
    fprintf(stderr, "  %s chat --model <path> [options]\n", prog);
    fprintf(stderr, "  %s convert --model <path>\n", prog);
    fprintf(stderr, "  %s tokenize --model <path> --prompt <text>\n", prog);
    fprintf(stderr, "  %s serve --model <path> [options]\n", prog);
    fprintf(stderr, "  %s http --model <path> --sessions 1 [options]\n", prog);
    fprintf(stderr, "\nSubcommands:\n");
    fprintf(stderr, "  generate    Single-shot text generation\n");
    fprintf(stderr, "  chat        Interactive multi-turn chat\n");
    fprintf(stderr, "  convert     Convert model weights from BF16 to FP16\n");
    fprintf(stderr, "  tokenize    Count chat-formatted prompt tokens without loading model weights\n");
    fprintf(stderr, "  serve       Single-process concurrent generation server\n");
    fprintf(stderr, "  http        Local OpenAI-compatible resident HTTP server\n");
    fprintf(stderr, "\nOptions:\n");
    fprintf(stderr, "  --model <path>    Path to target model directory (required)\n");
    fprintf(stderr, "  --draft-model <path> Path to optional draft model directory\n");
    fprintf(stderr, "  --prompt <text>   Input prompt (generate only, default: \"Hello\")\n");
    fprintf(stderr, "  --max-tokens N    Max tokens per response (default: unlimited)\n");
    fprintf(stderr, "  --temp T          Temperature (default: 0.7)\n");
    fprintf(stderr, "  --top-k N         Top-k sampling cutoff (default: 20, 0=off)\n");
    fprintf(stderr, "  --top-p P         Top-p nucleus cutoff (default: 0.8, 1.0=off)\n");
    fprintf(stderr, "  --repeat-penalty P Repetition penalty (default: 1.0, 1.0=off)\n");
    fprintf(stderr, "  --presence-penalty P Presence penalty (default: 1.5)\n");
    fprintf(stderr, "  --frequency-penalty P Frequency penalty (default: 0.0)\n");
    fprintf(stderr, "  --enable-thinking Enable thinking/reasoning mode\n");
    fprintf(stderr, "  --token-ids       Print JSON token IDs in tokenize mode\n");
    fprintf(stderr, "  --no-ane-cache    Disable persistent ANE compile cache\n");
    fprintf(stderr, "  --port N          Server port for serve mode (default: 8088)\n");
    fprintf(stderr, "  --sessions N      Session pool size for serve mode (default: 4)\n");
    fprintf(stderr, "  -v, --verbose     Show detailed initialization info\n");
    fprintf(stderr, "\nExamples:\n");
    fprintf(stderr, "  %s generate --model /path/to/Qwen3.5-0.8B --prompt \"Hello\" --max-tokens 50\n", prog);
    fprintf(stderr, "  %s chat --model /path/to/Qwen3.5-0.8B\n", prog);
}

struct Args {
    const char* model_dir = nullptr;
    const char* draft_model_dir = nullptr;
    const char* prompt = "Hello";
    float temperature = 0.7f;
    int max_tokens = 0;
    float repetition_penalty = 1.0f;
    float presence_penalty = 1.5f;
    float frequency_penalty = 0.0f;
    int top_k = 20;
    float top_p = 0.8f;
    bool ane_cache = true;
    bool enable_thinking = false;
    bool token_ids = false;
    int port = 8088;
    int sessions = 4;
};

static Args parse_args(int argc, char* argv[], int start) {
    Args args;
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            args.model_dir = argv[++i];
        } else if (strcmp(argv[i], "--draft-model") == 0 && i + 1 < argc) {
            args.draft_model_dir = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            args.prompt = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            args.max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            args.temperature = atof(argv[++i]);
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            args.repetition_penalty = atof(argv[++i]);
        } else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            args.presence_penalty = atof(argv[++i]);
        } else if (strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) {
            args.frequency_penalty = atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            args.top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            args.top_p = atof(argv[++i]);
        } else if (strcmp(argv[i], "--enable-thinking") == 0) {
            args.enable_thinking = true;
        } else if (strcmp(argv[i], "--token-ids") == 0) {
            args.token_ids = true;
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            args.port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) {
            args.sessions = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-ane-cache") == 0) {
            args.ane_cache = false;
        } else if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) {
            g_verbose = true;
        }
    }
    return args;
}

static bool is_stop_token(int token, const Tokenizer& tokenizer) {
    return token == tokenizer.eos_id() || token == tokenizer.im_end_id();
}

static std::string format_prompt(Tokenizer& tokenizer, const std::string& prompt, bool enable_thinking) {
    std::vector<std::pair<std::string, std::string>> messages = {{"user", prompt}};
    if (tokenizer.has_chat_template()) {
        return tokenizer.apply_chat_template(messages, true, enable_thinking);
    }
    return prompt + "\n";
}

static std::string read_line_fd(int fd) {
    std::string line;
    char ch = 0;
    while (true) {
        ssize_t n = recv(fd, &ch, 1, 0);
        if (n <= 0) break;
        if (ch == '\n') break;
        line.push_back(ch);
        if (line.size() > (1u << 20)) break;
    }
    return line;
}

static void write_json_line(int fd, const nlohmann::json& payload) {
    std::string line = payload.dump();
    line.push_back('\n');
    const char* data = line.c_str();
    size_t left = line.size();
    while (left > 0) {
        ssize_t n = send(fd, data, left, 0);
        if (n <= 0) break;
        data += n;
        left -= (size_t)n;
    }
}

struct ServeRequest {
    int client_fd = -1;
    int id = 0;
    std::string prompt;
    std::string formatted_prompt;
    bool use_formatted_prompt = false;
    int max_tokens = 0;
    bool enable_thinking = false;
    bool return_token_ids = false;
    bool cache_chat_prefix = false;
    bool disable_cache = false;
    bool http = false;
    bool stream = false;
    bool include_usage = true;
    bool sse_started = false;
    bool cancelled = false;
    bool use_chat_messages = false;
    nlohmann::ordered_json chat_messages = nlohmann::ordered_json::array();
    nlohmann::ordered_json tools = nlohmann::ordered_json::array();
    std::vector<std::string> stop_sequences;
    std::string response_id;
    std::string visible_text;
    std::string stream_sent_text;
    std::string finish_reason = "stop";
    bool stop_matched = false;
    int sampled_token_count = 0;
    SamplingParams sampling = {};
    std::unique_ptr<Qwen35Model::Session> session;
    std::vector<int> prompt_tokens;
    std::vector<int> processed_tokens;
    std::unique_ptr<Qwen35Model::StateSnapshot> chat_snapshot;
    std::vector<int> chat_snapshot_tokens;
    std::vector<int> generated_tokens;
    float* logits = nullptr;
    int sampler_vocab = 0;
    int prompt_token_count = 0;
    int reused_prompt_tokens = 0;
    int prefill_tokens = 0;
    double prompt_tps = 0.0;
    double prefill_ms = 0.0;
    double ttft_ms = 0.0;
    Timer request_timer;
    Timer generation_timer;
    bool generation_timer_started = false;
};

struct ServeSessionSlot {
    std::unique_ptr<Qwen35Model::Session> session;
    std::vector<int> processed_tokens;
    std::unique_ptr<Qwen35Model::StateSnapshot> chat_snapshot;
    std::vector<int> chat_snapshot_tokens;
};

static nlohmann::json openai_error(const std::string& message) {
    return {{"error", {{"message", message}, {"type", "invalid_request_error"}}}};
}

static double reclaimable_headroom_gb() {
    FILE* pipe = popen("/usr/bin/memory_pressure -Q", "r");
    if (!pipe) return -1;
    char line[256];
    unsigned long long bytes = 0;
    int free_percent = -1;
    while (fgets(line, sizeof(line), pipe)) {
        unsigned long long found_bytes = 0;
        int found_percent = -1;
        if (sscanf(line, "The system has %llu", &found_bytes) == 1)
            bytes = found_bytes;
        if (sscanf(line, "System-wide memory free percentage: %d%%", &found_percent) == 1)
            free_percent = found_percent;
    }
    pclose(pipe);
    if (bytes == 0 || free_percent < 0) return -1;
    return (double)bytes * free_percent / 100.0 / (1024.0 * 1024.0 * 1024.0);
}

static nlohmann::json chat_chunk(const ServeRequest& req,
                                 const nlohmann::json& delta,
                                 const nlohmann::json& finish_reason = nullptr) {
    return {{"id", req.response_id}, {"object", "chat.completion.chunk"},
            {"created", std::time(nullptr)}, {"model", "qwen3.5-4b-ane"},
            {"choices", nlohmann::json::array({{{"index", 0}, {"delta", delta},
                                                {"finish_reason", finish_reason}}})}};
}

static bool flush_stream_text(ServeRequest& req, bool final) {
    if (!req.http || !req.stream || !req.sse_started ||
        (!req.tools.empty() && !final)) return true;
    size_t safe_length = req.visible_text.size();
    if (!final) {
        size_t reserve = 0;
        for (const auto& stop : req.stop_sequences) {
            if (!stop.empty()) reserve = std::max(reserve, stop.size() - 1);
        }
        safe_length = safe_length > reserve ? safe_length - reserve : 0;
    }
    std::string safe = req.visible_text.substr(0, safe_length);
    // Incomplete UTF-8 token pieces can temporarily decode as replacement
    // characters. Wait until the accumulated decode becomes stable.
    if (safe.find("\xef\xbf\xbd") != std::string::npos ||
        safe.rfind(req.stream_sent_text, 0) != 0) return true;
    std::string delta = safe.substr(req.stream_sent_text.size());
    if (delta.empty()) return true;
    if (!write_sse_data(req.client_fd, chat_chunk(req, {{"content", delta}}))) return false;
    req.stream_sent_text = std::move(safe);
    return true;
}

static void finish_request(Tokenizer& tokenizer, ServeRequest& req,
                           const char* error = nullptr, int http_status = 500) {
    if (req.http) {
        if (!req.cancelled) {
            if (error) {
                if (req.sse_started) {
                    write_sse_data(req.client_fd, openai_error(error));
                    write_sse_done(req.client_fd);
                } else {
                    write_http_json(req.client_fd, http_status, openai_error(error));
                }
            } else {
                ParsedToolCalls parsed;
                if (!req.tools.empty()) {
                    parsed = parse_qwen_tool_calls(req.visible_text, req.response_id);
                    for (const auto& call : parsed.calls) {
                        bool allowed = false;
                        for (const auto& tool : req.tools) {
                            if (tool.contains("function") && tool["function"].is_object() &&
                                tool["function"].value("name", "") ==
                                    call["function"].value("name", "")) allowed = true;
                        }
                        if (!allowed) { parsed.calls = nlohmann::json::array(); break; }
                    }
                }
                if (!parsed.calls.empty()) req.finish_reason = "tool_calls";
                nlohmann::json usage = {{"prompt_tokens", req.prompt_token_count},
                                        {"completion_tokens", req.sampled_token_count},
                                        {"total_tokens", req.prompt_token_count + req.sampled_token_count}};
                nlohmann::json cache = {{"reused_prompt_tokens", req.reused_prompt_tokens},
                                        {"prefill_tokens", req.prefill_tokens},
                                        {"hit", req.reused_prompt_tokens > 0},
                                        {"hit_ratio", req.prompt_token_count > 0
                                            ? (double)req.reused_prompt_tokens /
                                              req.prompt_token_count : 0.0}};
                if (req.stream) {
                    if (req.sse_started) {
                        if (parsed.calls.empty()) flush_stream_text(req, true);
                        else {
                            if (!parsed.content.empty())
                                write_sse_data(req.client_fd, chat_chunk(req, {{"content", parsed.content}}));
                            nlohmann::json deltas = nlohmann::json::array();
                            for (size_t i = 0; i < parsed.calls.size(); i++) {
                                auto item = parsed.calls[i];
                                item["index"] = i;
                                deltas.push_back(std::move(item));
                            }
                            write_sse_data(req.client_fd, chat_chunk(req, {{"tool_calls", deltas}}));
                        }
                        auto last = chat_chunk(req, nlohmann::json::object(), req.finish_reason);
                        last["ane_cache"] = cache;
                        if (req.include_usage) last["usage"] = usage;
                        write_sse_data(req.client_fd, last);
                        write_sse_done(req.client_fd);
                    }
                } else {
                    nlohmann::json message = {{"role", "assistant"},
                        {"content", parsed.calls.empty() ? nlohmann::json(req.visible_text)
                                                         : parsed.content.empty()
                                                             ? nlohmann::json(nullptr)
                                                             : nlohmann::json(parsed.content)}};
                    if (!parsed.calls.empty()) message["tool_calls"] = parsed.calls;
                    nlohmann::json response = {
                        {"id", req.response_id}, {"object", "chat.completion"},
                        {"created", std::time(nullptr)}, {"model", "qwen3.5-4b-ane"},
                        {"choices", nlohmann::json::array({{{"index", 0},
                            {"message", message}, {"finish_reason", req.finish_reason}}})},
                        {"usage", usage}, {"ane_cache", cache}};
                    write_http_json(req.client_fd, 200, response);
                }
            }
        }
        close(req.client_fd);
        req.client_fd = -1;
        return;
    }
    nlohmann::json out;
    out["id"] = req.id;
    out["ok"] = (error == nullptr);
    if (error) {
        out["error"] = error;
    } else {
        out["text"] = tokenizer.decode(req.generated_tokens);
        out["prompt_tokens"] = req.prompt_token_count;
        out["reused_prompt_tokens"] = req.reused_prompt_tokens;
        out["prefill_tokens"] = req.prefill_tokens;
        if (req.return_token_ids) out["generated_token_ids"] = req.generated_tokens;
        out["prompt_tps"] = req.prompt_tps;
        out["prefill_ms"] = req.prefill_ms;
        out["ttft_ms"] = req.ttft_ms;
        out["total_ms"] = req.request_timer.elapsed_ms();
        out["generation_tokens"] = (int)req.generated_tokens.size();
        out["generation_tps"] = req.generated_tokens.empty()
            ? 0.0
            : req.generated_tokens.size() / (req.generation_timer.elapsed_ms() / 1000.0);
    }
    write_json_line(req.client_fd, out);
    close(req.client_fd);
    req.client_fd = -1;
}

static bool parse_http_chat(const nlohmann::ordered_json& input,
                            ServeRequest& req, std::string& error) {
    if (!input.is_object() || !input.contains("messages") ||
        !input["messages"].is_array() || input["messages"].empty()) {
        error = "messages must be a nonempty array";
        return false;
    }
    if (input.contains("model") &&
        (!input["model"].is_string() || input["model"] != "qwen3.5-4b-ane")) {
        error = "unknown model";
        return false;
    }
    if (input.contains("n") && input["n"] != 1) {
        error = "only n=1 is supported";
        return false;
    }
    req.chat_messages = input["messages"];
    for (size_t i = 0; i < req.chat_messages.size(); i++) {
        auto& message = req.chat_messages[i];
        if (!message.is_object() || !message.contains("role") ||
            !message["role"].is_string()) {
            error = "each message needs a role";
            return false;
        }
        std::string role = message["role"].get<std::string>();
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            error = "unsupported message role";
            return false;
        }
        if (role == "system" && i != 0) {
            error = "system message must be first";
            return false;
        }
        if (!message.contains("content") || message["content"].is_null())
            message["content"] = "";
        if (message["content"].is_array()) {
            for (const auto& part : message["content"]) {
                if (!part.is_object() || !part.contains("text") ||
                    !part["text"].is_string()) {
                    error = "only text message parts are supported";
                    return false;
                }
            }
        } else if (!message["content"].is_string()) {
            error = "message content must be text";
            return false;
        }
        if (message.contains("tool_calls")) {
            if (role != "assistant" || !message["tool_calls"].is_array()) {
                error = "tool_calls must be on an assistant message";
                return false;
            }
            for (auto& call : message["tool_calls"]) {
                if (!call.is_object() || !call.contains("function") ||
                    !call["function"].is_object() ||
                    !call["function"].contains("name") ||
                    !call["function"]["name"].is_string()) {
                    error = "invalid tool call";
                    return false;
                }
                auto& function = call["function"];
                if (function.contains("arguments") && function["arguments"].is_string()) {
                    auto parsed = nlohmann::ordered_json::parse(
                        function["arguments"].get<std::string>(), nullptr, false);
                    if (parsed.is_discarded() || !parsed.is_object()) {
                        error = "tool call arguments must be a JSON object";
                        return false;
                    }
                    function["arguments"] = std::move(parsed);
                }
            }
        }
    }
    req.tools = nlohmann::ordered_json::array();
    if (input.contains("tools")) {
        if (!input["tools"].is_array()) {
            error = "tools must be an array";
            return false;
        }
        req.tools = input["tools"];
        for (const auto& tool : req.tools) {
            if (!tool.is_object() || tool.value("type", "") != "function" ||
                !tool.contains("function") || !tool["function"].is_object() ||
                !tool["function"].contains("name") ||
                !tool["function"]["name"].is_string()) {
                error = "invalid function tool definition";
                return false;
            }
        }
    }
    if (input.contains("tool_choice")) {
        const auto& choice = input["tool_choice"];
        if (choice == "none") req.tools = nlohmann::ordered_json::array();
        else if (choice == "auto" || choice == "required") { /* template decides */ }
        else if (choice.is_object() && choice.contains("function") &&
                 choice["function"].is_object() &&
                 choice["function"].contains("name") &&
                 choice["function"]["name"].is_string()) {
            std::string name = choice["function"]["name"].get<std::string>();
            nlohmann::ordered_json selected = nlohmann::ordered_json::array();
            for (const auto& tool : req.tools)
                if (tool["function"]["name"] == name) selected.push_back(tool);
            if (selected.empty()) {
                error = "selected tool is not defined";
                return false;
            }
            req.tools = std::move(selected);
        } else {
            error = "unsupported tool_choice";
            return false;
        }
    }
    if (input.contains("stop") && !input["stop"].is_null()) {
        if (input["stop"].is_string()) {
            req.stop_sequences.push_back(input["stop"].get<std::string>());
        } else if (input["stop"].is_array()) {
            for (const auto& stop : input["stop"]) {
                if (!stop.is_string()) { error = "stop must contain strings"; return false; }
                req.stop_sequences.push_back(stop.get<std::string>());
            }
        } else {
            error = "stop must be a string or array";
            return false;
        }
        if (req.stop_sequences.size() > 16 ||
            std::any_of(req.stop_sequences.begin(), req.stop_sequences.end(),
                        [](const std::string& value) { return value.empty() || value.size() > 256; })) {
            error = "invalid stop sequence";
            return false;
        }
    }
    req.max_tokens = input.value("max_completion_tokens", input.value("max_tokens", 128));
    if (req.max_tokens < 1 || req.max_tokens > 32768) {
        error = "max_tokens must be between 1 and 32768";
        return false;
    }
    req.stream = input.value("stream", false);
    req.include_usage = true;
    if (input.contains("stream_options") && input["stream_options"].is_object())
        req.include_usage = input["stream_options"].value("include_usage", true);
    req.enable_thinking = input.value("enable_thinking", false);
    req.cache_chat_prefix = input.value("cache_chat_prefix", true);
    if (input.contains("cache_control")) {
        if (!input["cache_control"].is_string() ||
            input["cache_control"] != "no_store") {
            error = "cache_control must be no_store";
            return false;
        }
        req.disable_cache = true;
        req.cache_chat_prefix = false;
    }
    req.sampling.temperature = input.value("temperature", 0.7f);
    req.sampling.top_p = input.value("top_p", 1.0f);
    req.sampling.top_k = input.value("top_k", 0);
    req.sampling.presence_penalty = input.value("presence_penalty", 0.0f);
    req.sampling.frequency_penalty = input.value("frequency_penalty", 0.0f);
    req.sampling.repetition_penalty = input.value("repeat_penalty", 1.0f);
    if (req.sampling.temperature < 0 || req.sampling.temperature > 2 ||
        req.sampling.top_p <= 0 || req.sampling.top_p > 1) {
        error = "invalid sampling parameters";
        return false;
    }
    req.use_chat_messages = true;
    return true;
}

static int cmd_serve(Qwen35Model& model, Tokenizer& tokenizer,
                     const Args& args, bool http_mode = false) {
    if (args.sessions < 1) {
        fprintf(stderr, "Error: --sessions must be >= 1\n");
        return 1;
    }
    if (args.port <= 0) {
        fprintf(stderr, "Error: --port must be > 0\n");
        return 1;
    }
    if (http_mode && args.sessions != 1) {
        fprintf(stderr, "Error: HTTP mode currently requires --sessions 1\n");
        return 1;
    }

    signal(SIGPIPE, SIG_IGN);

    std::mutex mu;
    std::condition_variable cv;
    bool stopping = false;
    std::vector<std::unique_ptr<ServeRequest>> pending;
    std::vector<std::unique_ptr<ServeRequest>> active;
    std::vector<ServeSessionSlot> available_sessions;
    std::atomic<uint64_t> cache_evictions{0};
    std::atomic<uint64_t> cancellations{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> cache_misses{0};
    for (int i = 0; i < args.sessions; i++) {
        auto session = model.create_session();
        if (!session) {
            fprintf(stderr, "Error: failed to allocate serve session %d\n", i + 1);
            return 1;
        }
        model.reset_session(*session);
        available_sessions.push_back({std::move(session), {}});
    }

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        fprintf(stderr, "socket failed: %s\n", strerror(errno));
        return 1;
    }
    int yes = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)args.port);
    if (bind(server_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "bind failed on port %d: %s\n", args.port, strerror(errno));
        close(server_fd);
        return 1;
    }
    if (listen(server_fd, 128) < 0) {
        fprintf(stderr, "listen failed: %s\n", strerror(errno));
        close(server_fd);
        return 1;
    }

    g_server_stop = 0;
    g_server_socket = server_fd;
    struct sigaction stop_action{};
    stop_action.sa_handler = request_server_stop;
    sigemptyset(&stop_action.sa_mask);
    sigaction(SIGTERM, &stop_action, nullptr);
    sigaction(SIGINT, &stop_action, nullptr);

    fprintf(stderr, "ANEon Engine %s listening on 127.0.0.1:%d with %d sessions\n",
            http_mode ? "http" : "serve", args.port, args.sessions);

    std::thread scheduler([&] {
        auto release_session = [&](ServeRequest& req) {
            if (req.http) {
                if (req.cancelled)
                    cancellations.fetch_add(1, std::memory_order_relaxed);
                if (req.disable_cache) {
                    model.reset_session(*req.session);
                    req.processed_tokens.clear();
                }
                if (!req.cache_chat_prefix || req.disable_cache) {
                    req.chat_snapshot.reset();
                    req.chat_snapshot_tokens.clear();
                }
                double headroom = reclaimable_headroom_gb();
                if ((req.chat_snapshot || !req.processed_tokens.empty()) &&
                    (headroom < 0 || headroom < 3.5)) {
                    auto fresh = model.create_session();
                    if (fresh) {
                        req.session = std::move(fresh);
                        req.processed_tokens.clear();
                        req.chat_snapshot.reset();
                        req.chat_snapshot_tokens.clear();
                        cache_evictions.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            available_sessions.push_back(
                {std::move(req.session), std::move(req.processed_tokens),
                 std::move(req.chat_snapshot), std::move(req.chat_snapshot_tokens)});
        };
        auto invalidate_session = [&](ServeRequest& req) {
            model.reset_session(*req.session);
            req.processed_tokens.clear();
            req.chat_snapshot.reset();
            req.chat_snapshot_tokens.clear();
        };
        while (true) {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return stopping || !pending.empty() || !active.empty(); });
            if (stopping && pending.empty() && active.empty()) break;

            while (!pending.empty() && !available_sessions.empty()) {
                auto req = std::move(pending.front());
                pending.erase(pending.begin());
                ServeSessionSlot slot = std::move(available_sessions.back());
                available_sessions.pop_back();
                req->session = std::move(slot.session);
                req->processed_tokens = std::move(slot.processed_tokens);
                req->chat_snapshot = std::move(slot.chat_snapshot);
                req->chat_snapshot_tokens = std::move(slot.chat_snapshot_tokens);
                if (req->disable_cache) invalidate_session(*req);
                active.push_back(std::move(req));
            }

            if (active.empty()) {
                continue;
            }

            auto batch = std::move(active);
            active.clear();
            lock.unlock();

            std::vector<std::unique_ptr<ServeRequest>> next_active;
            std::vector<int> decode_tokens;
            std::vector<int> decode_positions;

            for (auto& req : batch) {
                if (req->http && peer_disconnected(req->client_fd)) {
                    req->cancelled = true;
                    invalidate_session(*req);
                    finish_request(tokenizer, *req);
                    std::lock_guard<std::mutex> done_lock(mu);
                    release_session(*req);
                    continue;
                }
                if (!req->logits) {
                    std::string formatted;
                    try {
                        formatted = req->use_chat_messages
                            ? tokenizer.apply_chat_template(req->chat_messages, req->tools,
                                                            true, req->enable_thinking)
                            : req->use_formatted_prompt
                                ? req->formatted_prompt
                                : format_prompt(tokenizer, req->prompt, req->enable_thinking);
                        req->prompt_tokens = tokenizer.encode(formatted);
                    } catch (const std::exception& error) {
                        finish_request(tokenizer, *req, error.what(), 400);
                        std::lock_guard<std::mutex> done_lock(mu);
                        release_session(*req);
                        continue;
                    }
                    req->prompt_token_count = (int)req->prompt_tokens.size();
                    if (req->http && (req->prompt_token_count == 0 ||
                        (int64_t)req->prompt_token_count + req->max_tokens >
                            model.context_capacity())) {
                        std::string message = "context limit: prompt " +
                            std::to_string(req->prompt_token_count) + " + max_tokens " +
                            std::to_string(req->max_tokens) + " > capacity " +
                            std::to_string(model.context_capacity());
                        finish_request(tokenizer, *req, message.c_str(), 422);
                        std::lock_guard<std::mutex> done_lock(mu);
                        release_session(*req);
                        continue;
                    }
                    if (req->http && req->stream) {
                        req->sse_started = write_sse_headers(req->client_fd) &&
                            write_sse_data(req->client_fd,
                                           chat_chunk(*req, {{"role", "assistant"}}));
                        if (!req->sse_started) {
                            req->cancelled = true;
                            invalidate_session(*req);
                            finish_request(tokenizer, *req);
                            std::lock_guard<std::mutex> done_lock(mu);
                            release_session(*req);
                            continue;
                        }
                    }
                    req->sampler_vocab = std::min(model.vocab_size(), tokenizer.vocab_size());
                    Timer prefill_timer;
                    Timer heartbeat_timer;
                    std::function<bool()> should_cancel;
                    if (req->http) {
                        should_cancel = [&] {
                            if (peer_disconnected(req->client_fd)) req->cancelled = true;
                            if (!req->cancelled && req->stream &&
                                heartbeat_timer.elapsed_ms() >= 10000) {
                                if (!socket_send_all(req->client_fd, ": ping\n\n"))
                                    req->cancelled = true;
                                heartbeat_timer.reset();
                            }
                            return req->cancelled;
                        };
                    }
                    bool exact_prefix = !req->processed_tokens.empty() &&
                        req->processed_tokens.size() <= req->prompt_tokens.size() &&
                        std::equal(req->processed_tokens.begin(), req->processed_tokens.end(),
                                   req->prompt_tokens.begin());
                    if (!exact_prefix) {
                        bool saved_prefix = req->cache_chat_prefix && req->chat_snapshot &&
                            !req->chat_snapshot_tokens.empty() &&
                            req->chat_snapshot_tokens.size() <= req->prompt_tokens.size() &&
                            std::equal(req->chat_snapshot_tokens.begin(),
                                       req->chat_snapshot_tokens.end(), req->prompt_tokens.begin());
                        if (saved_prefix && model.restore_state(*req->session, *req->chat_snapshot)) {
                            req->processed_tokens = req->chat_snapshot_tokens;
                        } else {
                            invalidate_session(*req);
                        }
                    }
                    req->reused_prompt_tokens = (int)req->processed_tokens.size();
                    req->prefill_tokens = req->prompt_token_count - req->reused_prompt_tokens;
                    int checkpoint_len = 0;
                    if (req->cache_chat_prefix &&
                        (req->use_formatted_prompt || req->use_chat_messages)) {
                        size_t boundary = formatted.rfind("<|im_start|>assistant\n");
                        if (boundary != std::string::npos) {
                            auto prefix_ids = tokenizer.encode(formatted.substr(0, boundary));
                            if (prefix_ids.size() <= req->prompt_tokens.size() &&
                                std::equal(prefix_ids.begin(), prefix_ids.end(),
                                           req->prompt_tokens.begin())) {
                                checkpoint_len = (int)prefix_ids.size();
                            }
                        }
                    }
                    if (checkpoint_len >= req->reused_prompt_tokens &&
                        checkpoint_len < req->prompt_token_count && checkpoint_len > 0) {
                        if (checkpoint_len > req->reused_prompt_tokens) {
                            std::vector<int> to_checkpoint(
                                req->prompt_tokens.begin() + req->reused_prompt_tokens,
                                req->prompt_tokens.begin() + checkpoint_len);
                            req->logits = model.prefill(*req->session, to_checkpoint,
                                                       req->reused_prompt_tokens, should_cancel);
                        } else {
                            req->logits = req->session->logits;
                        }
                        if (req->logits) {
                            if (!req->chat_snapshot)
                                req->chat_snapshot = std::make_unique<Qwen35Model::StateSnapshot>();
                            model.save_state(*req->session, *req->chat_snapshot);
                            req->chat_snapshot_tokens.assign(req->prompt_tokens.begin(),
                                                             req->prompt_tokens.begin() + checkpoint_len);
                        }
                    }
                    if (req->logits || checkpoint_len == 0 ||
                        checkpoint_len < req->reused_prompt_tokens ||
                        checkpoint_len == req->prompt_token_count) {
                        int start = req->logits ? checkpoint_len : req->reused_prompt_tokens;
                        if (start < req->prompt_token_count) {
                            std::vector<int> suffix(req->prompt_tokens.begin() + start,
                                                    req->prompt_tokens.end());
                            req->logits = model.prefill(*req->session, suffix, start,
                                                       should_cancel);
                        } else {
                            req->logits = req->session->logits;
                        }
                    }
                    if (!req->logits) {
                        invalidate_session(*req);
                        finish_request(tokenizer, *req, req->cancelled ? nullptr : "prefill failed");
                        std::lock_guard<std::mutex> done_lock(mu);
                        release_session(*req);
                        continue;
                    }
                    req->processed_tokens = req->prompt_tokens;
                    req->prefill_ms = prefill_timer.elapsed_ms();
                    req->prompt_tps = req->prefill_tokens == 0
                        ? 0.0
                        : req->prefill_tokens / (req->prefill_ms / 1000.0);
                    if (req->http) {
                        (req->reused_prompt_tokens > 0 ? cache_hits : cache_misses)
                            .fetch_add(1, std::memory_order_relaxed);
                    }
                }

                if (req->http && peer_disconnected(req->client_fd)) {
                    req->cancelled = true;
                    invalidate_session(*req);
                    finish_request(tokenizer, *req);
                    std::lock_guard<std::mutex> done_lock(mu);
                    release_session(*req);
                    continue;
                }

                int limit = (req->max_tokens > 0) ? req->max_tokens : INT_MAX;
                bool done = false;
                if ((int)req->generated_tokens.size() >= limit) {
                    done = true;
                } else {
                    if (!req->generation_timer_started) {
                        req->generation_timer.reset();
                        req->generation_timer_started = true;
                    }
                    int next_token = sample_token(req->logits, req->sampler_vocab, req->sampling, req->generated_tokens);
                    if (req->http) req->sampled_token_count++;
                    if (is_stop_token(next_token, tokenizer)) {
                        done = true;
                    } else {
                        if (req->generated_tokens.empty()) {
                            req->ttft_ms = req->request_timer.elapsed_ms();
                        }
                        req->generated_tokens.push_back(next_token);
                        if (req->http) {
                            req->visible_text = tokenizer.decode(req->generated_tokens);
                            for (const auto& stop : req->stop_sequences) {
                                size_t at = req->visible_text.find(stop);
                                if (at != std::string::npos) {
                                    req->visible_text.resize(at);
                                    req->finish_reason = "stop";
                                    req->stop_matched = true;
                                    req->processed_tokens.clear();
                                    done = true;
                                    break;
                                }
                            }
                            if (!done && !flush_stream_text(*req, false)) {
                                req->cancelled = true;
                                invalidate_session(*req);
                                finish_request(tokenizer, *req);
                                std::lock_guard<std::mutex> done_lock(mu);
                                release_session(*req);
                                continue;
                            }
                        }
                        if (!done && (int)req->generated_tokens.size() < limit) {
                            decode_tokens.push_back(next_token);
                            decode_positions.push_back(req->prompt_token_count + (int)req->generated_tokens.size() - 1);
                        } else {
                            done = true;
                            if (req->http && req->finish_reason != "stop") req->finish_reason = "length";
                        }
                    }
                }

                if (done) {
                    if (req->http && !req->stop_matched &&
                        (int)req->generated_tokens.size() >= limit)
                        req->finish_reason = "length";
                    finish_request(tokenizer, *req);
                    std::lock_guard<std::mutex> done_lock(mu);
                    release_session(*req);
                } else {
                    next_active.push_back(std::move(req));
                }
            }

            if (!next_active.empty()) {
                bool decode_ok = true;
                if (next_active.size() == 1) {
                    auto& req = next_active[0];
                    req->logits = model.forward(*req->session, decode_tokens[0], decode_positions[0]);
                    decode_ok = (req->logits != nullptr);
                    if (decode_ok) req->processed_tokens.push_back(decode_tokens[0]);
                } else {
                    std::vector<Qwen35Model::Session*> sessions;
                    sessions.reserve(next_active.size());
                    for (auto& req : next_active) sessions.push_back(req->session.get());
                    decode_ok = model.forward_batch(sessions.data(), decode_tokens.data(), decode_positions.data(), (int)next_active.size());
                    if (decode_ok) {
                        for (size_t i = 0; i < next_active.size(); i++) {
                            next_active[i]->logits = next_active[i]->session->logits;
                            next_active[i]->processed_tokens.push_back(decode_tokens[i]);
                        }
                    } else {
                        // A failed batch may have modified some recurrent states;
                        // sequential retry on those states would double-apply tokens.
                        fprintf(stderr, "Batched decode failed; invalidating affected sessions\n");
                        for (auto& req : next_active) req->logits = nullptr;
                    }
                }

                std::lock_guard<std::mutex> done_lock(mu);
                for (auto& req : next_active) {
                    if (!req->session) continue;
                    if (!req->logits) {
                        invalidate_session(*req);
                        finish_request(tokenizer, *req, "generation failed");
                        release_session(*req);
                        continue;
                    }
                    active.push_back(std::move(req));
                }
            }

            cv.notify_all();
        }
    });
    // Join the scheduler before destroying the model and its reusable sessions.

    uint64_t http_request_id = 0;
    while (true) {
        int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd < 0) {
            if (g_server_stop) break;
            fprintf(stderr, "accept failed: %s\n", strerror(errno));
            continue;
        }

        if (http_mode) {
            HttpRequest http = read_http_request(client_fd);
            if (http.error_status) {
                write_http_json(client_fd, http.error_status, openai_error(http.error));
                close(client_fd);
                continue;
            }
            size_t query = http.path.find('?');
            if (query != std::string::npos) http.path.resize(query);
            if (http.method == "GET" && http.path == "/health") {
                size_t queued_requests = 0;
                bool session_busy = false;
                {
                    std::lock_guard<std::mutex> lock(mu);
                    queued_requests = pending.size();
                    session_busy = available_sessions.empty();
                }
                write_http_json(client_fd, 200,
                    {{"status", "ok"}, {"model", "qwen3.5-4b-ane"},
                     {"context_capacity", model.context_capacity()}, {"sessions", 1},
                     {"queued_requests", queued_requests}, {"session_busy", session_busy},
                     {"cache_evictions", cache_evictions.load()},
                     {"cancellations", cancellations.load()},
                     {"cache_hits", cache_hits.load()},
                     {"cache_misses", cache_misses.load()}});
                close(client_fd);
                continue;
            }
            if (http.method == "GET" && http.path == "/v1/models") {
                write_http_json(client_fd, 200,
                    {{"object", "list"}, {"data", nlohmann::json::array({
                        {{"id", "qwen3.5-4b-ane"}, {"object", "model"},
                         {"created", 0}, {"owned_by", "ANEon Engine"},
                         {"context_window", model.context_capacity()}}
                    })}});
                close(client_fd);
                continue;
            }
            if (http.method == "POST" && http.path == "/shutdown") {
                write_http_json(client_fd, 200, {{"status", "shutting_down"}});
                close(client_fd);
                {
                    std::lock_guard<std::mutex> lock(mu);
                    stopping = true;
                }
                cv.notify_all();
                break;
            }
            if (http.method != "POST" || http.path != "/v1/chat/completions") {
                write_http_json(client_fd, 404, openai_error("unknown endpoint"));
                close(client_fd);
                continue;
            }
            auto input = nlohmann::ordered_json::parse(http.body, nullptr, false);
            if (input.is_discarded()) {
                write_http_json(client_fd, 400, openai_error("invalid JSON body"));
                close(client_fd);
                continue;
            }
            auto req = std::make_unique<ServeRequest>();
            req->http = true;
            req->client_fd = client_fd;
            req->response_id = "chatcmpl-ane-" + std::to_string(std::time(nullptr)) +
                               "-" + std::to_string(++http_request_id);
            std::string error;
            try {
                if (!parse_http_chat(input, *req, error)) {
                    write_http_json(client_fd, 400, openai_error(error));
                    close(client_fd);
                    continue;
                }
            } catch (const std::exception& exception) {
                write_http_json(client_fd, 400, openai_error(exception.what()));
                close(client_fd);
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mu);
                pending.push_back(std::move(req));
            }
            cv.notify_all();
            continue;
        }

        std::string line = read_line_fd(client_fd);
        if (line.empty()) {
            close(client_fd);
            continue;
        }

        nlohmann::json in = nlohmann::json::parse(line, nullptr, false);
        if (!in.is_discarded() && in.contains("shutdown") &&
            in["shutdown"].is_boolean() && in["shutdown"].get<bool>()) {
            write_json_line(client_fd, {{"ok", true}, {"shutdown", true}});
            close(client_fd);
            {
                std::lock_guard<std::mutex> lock(mu);
                stopping = true;
            }
            cv.notify_all();
            break;
        }
        bool has_prompt = !in.is_discarded() && in.contains("prompt") && in["prompt"].is_string();
        bool has_formatted = !in.is_discarded() && in.contains("formatted_prompt") &&
            in["formatted_prompt"].is_string();
        if (has_prompt == has_formatted) {
            write_json_line(client_fd, {{"ok", false}, {"error", "invalid request"}});
            close(client_fd);
            continue;
        }

        auto req = std::make_unique<ServeRequest>();
        req->client_fd = client_fd;
        req->id = in.value("id", 0);
        req->prompt = in.value("prompt", std::string());
        req->use_formatted_prompt = has_formatted;
        if (has_formatted) req->formatted_prompt = in["formatted_prompt"].get<std::string>();
        req->max_tokens = in.value("max_tokens", args.max_tokens);
        req->enable_thinking = in.value("enable_thinking", args.enable_thinking);
        req->return_token_ids = in.value("return_token_ids", false);
        req->cache_chat_prefix = in.value("cache_chat_prefix", false);
        req->sampling.temperature = in.value("temp", args.temperature);
        req->sampling.repetition_penalty = in.value("repeat_penalty", args.repetition_penalty);
        req->sampling.presence_penalty = in.value("presence_penalty", args.presence_penalty);
        req->sampling.frequency_penalty = in.value("frequency_penalty", args.frequency_penalty);
        req->sampling.top_k = in.value("top_k", args.top_k);
        req->sampling.top_p = in.value("top_p", args.top_p);

        {
            std::lock_guard<std::mutex> lock(mu);
            pending.push_back(std::move(req));
        }
        cv.notify_all();
    }

    if (g_server_stop) {
        std::lock_guard<std::mutex> lock(mu);
        stopping = true;
        cv.notify_all();
    }
    int fd_to_close = (int)g_server_socket;
    g_server_socket = -1;
    if (fd_to_close >= 0) close(fd_to_close);
    scheduler.join();
    return 0;
}

static int cmd_generate(LLMModel& model, Tokenizer& tokenizer,
                        DraftModelContext* draft, const Args& args) {
    LOG("Prompt: \"%s\"\n", args.prompt);

    SamplingParams sampling;
    sampling.temperature = args.temperature;
    sampling.repetition_penalty = args.repetition_penalty;
    sampling.presence_penalty = args.presence_penalty;
    sampling.frequency_penalty = args.frequency_penalty;
    sampling.top_k = args.top_k;
    sampling.top_p = args.top_p;

    GenerationResponse last{};
    bool first = true;
    stream_generate(model, tokenizer, std::string(args.prompt),
        args.max_tokens, args.enable_thinking, sampling,
        [&](const GenerationResponse& r) {
            if (r.token == -1) {
                last = r;
                return;
            }
            if (!r.text.empty()) {
                if (first) { fprintf(stderr, "==========\n"); first = false; }
                fprintf(stderr, "%s", r.text.c_str());
            }
            last = r;
        }, draft);

    fprintf(stderr, "\n==========\n");
    fprintf(stderr, "Prompt: %d tokens, %.3f tokens-per-sec\n",
            last.prompt_tokens, last.prompt_tps);
    fprintf(stderr, "Generation: %d tokens, %.3f tokens-per-sec\n",
            last.generation_tokens, last.generation_tps);
    return 0;
}

static int cmd_chat(LLMModel& model, Tokenizer& tokenizer,
                    DraftModelContext* draft, const Args& args) {
    std::vector<std::pair<std::string, std::string>> messages;
    char buf[4096];

    while (true) {
        fprintf(stderr, ">>> ");
        if (!fgets(buf, sizeof(buf), stdin)) {
            // EOF (Ctrl-D)
            fprintf(stderr, "\n");
            break;
        }

        // Strip trailing newline
        size_t len = strlen(buf);
        if (len > 0 && buf[len - 1] == '\n') buf[len - 1] = '\0';

        // Skip empty input
        if (buf[0] == '\0') continue;

        // Exit commands
        if (strcmp(buf, "/bye") == 0 || strcmp(buf, "/exit") == 0) break;

        // Add user message
        messages.push_back({"user", std::string(buf)});

        // Reset model state and generate with full history
        model.reset();
        if (draft && draft->model) draft->model->reset();

        SamplingParams sampling;
        sampling.temperature = args.temperature;
        sampling.repetition_penalty = args.repetition_penalty;
        sampling.presence_penalty = args.presence_penalty;
        sampling.frequency_penalty = args.frequency_penalty;
        sampling.top_k = args.top_k;
        sampling.top_p = args.top_p;

        std::string assistant_text;
        GenerationResponse last{};
        stream_generate(model, tokenizer, messages,
            args.max_tokens, args.enable_thinking, sampling,
            [&](const GenerationResponse& r) {
                if (r.token == -1) {
                    last = r;
                    return;
                }
                if (!r.text.empty()) {
                    fprintf(stderr, "%s", r.text.c_str());
                    assistant_text += r.text;
                }
                last = r;
            }, draft);

        fprintf(stderr, "\n");

        // Add assistant response to history
        messages.push_back({"assistant", assistant_text});

        fprintf(stderr, "[%d prompt tokens, %.1f t/s | %d gen tokens, %.1f t/s]\n\n",
                last.prompt_tokens, last.prompt_tps,
                last.generation_tokens, last.generation_tps);
    }

    return 0;
}

static int cmd_convert(const Args& args) {
    std::string model_dir = args.model_dir;

    // Discover all safetensors files (single-file or sharded) and convert them.
    auto weights = ModelWeights::open(model_dir);
    if (!weights) {
        fprintf(stderr, "Error: failed to load model weights in %s\n", model_dir.c_str());
        return 1;
    }

    std::string output_dir = model_dir + "/ane_weights";

    Timer timer;
    int written = weights->write_ane_blobs(output_dir);
    double elapsed = timer.elapsed_ms();

    if (written < 0) {
        fprintf(stderr, "Error: conversion failed\n");
        return 1;
    }

    fprintf(stderr, "Done in %.1f ms\n", elapsed);
    return 0;
}

int main(int argc, char* argv[]) {
    void* pool = objc_autoreleasePoolPush();
    srand48(time(nullptr));
    setbuf(stdout, nullptr);

    // Need at least a subcommand
    if (argc < 2) {
        print_usage(argv[0]);
        objc_autoreleasePoolPop(pool);
        return 1;
    }

    // Check for --help before subcommand
    if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        print_usage(argv[0]);
        objc_autoreleasePoolPop(pool);
        return 0;
    }

    // Determine subcommand
    const char* subcmd = argv[1];
    bool is_generate = (strcmp(subcmd, "generate") == 0);
    bool is_chat = (strcmp(subcmd, "chat") == 0);
    bool is_convert = (strcmp(subcmd, "convert") == 0);
    bool is_tokenize = (strcmp(subcmd, "tokenize") == 0);
    bool is_serve = (strcmp(subcmd, "serve") == 0);
    bool is_http = (strcmp(subcmd, "http") == 0);

    if (!is_generate && !is_chat && !is_convert && !is_tokenize && !is_serve && !is_http) {
        fprintf(stderr, "Unknown subcommand: %s\n\n", subcmd);
        print_usage(argv[0]);
        objc_autoreleasePoolPop(pool);
        return 1;
    }

    // Parse args after subcommand
    Args args = parse_args(argc, argv, 2);

    if (!args.model_dir) {
        fprintf(stderr, "Error: --model is required\n\n");
        print_usage(argv[0]);
        objc_autoreleasePoolPop(pool);
        return 1;
    }

    // convert doesn't need model/tokenizer loading
    if (is_convert) {
        int ret = cmd_convert(args);
        objc_autoreleasePoolPop(pool);
        return ret;
    }
    if (is_tokenize) {
        Tokenizer tokenizer;
        if (!tokenizer.init(args.model_dir)) {
            objc_autoreleasePoolPop(pool);
            return 1;
        }
        std::string formatted = format_prompt(tokenizer, args.prompt, args.enable_thinking);
        std::vector<int> ids = tokenizer.encode(formatted);
        if (args.token_ids) {
            printf("%s\n", nlohmann::json(ids).dump().c_str());
        } else {
            printf("%zu\n", ids.size());
        }
        objc_autoreleasePoolPop(pool);
        return 0;
    }

    LOG("=== ANEon Engine: Apple Neural Engine LLM Inference ===\n");
    LOG("Model: %s\n", args.model_dir);
    if (args.draft_model_dir) LOG("Draft model: %s\n", args.draft_model_dir);
    LOG("Mode: %s\n", is_chat ? "chat" : (is_http ? "http" : (is_serve ? "serve" : "generate")));
    LOG("Temperature: %.2f, Max tokens: %d\n", args.temperature, args.max_tokens);
    LOG("ANE compile cache: %s\n", args.ane_cache ? "enabled" : "disabled");

    // Load model + tokenizer
    std::unique_ptr<LLMModel> model;
    Tokenizer tokenizer;
    std::unique_ptr<LLMModel> draft_model;
    Tokenizer draft_tokenizer;
    DraftModelContext draft_ctx{};
    try {
        auto result = load(args.model_dir, args.ane_cache);
        model = std::move(result.first);
        tokenizer = std::move(result.second);
        if (args.draft_model_dir) {
            auto draft_result = load(args.draft_model_dir, args.ane_cache);
            draft_model = std::move(draft_result.first);
            draft_tokenizer = std::move(draft_result.second);
            draft_ctx.model = draft_model.get();
            draft_ctx.tokenizer = &draft_tokenizer;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        objc_autoreleasePoolPop(pool);
        return 1;
    }

    int ret;
    DraftModelContext* draft_ptr = draft_ctx.model ? &draft_ctx : nullptr;
    if (is_chat) {
        ret = cmd_chat(*model, tokenizer, draft_ptr, args);
    } else if (is_serve || is_http) {
        auto* qwen35 = dynamic_cast<Qwen35Model*>(model.get());
        if (!qwen35) {
            fprintf(stderr, "Error: serve currently supports Qwen3.5 models only\n");
            ret = 1;
        } else {
            ret = cmd_serve(*qwen35, tokenizer, args, is_http);
        }
    } else {
        ret = cmd_generate(*model, tokenizer, draft_ptr, args);
    }

    objc_autoreleasePoolPop(pool);
    return ret;
}
