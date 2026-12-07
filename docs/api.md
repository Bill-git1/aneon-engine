# HTTP API

Start the resident service with scripts/run_aneon.sh or build/aneon http --model PATH --sessions 1 --port 8088 after setting the cache and runtime environment. The service binds 127.0.0.1. The tested default launcher allocates 6,144 context tokens.

## Endpoints

| Method | Path | Result |
| --- | --- | --- |
| GET | /health | Status, model, context capacity, one-session availability, queue depth, cache hits/misses/evictions and cancellations |
| GET | /v1/models | OpenAI-style model list with qwen3.5-4b-ane |
| POST | /v1/chat/completions | Non-streaming JSON or streaming SSE chat response |
| POST | /shutdown | Gracefully stop the local service after queued work drains |

A minimal request:

~~~sh
curl --fail http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-ane","messages":[{"role":"user","content":"Reply with PING."}],"max_tokens":16,"temperature":0}'
~~~

The response contains choices, finish_reason, usage.prompt_tokens, usage.completion_tokens and usage.total_tokens. The extra ane_cache object reports reused_prompt_tokens, prefill_tokens, hit and hit_ratio. This extension can be ignored by ordinary OpenAI-compatible clients.

Streaming is enabled with stream: true. The server sends text deltas as SSE data frames, a final usage frame and data: [DONE]. stream_options.include_usage can control the usage frame. Closing the client connection cancels active prefill or generation and invalidates partial session state.

~~~sh
curl -N http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-ane","messages":[{"role":"user","content":"Count to five."}],"max_tokens":32,"stream":true}'
~~~

The server accepts text messages with system, user, assistant and tool roles through the Qwen chat template. It accepts OpenAI-style function tools and assistant tool_calls. When Qwen emits a supported tool call, the response has a structured tool_calls array and finish_reason tool_calls. The client executes the tool and sends its result in a later tool message. Tool-call SSE deltas are emitted at completion of the model's tool-call text rather than incrementally per argument fragment.

Supported request controls include max_tokens, temperature, top_p, top_k, presence_penalty, frequency_penalty, repeat_penalty, stop, stream, stream_options, tools, tool_choice and cache_control: no_store. A stop sequence can be one string or an array of at most 16 strings. Unsupported content types and invalid request shapes return an error. The prompt token count plus max_tokens must not exceed context_capacity; an oversized request returns HTTP 422 with the counts.

Single-session queuing preserves model residency but a long request can delay later requests. The server has no remote authentication and is intentionally loopback-only. It is not a drop-in implementation of every OpenAI API endpoint; embeddings, images, audio and multi-user concurrency are outside v0.1.0.

The monitored integration harness is scripts/validate_http_api.py. Its 25 behavior checks include streaming, tool calls, stop sequences, prefix invalidation, cancellation, queueing and clean shutdown. It uses the project-local Qwen checkpoint and external-SSD benchmark directory.
