# HTTP server

`python -m simpleloop.launch_server` serves a model over HTTP with OpenAI's chat and completions APIs, plus a native `/generate` endpoint in the shape of SGLang's.

## Quick start

```bash
pip install -e ".[server]"      # uvicorn, uvloop, httptools
python -m simpleloop.launch_server --model-path nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --max-loops 4 --port 30000
```

```bash
curl http://127.0.0.1:30000/v1/completions -H "Content-Type: application/json" -d '{
  "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0, "num_loops": 4
}'
```

OpenAI's clients work against `/v1`; fields beyond OpenAI's go in `extra_body`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="none")
stream = client.completions.create(
    model="NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
    prompt="The capital of France is",
    max_tokens=64,
    stream=True,
    extra_body={"num_loops": 2},
)
for chunk in stream:
    print(chunk.choices[0].text, end="")
```

**Chat** needs a chat template. `client.chat.completions.create(model=..., messages=[...])` works when the checkpoint's tokenizer has one (Nanbeige4.2-3B and Inkling-2-Mini do). Dory1.0's tokenizer has none: the chat endpoint then answers 400 `no_chat_template` until the server is started with `--chat-template FILE`.

- Every field of [`ServerArgs`](../reference/server_args.md) is a flag of the launcher: `max_running_requests` is `--max-running-requests`, a boolean such as `disable_radix_cache` is the switch `--disable-radix-cache` (and `--no-...` turns a default-on field off). The launcher's own flags (`--host`, `--port`, `--served-model-name`, `--api-key`, ...) are listed [there](../reference/server_args.md#http-server) too.
- The server listens on `127.0.0.1` unless `--host` says otherwise.
- `/health` answers 503 with `{"status": "starting"}` while the weights load and the CUDA graphs are captured, and 200 from then on.

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completions: the messages go through the checkpoint's chat template (`--chat-template FILE` replaces it) |
| `POST /v1/completions` | OpenAI completions: `prompt` is a string, a list of strings, a list of token ids or a list of such lists |
| `POST /generate` | native: `text` or `input_ids` in, `text`, `output_ids` and `meta_info` out ([below](#native-generate)) |
| `GET /v1/models` | the served model and its context length |
| `GET /health` | 200 once the engine is ready; 503 while it starts, after it failed and during shutdown |
| `GET /get_model_info` | model class, context length, trained and maximal depth, KV policy, end-of-turn token ids; with a depth head, its settings (`depth_head`) |
| `GET /get_server_info` | the server's arguments, the engine's limits, the scheduler's counters |
| `GET /metrics` | the same counters in Prometheus' text format |

Without `stream`, the answer is one JSON object. With `"stream": true` it is a stream of server-sent events, one per scheduler step in which the request gained tokens, ended by `data: [DONE]`.

## Request fields

A field that the engine implements is validated and used. A field that it does not implement is **refused with a 400 that names it**, unless it carries the value that means "off" (`null`, or the neutral value in the last table). Nothing else is accepted and then ignored, except `user`.

**OpenAI's fields, both endpoints unless noted:**

| Field | Notes |
|---|---|
| `model` | optional; if given it must be the served name (404 `model_not_found` otherwise) |
| `messages` (chat) | roles and string contents as the chat template takes them; content parts of type `text` are joined. A model that takes images (Inkling 2 Mini) also takes `image_url` parts: data URLs, or local files under `--allowed-local-media-path` ([Image inputs](multimodal.md#over-http)); with images, the parts go to the template one by one. Other part types are refused |
| `prompt` (completions) | text or token ids; several prompts give several choices |
| `max_tokens`, `max_completion_tokens` (chat) | the output budget. Default: what the context leaves for chat, 16 for completions (OpenAI's default). A budget beyond what the context leaves a prompt is cut to that, prompt by prompt (a short prompt beside a long one keeps its budget) |
| `temperature`, `top_p` | `temperature: 0` is greedy decoding |
| `n` | samples per prompt, at most 128; they share the prompt's KV through the prefix cache |
| `stop` | up to 16 stop strings ([below](#stop-strings)) |
| `stream`, `stream_options` | `include_usage`: a last event with the request's usage. `continuous_usage_stats`: every event carries its choice's token counts |
| `logprobs` | chat: `true` returns each output token's log-probability (`top_logprobs` must stay 0: alternatives are not returned). Completions: `0` returns the same |
| `user` | accepted; it changes nothing |

**Extensions** (with OpenAI's client: `extra_body`):

| Field | Notes |
|---|---|
| `num_loops` | this request's depth, within the checkpoint's trained range and the server's `max_loops` ([Loop depth](loop_depth.md)); requests of different depths share batches. `"auto"`: the server's depth head chooses it from the prompt ([automatic depth](loop_depth.md#automatic-depth-num_loopsauto)); a server without a head answers 400 |
| `kv_policy` | accepted only when it names the policy the server runs: the policy sizes the KV pool, so it is chosen at start-up (`--kv-policy`) |
| `top_k`, `min_p`, `stop_token_ids`, `ignore_eos` | as in [sampling parameters](../reference/sampling_params.md) |
| `skip_special_tokens` | default `true`: special tokens are left out of the text |
| `add_generation_prompt`, `chat_template_kwargs` (chat) | passed to the chat template (the tokenizer's own arguments, such as `truncation`, are refused) |
| `add_special_tokens` (completions) | default `true`: the tokenizer adds its special tokens to a text prompt |

**Refused unless neutral:**

| Field | Accepted value | Why |
|---|---|---|
| `seed` | `null` | sampling uses the server's seed (`--seed`) |
| `frequency_penalty`, `presence_penalty` | `0` | not implemented |
| `repetition_penalty` | `1` | not implemented |
| `logit_bias` | `{}` | not implemented |
| `top_logprobs` | `0` | the engine returns the sampled token's log-probability only |
| `response_format` | `{"type": "text"}` | constrained output is not implemented |
| `tools`, `functions` | `[]` | tool calling is not implemented (`tool_choice` / `function_call`: `"none"` or `"auto"`) |
| `echo`, `suffix` | `false`, `""` | not implemented |
| `best_of` (completions) | the value of `n` | not implemented |
| `parallel_tool_calls` | `true` or `false` | tool calling is not implemented |
| `min_tokens` | `0` | not implemented |
| `store` | `false` | not implemented |
| `modalities` | `["text"]` | not implemented |
| any other field | — | refused by name |

## What comes back

The responses are OpenAI's objects (`chat.completion`, `chat.completion.chunk`, `text_completion`) with a few additions:

- `usage.prompt_tokens_details.cached_tokens`: prompt tokens served from the prefix cache, counted once per prompt as `prompt_tokens` is. With `n > 1` a prompt counts the fewest cached tokens any of its samples got: the other samples reuse the KV that one computed, which is not a cache hit of the prompt.
- `loop_schedule` (responses without `stream`), in each choice: the depth and KV policy that produced its tokens ([the loop schedule record](loop_depth.md#the-loop-schedule-record)); for a `num_loops: "auto"` request also `auto.scores`, the depth head's continue-scores. At the top level: the record every choice shares, `null` when they differ (`num_loops: "auto"` with several prompts).
- `stop_reason` beside `finish_reason: "stop"`: the stop string that matched, or the id of the stop token.

`finish_reason` is `"stop"` (an end-of-turn token, one of `stop_token_ids`, or a stop string) or `"length"` (the output budget or the context limit).

**Text** is the detokenizer's incremental output with special tokens skipped. A stream's pieces concatenate to exactly the text the same request returns without `stream`. When tokenizers' streaming decoder refuses a token ("Invalid prefix encountered", for instance a byte-fallback token after an incomplete UTF-8 character, which sampling at temperature 1 can produce), the detokenizer starts a new stream at that token, seeded with the last ids that produced text, so the text goes on and a decoder that strips a leading space (sentencepiece) keeps it. This differs from `Engine.generate`, whose `text` is the plain decoding of `output_ids` with special tokens included.

**Log-probabilities.** Each token's text (chat: `token`; completions: an entry of `tokens`) is what the detokenizer gave for that token, so the tokens concatenate to the text: a word's leading space belongs to its token, a character whose UTF-8 bytes span several tokens comes with the token that completes it (the tokens before give `""`), and a skipped special token gives `""`. Chat's `bytes` are the UTF-8 bytes of that text, not the token's raw bytes. `text_offset` (completions) is each token's position in the choice's text; over a stream it counts on from event to event.

**End of turn.** A request ends at the eos ids of `config.json`, of `generation_config.json` and at the tokenizer's eos token, unless it sets `ignore_eos`.

### Stop strings

Stop strings are matched on the text, token by token, so they may span token boundaries. The stop string itself is not returned. While streaming, text that could still become a stop string is held back until the next tokens decide, so nothing has to be taken back. A match ends the request and aborts it in the engine. The output's token ids, log-probabilities and `usage.completion_tokens` end with the token that completes the stop string, also when a step gained several tokens (speculative decoding). The response waits for the engine's end of the request, one or two scheduler steps later, so its `cached_tokens` and loop record are complete; a stream sends the text at once and ends with one more event that carries `finish_reason` (and, for `/generate`, the final `meta_info`).

### Native `/generate`

```bash
curl http://127.0.0.1:30000/generate -d '{"text": "The capital of France is",
  "sampling_params": {"max_new_tokens": 16, "temperature": 0, "num_loops": 2}}'
```

- **Request:** `text` (a string or a list) or `input_ids` (a list of token ids or a list of lists), `sampling_params` (the fields of [`SamplingParams`](../reference/sampling_params.md), plus `stop` and `skip_special_tokens`), `stream`, and for a model that takes images `image_data` (one entry per prompt; for a single prompt its image or list of images, whatever `n`; [Image inputs](multimodal.md#over-http)).
- **Response:** `{"text", "output_ids", "meta_info"}`, a list of them for a list of prompts or `n > 1`. `meta_info` has `id`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `finish_reason` (`{"type": "stop", "matched": ...}` or `{"type": "length", "length": ...}` with the prompt's budget), `loop_schedule`, and `output_token_logprobs` with `return_logprob`.
- **Stream:** each event has the text so far (cumulative, as SGLang's), the token ids added since the last event, and `meta_info` with the counts so far; `finish_reason` is `null` until the last event. A client that reads slower than the engine generates gets fewer events, each with the tokens of several steps.

## Cancellation and limits

- **A client that disconnects cancels its request.** A waiting request leaves the queue at once (those of a loop turn together, in one pass over the queue: 4,000 of 8,000 waiting took 9 ms, 1.4 s before, TML on B200); a decoding one ends with the step in flight, and its KV and request slot are free again within two scheduler steps (with `depth_schedule="carry"`, a request in the middle of a token ends when that token does: [mixed-stage steps](loop_depth.md#mixed-stage-steps-depth_schedule)). Its prompt stays in the prefix cache like a finished request's.
- **Queue bound.** Up to `max_running_requests` requests decode at once; `--max-queued-requests` more may wait (default: 16 × `max_running_requests`). A request beyond that is answered 429 with `Retry-After: 1`; one that asks for more samples (`n` × prompts) than the server could ever hold, 400. Waiting requests cost a step no host time: the engine's loop looks for tokens to hand over only at requests that took a request row (`Scheduler.admit_hook`), and an admission rebuilds only the head of the queue it looked at (both used to go over the whole queue at every step; 10,000 waiting: 1.5 and 1 ms, CPU).
- **Context.** A prompt that leaves no room for one output token is refused (400 `context_length_exceeded`).
- **Vocabulary.** A prompt's token ids, given as ids or produced by the server's tokenizer or chat template, must index the model's input embedding: an id outside it is refused (400), which also catches a tokenizer that does not match the checkpoint (`--tokenizer-path`, added tokens).
- **Shutdown.** On SIGINT / SIGTERM the server stops accepting, lets running requests finish for `--timeout-graceful-shutdown` seconds (30), then aborts what is left: a stream then ends with an `error` event and `[DONE]`, a request without a stream with a 503.
- **Errors** have OpenAI's shape: `{"error": {"message", "type", "param", "code"}}`. 400 a bad or unsupported field, 401 a wrong API key, 404 an unknown model or path, 405 a wrong method for the path, 413 a body over 64 MiB, 429 the queue bound, 500 an engine or server failure, 503 starting or shutting down.

## Metrics

`GET /metrics` gives the counters below in Prometheus' text format (prefix `simpleloop_`; counters end in `_total`); `GET /get_server_info` gives the same numbers as JSON (`stats` for the engine, `http` for the front) beside the server's arguments and the engine's limits.

| Counters | Meaning |
|---|---|
| `requests`, `finished`, `aborted`, `errors` | engine requests: taken in, ended by themselves, cancelled, refused or failed |
| `prompt_tokens`, `completion_tokens`, `cached_tokens` | tokens of the requests that ended; `cached_tokens` came from the prefix cache |
| `steps`, `busy_seconds`, `engine_cpu_seconds` | scheduler steps, the time inside them, the CPU time of the scheduler's thread |
| `running`, `waiting`, `kv_free_tokens`, `kv_cached_tokens` (gauges) | the scheduler's queues and the KV pool, after the last step |
| `retractions`, `kv_truncations`, `burst_requests` | requests retracted for KV; requests ended early (`finish_reason` `length`) because the KV pool held no more of them, alone; requests scheduled as part of a backlog ([How it runs](#how-it-runs)) |
| `intake_delay_seconds`, `pipe_delay_seconds` / `pipe_messages`, `http_front_handover_seconds` / `http_front_steps` | hand-over delays, summed: a request from the front to the scheduler loop (it waits for the step in flight); a step's tokens through the pipe; from the pipe's thread to the event loop |
| `longest_step_seconds`, `longest_step_at`, `longest_handover_seconds`, `pipe_longest_delay_seconds`, `http_front_longest_lag_seconds` (gauges) | stalls: the longest scheduler step and its number, the longest hand-over, the longest time the event loop was kept busy |
| `gc_seconds`, `gc_longest_pause_seconds`, `http_front_gc_seconds`, `http_front_gc_longest_pause_seconds` | time in garbage collections, engine process and front |
| `http_requests`, `http_refused_429`, `http_errors_4xx`, `http_errors_5xx`, `http_disconnects`, `open_streams` (gauge), `http_front_cpu_seconds` | HTTP requests by outcome, clients that went away, streams open now, the event loop's CPU time |

## How it runs

```text
 clients ── HTTP ──▶  front (asyncio, the server's process)        engine (a process of its own)
                      tokenizer, validation        ── requests ──▶   Scheduler.step() loop
                      detokenizer, SSE             ◀── tokens ────   one message per step
```

- **The engine** (model, KV pool, scheduler) is the only part that touches the GPU. **The front** runs uvicorn's event loop: it tokenizes, validates, detokenizes and writes the events. Images, and the prompts of a request over 16 KB, are decoded and tokenized on four threads beside it, so that one long request does not hold up everyone's streams.
- **One message per scheduler step.** The two exchange plain data: requests as token ids in, and once per step the tokens every request gained. With 256 concurrent streams the front is woken once per step, not once per token; it detokenizes and frames the whole step in one pass, and each stream's handler writes what was framed for it (an event of `/generate` holds the whole output so far, so the handler frames it when it writes).
- **Two processes by default** (`engine_process`). The messages are pickled over a pipe, and the front's work per token never holds the interpreter lock the scheduler needs between two launches. `--no-engine-process` runs the engine on a thread of the server's process instead, with the same messages.
- **A burst is a backlog.** A request that arrives while others decode is normally scheduled as an arrival: its prefill is interleaved with their decode steps, one prompt at a time, to keep their inter-token gaps short ([Chunked prefill and retraction](kv_cache.md#chunked-prefill-and-retraction)). An offline batch sent as a thousand HTTP requests arrives over tens of milliseconds, so a request that finds at least `burst_queue` requests waiting (default `max_running_requests // 4`) is scheduled as part of a backlog: prefill first, in full batches, as `Engine.generate` schedules a batch. The settings search's online loads and the benchmarks' in-process online driver (`bench_serving`) queue their arrivals by the same rule (`engine_loop.mark_burst`).
- **Start-up.** Besides the CUDA graphs, the engine chooses its GEMM kernels before `/health` turns ready (every engine does, offline too): for the graphs' batch sizes, and where eager forwards time new shapes (no CUDA graphs, several devices, speculative decoding) for an LM head of every batch of up to 32 rows. A kernel timed at first use, when a batch of that size first computes logits, stalled every running request for 0.1-0.15 s (B200), and over HTTP the request counts of prefill batches follow the arrivals; a one-device engine with graphs runs such a batch's logits on cuBLAS instead. The choices are kept in the [kernel cache](../design/autotuning.md#the-kernel-cache), so later starts of the server skip the timing.
- **No web framework.** The front is a plain ASGI application (`simpleloop/entrypoints/http_server.py`): uvicorn parses HTTP, the application routes eight paths and checks requests field by field. `simpleloop/entrypoints/engine_loop.py` documents the messages between the front and the engine.

## Cost of the HTTP layer

Measured on one B200 per comparison (Dory1.0-4B, Nanbeige4.2-3B, Inkling 2 Mini; bound of 256 running requests), the server against the same engine driven in process with the same workloads ([benchmarks](../performance/benchmarks.md)), through `scripts/bench_http.py` (one connection per request, streaming):

- **Offline throughput** (all requests sent at once): 0.98 to 1.02 of in process with fixed lengths, variable lengths, real text and shared prefixes.
- **Online** (Poisson arrivals): time to first token within 1.3 ms of in process at p50; gaps between tokens equal.

`scripts/bench_http.py --base-url URL` runs the same workloads against any OpenAI-compatible server.

## Not supported

- Tool calling, constrained output (`response_format`, JSON schema, regex), audio and video inputs, images by remote URL.
- Per-request seeds, sampling penalties, log-probabilities of alternative tokens.
- Reasoning parsers: a model's thinking and its answer both arrive in `content` (with `skip_special_tokens: false` the markers between them are kept).
- The embeddings, tokenize and batch endpoints.
- CORS headers and TLS: put a reverse proxy in front for those.
