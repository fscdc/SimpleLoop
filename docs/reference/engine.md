# Engine API

```python
from simpleloop import Engine, ServerArgs, SamplingParams
```

## `Engine`

```python
Engine(server_args: ServerArgs | None = None, hf_config: HFConfig | None = None, **kwargs)
```

An offline engine: it holds the tokenizer, the `ModelRunner` (model, KV pool, attention backend, CUDA graphs) and the `Scheduler` in one process.

| Argument | Meaning |
|---|---|
| `server_args` | a [`ServerArgs`](server_args.md). If it is omitted, `kwargs` are its fields, e.g. `Engine(model_path=..., max_loops=4)` |
| `hf_config` | a preloaded config, instead of reading `config.json` from `model_path` |

The constructor loads the weights and, on CUDA, captures the decode CUDA graphs for the default depth.

## `Engine.generate`

```python
Engine.generate(
    prompt: str | list[str] | None = None,
    sampling_params: dict | SamplingParams | list | None = None,
    input_ids: list[int] | list[list[int]] | None = None,
    image_data: Any = None,
) -> dict | list[dict]
```

Runs the requests to completion with continuous batching, then returns.

| Argument | Meaning |
|---|---|
| `prompt` | one prompt or a list. Ignored when `input_ids` is given |
| `input_ids` | token ids instead of text: one list for a single request, a list of lists for a batch. Required when the engine was built with `skip_tokenizer_init=True` |
| `sampling_params` | a dict or [`SamplingParams`](sampling_params.md) applied to every prompt, or a list with exactly one per prompt (another length raises). `None` means the defaults |
| `image_data` | the images of prompts with images (Inkling 2 Mini; [Image inputs](../user_guide/multimodal.md)): for one prompt an image or a list of images, for a list of prompts a list with one entry per prompt (an image, a list, or `None`). An image is encoded bytes, a data URL, base64 text, a local path, a PIL image or a uint8 array; the prompt holds one image placeholder per image, in order. A model that takes no images raises |

A single prompt (a `str` or a flat list of ids) returns one result dict, or a list of `n` results when `n` > 1. A batch
returns a list in input order, the `n` samples of each prompt together (an empty batch, an empty list).

Every request of a call is checked before any is queued: a prompt needs at least one token (also after tokenization),
ids inside the embedding table, room in the context, and a depth the engine runs. A call that raises leaves nothing
behind: no request of it stays queued for the next call. That holds too when a step raises while the call runs (a
prompt larger than the whole KV pool): the call's requests leave the scheduler and give their memory back. After an
error or a Ctrl-C in the middle of a step the engine starts afresh: every request in it ends (`"abort"`) and the prefix
cache is empty; the next call is served as usual.

An engine serves one call at a time: calls from several threads take turns. So do the engines of one process on one GPU:
a call, or building an engine, waits until no other engine there has requests. Engines on different GPUs, each called from
a thread of its own, run at the same time; they are built one after another. While one is built, the others' steps can
take up to a second or two where it times GEMM shapes that the [kernel cache](../design/autotuning.md) does not hold yet
(PyTorch's switch for that is the process's; the outputs are the same): build the engines before they serve. For requests that arrive while others run,
use the [HTTP server](../user_guide/http_server.md).

## Result

```python
{
    "text": str | None,          # None when skip_tokenizer_init=True
    "output_ids": list[int],
    "meta_info": {
        "id": str,
        "prompt_tokens": int,
        "completion_tokens": int,
        "cached_tokens": int,    # prompt tokens served from the prefix cache
        "finish_reason": str,    # "stop" | "length" | "abort"
        "loop_schedule": {"num_loops": int, "kv_policy": str},   # num_loops="auto": also "auto": {"scores": [...]}
        # present when requested or used:
        "output_token_logprobs": list[float],   # return_logprob=True
        "spec_verify_steps": int,               # speculative decoding
        "spec_accepted_tokens": int,
    },
}
```

| Field | Meaning |
|---|---|
| `finish_reason` | `"stop"`: an EOS token (unless `ignore_eos`) or one of `stop_token_ids`. `"length"`: `max_new_tokens` or the context limit was reached, or the KV pool held no more of the request, alone (a pool smaller than the context; [KV cache](../user_guide/kv_cache.md)). `"abort"`: the request was stopped by the harness |
| `loop_schedule` | the depth and KV policy that produced the tokens ([Loop depth](../user_guide/loop_depth.md#the-loop-schedule-record)). A request with `num_loops="auto"` also gets `auto.scores`: the depth head's continue-scores c_t (t = k_min … K−1), from which its depth was chosen |
| `output_token_logprobs` | the log-probability of each output token |
| `spec_verify_steps` | the speculative rounds (verification forwards) the request took part in, rounds in which it had no draft included |
| `spec_accepted_tokens` | the accepted draft tokens its output kept: drafts accepted past a stop token or past `max_new_tokens` are not counted |
