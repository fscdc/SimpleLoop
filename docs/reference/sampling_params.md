# Sampling parameters

`SamplingParams` (`simpleloop/managers/io_struct.py`) configures one request. `Engine.generate` accepts it, or a dict of the same fields.
Values are checked when it is built (a `ValueError` names the field): `max_new_tokens`, `n` and an integer `num_loops`
are integers of at least 1 (a float with an integer value, such as `2.0`, is taken as that integer, as for `top_k`);
`temperature` is a finite number of at least 0, `top_p` lies in (0, 1] and `min_p` in [0, 1], as over HTTP.

| Parameter | Default | Meaning |
|---|---|---|
| `max_new_tokens` | `128` | the most tokens to generate, at least 1 (the HTTP server refuses 0 alike) |
| `temperature` | `1.0` | sampling temperature; `0.0` is greedy decoding |
| `top_p` | `1.0` | nucleus sampling: from the most likely token down, keep each token whose more likely tokens have at most `top_p` probability in total (SGLang's rule: when they reach exactly `top_p`, the next token is kept too) |
| `top_k` | `-1` | keep the `top_k` most likely tokens; `-1` (any value ≤ 0) keeps all |
| `min_p` | `0.0` | drop tokens whose probability is below `min_p` times the most likely token's |
| `stop_token_ids` | `None` | extra token ids that end the request |
| `ignore_eos` | `False` | keep generating past EOS tokens |
| `return_logprob` | `False` | return each output token's log-probability (`meta_info["output_token_logprobs"]`) |
| `num_loops` | `None` | this request's depth. `None` (only `None`: `0` is refused) means the engine's `num_loops`. It must lie in the checkpoint's trained range and not exceed the engine's `max_loops` ([Loop depth](../user_guide/loop_depth.md)). `"auto"`: the engine's depth head chooses it from the prompt ([automatic depth](../user_guide/loop_depth.md#automatic-depth-num_loopsauto)); an engine without a head refuses it |
| `n` | `1` | samples per prompt. `generate` returns one output per sample, prompt-major. The samples share the prompt's KV through the prefix cache: the first computes it, the others are admitted one step later and reuse it (with `disable_radix_cache=True` each sample computes the prompt itself) |

```python
engine.generate(
    ["a", "b"],
    [{"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 64},
     {"temperature": 0.0, "max_new_tokens": 8, "num_loops": 1}],
)
```
