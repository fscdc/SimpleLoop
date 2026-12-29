# Adding a model

A model is one file in `simpleloop/models/` plus one line in the registry.

## 1. Write the model file

Subclass `LoopCausalLM` (`models/base.py`) and implement the loop program:

| Method | What it does |
|---|---|
| `get_loop_spec(config)` (classmethod) | returns the checkpoint's `LoopSpec`: default depth, trained depth range, KV policies, exit gate |
| `__init__(config, runtime)` | builds the modules and `self.cache_layout`. Parameter names must match the HF checkpoint. The common case is one `build_layout(...)` call |
| `embed(input_ids, fb)` | token embedding → `LoopState`, a `dict[str, Tensor]` whose first dim is always tokens |
| `prelude(state, fb)` | the layers before the loop (default: none) |
| `loop_step(state, loop_idx, fb)` | one loop: injection, the looped layers, the per-loop norm |
| `coda(state, fb)` | the layers after the loop and the final norm → hidden states |
| `compute_logits(hidden)` | the LM head |

Optional: the [mixed-stage steps](../user_guide/loop_depth.md) of `depth_schedule="carry"`, in which each request runs a pass of its own. Such a model returns `None` from `stage_blocker()`, names its loop state in `stage_prelude_keys` and `stage_state_shapes()`, and takes `first` in `loop_step` (the requests in their first pass). `models/base.py` states the contract, `models/inkling2.py` implements it. Other models keep `"sync"`.

Rules:

- **No last-loop logic in `loop_step`.** It must not depend on whether this is the last loop; anything done only after the last loop belongs in `coda`. Every model then supports a different depth per request for free ([The loop program](../design/architecture.md#the-loop-program)).
- **All attention goes through `LoopAttention(..., loop_idx)`.** It resolves the KV slot for (layer, loop) from the `CacheLayout`, so the model file never sees the KV policy.
- **No inference-specific code.** Model files stay plain PyTorch, so training can reuse them.
- **Unusual attention gets its own backend.** If the attention is not plain `softmax(qk)v`, set `attention_backend` on the model and provide a reference op ([Model-specific attention](../design/architecture.md#model-specific-attention)).
- **Checkpoint-specific weight names.** Renames go through `remap_weight_name`; tensors that are deliberately not loaded go in `ignored_weight_suffixes`. Loading is strict, so any other extra or missing tensor is an error.

## 2. Register it

Add the HF `architectures` name to `_MODELS` in `models/registry.py`:

```python
"MyLoopForCausalLM": ("my_loop", "MyLoopForCausalLM"),
```

Or register it from outside the repository:

```python
from simpleloop.models.registry import register_model
register_model("MyLoopForCausalLM", MyLoopForCausalLM)
```

## 3. Test it

1. Add a tiny config to `tests/conftest.py`.
2. Add a dense reference to `tests/reference_models.py`. If HF transformers has a native implementation, use HF as the oracle instead.
3. Check:
    - the full prefill against the oracle at every supported depth and KV policy;
    - incremental decoding against a full recompute.
4. Make the random weights large enough that every loop and every gate affects the output. Add a mutation test for each model-specific mechanism, such as removing a sliding window or pinning a gate: the tests must fail.
5. With real weights, add the model to `scripts/check_real_model.py` and compare the prefill logits of a long prompt against the oracle ([Testing](testing.md#real-weight-checks)).
