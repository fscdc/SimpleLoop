# Training design

!!! note "Status"
    P0 continued training (SFT / continued pretraining) and the dense-to-loop retrofit are implemented in
    `simpleloop/train/` ([what was built, and how](#6-implementation-round-8)), and so is a request-level depth
    head for `num_loops="auto"` ([training it](../user_guide/training.md#a-depth-head-for-num_loopsauto)); the user
    guide is [Training](../user_guide/training.md). RL post-training, weight sync to a running engine and context /
    tensor parallelism are still design.

## 1. Why training is designed together with inference

The known cases where training looped models failed or struggled share one root cause: existing stacks assume "one set of parameters per layer, run once".

- **Ouro's RL did not beat SFT**: the authors attribute this mainly to vLLM/SGLang's fixed execution path not handling variable depth.
- **ScaleRLT**: when the rollout and the learner execute in a different order, about 18% of token logprobs disagree in FP32, and almost all of them disagree in bf16.
- **Megatron**: reusing the same FSDP module within one forward causes phase errors (#7750); with shared parameters, Adam's step count is wrong after resuming from a checkpoint (#8800).

So the core claim of the training side is: **training and inference use the same model definition (the loop program), the same `CacheLayout`/`LoopSpec`, and share the same loop schedule record**.

## 2. Proposed features (by priority)

### P0: SFT / continued pretraining on existing checkpoints (starting with Ouro, Dory, Nanbeige, IQuest)

| Feature | Design notes |
|---|---|
| **One model file** | Training instantiates `models/*.py` directly. Attention switches to a training backend (packed varlen, no paging, no KV writes), and `LoopRunner` gains a training mode. Weight names match the HF checkpoint, so saving and loading need no conversion. |
| **Depth sampler** | `fixed(R)` / `uniform(1..K)` (Dory) / `poisson_lognormal(mean)` (Huginn). Seeded by `(global_step, micro_batch)` so that **every rank samples the same depth**, which avoids DP load imbalance and hung collectives; Huginn, Dory and Megatron #9077 all do this. Per-sample depth is also supported, for curriculum learning and RL later. |
| **Truncated BPTT** | Optionally backpropagate through only the last k loops, running the earlier loops under `no_grad`; Huginn uses k=8, Dory k=1. **Full BPTT is the default**: for R≤4, the ~600 runs in "Truncate or Not?" show full backprop is better at equal compute. |
| **Activation recomputation** | Granularity per loop or per layer. Activation memory scales with loops × layers, so loop models need recomputation more than ordinary models. |
| **Loss shapes** | Default: LM loss at the final depth. Also support:<br>• an auxiliary loss per loop (Nanbeige's config has `loop_loss_weights`)<br>• Ouro-style expected loss weighted by the exit distribution plus an entropy regularizer (stage 1), and a stage 2 that trains only the exit gate<br>All of these need `LoopRunner` to return every loop's hidden state in training mode. |
| **FSDP2 + shared weights** | Use the physical layer as the FSDP unit. Set `reshard_after_forward=False` on looped layers, or wrap the whole looped core as one unit; otherwise every loop re-all-gathers, i.e. R times the traffic. In backward, gradients accumulate across loops first and are reduce-scattered once at the end; write a dedicated test for Megatron #7750-style phase bugs. |
| **Mixed precision, AdamW, resuming** | bf16 compute + fp32 master weights. Shared parameters keep one optimizer state, with a test that the step count is right (the #8800 bug). |
| **Weight sync to inference** | `update_weights_from_tensor` in the same process, NCCL broadcast across processes. Compare per-parameter-name checksums before and after the sync so no parameter is silently dropped. |

### P0: RL post-training (GRPO/PPO family, depth-controllable)

| Feature | Design notes |
|---|---|
| **Rollout = this framework's inference** | Call `Engine.generate(..., return_logprob=True)`; the result carries `loop_schedule`. Today that is each request's depth and KV policy; with per-token exit it becomes each token's depth. |
| **Learner recomputes logprobs** | Teacher-forced forward per sample at the depth in the schedule record. Both sides run the same model code, so the only difference left is kernel numerics. |
| **Train/infer consistency** | Two levels:<br>• Default: recompute + monitor the logprob gap (report mismatch like slime/verl).<br>• Strict: deterministic, batch-invariant kernels on the inference side and bitwise replay from the schedule record. If the rollout used a different execution order from training (deferred deep loops, wavefront, shared KV), apply the ScaleRLT correction: values from the replay, gradients from the normal forward, i.e. `ℓ = ℓ_dense + sg(ℓ_sched − ℓ_dense)`. |
| **Depth as an RL variable** | Support Dory-style per-depth rollout budgets and difficulty curricula. Depth is stored in the sample and the learner recomputes with it. |
| **Algorithm interface** | A pluggable loss: GRPO, DAPO, and RLTT-style methods that assign reward over the whole latent trajectory (the latter needs every loop's logits). |

### P1

- **Context parallel** for long sequences. **TP/EP** for MoE models like Inkling 2 Mini: every loop does its own expert all-to-all, and routing may differ between loops.
- **RL with per-token exit**, once inference supports per-token exit.
- **Bitwise-deterministic rollout replay** using the schedule record.
- **Serve as a rollout backend for verl/slime** through an SGLang-compatible interface.

### P2

- **Pipeline parallelism**: no loop model has used PP yet, in inference or training. PP brings load imbalance (e.g. splitting Inkling's physical layers into 4 stages gives loads of 6/18/18/6). If we do it, keep the whole looped core in one stage first.
- **Large-scale from-scratch pretraining recipes**: e.g. Huginn hit RCCL issues on 4096 GPUs.

## 3. Interface sketch

```python
from simpleloop.train import LoopTrainer, TrainConfig, DepthSampler

trainer = LoopTrainer(
    model_path="ByteDance/Ouro-1.4B",
    config=TrainConfig(
        depth=DepthSampler.uniform(1, 4),     # same sample on every rank
        bptt_last_k=None,                     # None = full BPTT
        recompute="per_loop",
        loss="final",                         # | "per_loop_weighted" | "ouro_expected_exit"
        fsdp=True,
    ),
)
for batch in loader:                          # packed sequences + optional per-sample num_loops
    metrics = trainer.forward_backward(batch)
    trainer.optimizer_step()

engine.update_weights_from_tensor(trainer.named_parameters())   # RL: sync to the rollout engine
```

## 4. Open questions

1. **Training parallelism base**: the proposal is to **start with FSDP2 + plain PyTorch**, since it is simple and shares the model code with inference; consider Megatron-Core beyond 30B or when EP is needed. The alternative is Megatron-Core from the start.
2. **RL shape**: the proposal is to **do both**:
    - a minimal built-in GRPO loop for loop-specific research (depth curricula, exit-gate RL);
    - an SGLang-compatible rollout interface so verl/slime can plug in directly.

    Which matters more?

3. **Training/rollout placement**: colocated on the same GPUs first (swapping memory like slime/verl), or disaggregated first? The proposal is colocated first: it is simpler and makes consistency easiest to verify.
4. **Which training first**: the proposal is SFT/RL on existing checkpoints first, from-scratch pretraining later.
5. **How depth is chosen in RL**: a fixed depth per rollout, a difficulty curriculum, or a learned exit gate? This decides whether P0 includes exit-gate training.

## 5. Interfaces already reserved for training (current inference side)

- Model files depend on nothing inference-specific: `LoopAttention` only resolves the slot, so a training backend can swap in its own implementation; the layers are plain PyTorch and autograd works.
- `LoopSpec` declares the trained depth range; both training and inference validate against it.
- `LoopRunner` is the only place that controls depth, so the training modes (truncated BPTT, per-loop recomputation, per-loop outputs) only need to be added there.
- Inference results already carry `output_token_logprobs` and `loop_schedule`.
- Weight loading is strict and names match HF, so weight sync can be verified per parameter name.


## 6. Implementation (round 8)

**One model file, two modes.** The trainer instantiates `models/*.py` as the engine does (fp32 master
weights). With autograd on, every layer takes its PyTorch reference path (the fused inference kernels are
gated on `not torch.is_grad_enabled()`), so no model file changed for training. A `TrainBatch`
(`train/batch.py`) supplies the few `ForwardBatch` fields model files read; its attention backend computes
packed varlen causal attention with the slot's sliding window (FlashAttention 4 varlen forward and backward
on sm90 / sm100; SDPA per sequence as the exact reference) and keeps a visit's K/V for later read-only visits
(IQuest's global visit). `LoopRunner.run_train` returns the state after every loop; a loss reads any exit
through `LossContext.exit_hidden(r)` (the coda on that loop's state). The built-in terms read only the labelled
tokens: `LossContext.exit_rows(r)` gathers those rows before the LM head (prompt tokens, padding and documents'
last tokens never reach it), and the cross-entropy's logits gradient is computed in its forward from one read of
each chunk's logits (`_RowsCE`, compiled on CUDA), so the logits are neither kept nor recomputed. On CUDA the trainer
routes the layers' elementwise reference ops through fused versions of the same formulas, on the module instances it
trains (inference is untouched): compiled norms, rope and SiLU-and-mul (`train/fused.py`), and for Dory's nGPT ops
(norms, slerp residuals, the gated output norm, the scaled MLP activation, rope + q/k norms) autograd Functions that
keep only their inputs and compute each op's output and gradient in one or two kernels (`train/ngpt.py`, Triton
kernels in `kernels/ngpt_train.py` for all but the norms and the activation's forward; Dory's
fp32 logit scale is applied inside the cross-entropy kernel, `_ScaledRowsCE`). Checked: on
tiny models the training forward equals the engine's prefill (fp32), gradients equal autograd through independent
unrolled references (Ouro, Nanbeige, IQuest) and HF transformers (Dory, also with the fused Functions on CUDA), and a
shared layer's gradient is the sum of its per-loop gradients; on real weights (Ouro-1.4B, Dory1.0-4B, Nanbeige4.2-3B, the Qwen3 retrofit) the bf16 training
forward is inside the engine's bf16 envelope against the fp32 engine (`scripts/check_train_parity.py`).

**Depth.** `train/depth.py`: `fixed`, `uniform`, `categorical`, `poisson_lognormal` (Huginn), `curriculum`,
`schedule` (fixed first, then mixed) and `rank_override` (elastic-depth training: the synchronized draw on every
rank, except a rotating fraction of the ranks at depth 1 on every micro-batch; ELR). Draws are seeded by
(seed, step, micro-batch), so ranks agree without communicating and a resumed run draws what the
uninterrupted one would have. `DepthPolicy.observe` receives every step's rank-averaged metrics: the hook
for adaptive policies.

**Backprop.** Full BPTT by default; `bptt_last_k` runs the earlier loops without autograd (on the reference
ops, since the fused kernels write some inputs in place). Recomputation is decided per layer visit
(`train/recompute.py`): a recomputed visit runs its layer's forward in a non-reentrant checkpoint (replaying the
random state when LoRA dropout is on). `auto`, the default, recomputes every visit in the first optimizer step and
measures each one's saved tensors while backward recomputes it (what stays allocated when the visit's forward
returns, its outputs aside; early stopping is off for that step so the whole visit runs). After that step it keeps
the first k visits of every forward, k the most whose saved tensors fit the budget on top of the step's peak, the
AdamW state the step created and the outputs a deeper forward adds; the others are recomputed. Kept visits are the
first ones in forward order, so the recomputed ones are recomputed first in backward, while every kept visit's
tensors are still held: the first step's peak (every visit recomputed) holds that transient already. On Ouro-1.4B
(B200, 16k tokens, LoRA rank 16) the prediction was 127.0 GB for a measured 127.2 GB; with 87 of 96 visits kept under
a smaller budget, 116.6 for 116.8.

**FSDP2 with shared weights.** Every physical layer is an FSDP unit with `reshard_after_forward=False`; the
root holds the embeddings, final norm and head. Gradient sync and resharding are deferred for the whole
optimizer step (`set_requires_gradient_sync(False)`, `set_reshard_after_backward(False)`) and done once by
`finalize_backward()` (manual backward finalization). A looped layer is therefore all-gathered once and
reduce-scattered once per step, whatever the depth and the number of micro-batches; its visits' gradients
(and a previous layer's norm used inside the next layer, as in Ouro's fused sandwich norms) accumulate
unsharded in fp32 first. This is the Megatron #7750 situation made harmless by construction. Every unit,
the root included, reduces zero gradients for parameters a rank did not reach
(`set_reduce_scatter_unused_params`), so ranks at different depths (a depth override) issue identical
collectives; the gradients of parameters no rank reached are dropped again before AdamW (one all-reduce of
a used-flag per parameter; on one rank the host's own flags), so FSDP and unsharded training skip the same
parameters. The batch is a plain object, and so is the state the visits of one forward share (the rope cache,
IQuest's kept K/V): FSDP's input cast rebuilds dataclasses and dicts per unit call, which would both lose that
state and cost the host a walk of every field per layer visit. Tested on two B200s: one all-gather and
one reduce-scatter per unit and step at depth 3 with two micro-batches, parameters equal to a one-rank run,
and ranks at depths 1 and 3 in the same step neither hang nor diverge.

**Optimizer and checkpoints.** AdamW over fp32 (sharded) parameters (the fused implementation on CUDA, FSDP's
sharded parameters included: `LocalAdamW` gives the update their local tensors, the same kernel without DTensor's
host-side dispatch of it) with groups for learning-rate multipliers and no-decay patterns; a shared parameter
is one parameter, so it has one optimizer state whose step count is
the number of optimizer steps (#8800, tested across a save / resume). Resumable checkpoints are
`torch.distributed.checkpoint` directories (sharded model and optimizer state, reshardable) plus
`trainer_state.json`; resume is bit-exact (tested). `trainer_state.json` also records what fixes the data
position (micro-batches per step = grad_accum x ranks, tokens per micro-batch, the data's token count): a resume
that would move it is refused. A non-finite global gradient norm stops the run before AdamW (no loss scaler
exists to lower, so a skip would only hide divergence), leaving parameters, optimizer state and step count as the
last good step left them. The HF export splits the engine's fused projections back into the checkpoint's tensors
(`train/model_io.py`) and refuses names the source checkpoint does not have.

Nothing the trainer writes deletes what it did not create: an export, a retrofit and a depth-head export go into
a new directory of their own (`tempfile.mkdtemp` beside the target) and are renamed into place; the training
export replaces only an earlier export, a checkpoint save removes an interrupted save's leftover only when it
holds checkpoint files alone. What rank 0 writes alone ends in an all-reduce of its outcome, so a failure there
raises on every rank instead of leaving them at the next barrier. Exported files name checkpoints and data by Hub
id or directory name, and carry an allowlist of the source's other files (tokenizer, generation config, chat
template, licence, `auto_map` modules).

**MFU.** Forward pre-hooks count each micro-batch's layer visits, those under autograd apart from those without
(the loops before a `bptt_last_k` truncation), and the teacher's. Its FLOPs are 6 x (params x t + width x S)
per visit with gradients, 2 x per visit without and per teacher visit (t tokens, S the sum of squared sequence
lengths, width = heads x head_dim), plus 6 x vocab x hidden per labelled token per exit read (the head runs on
those rows only; 2 x for the teacher's LM head);
each micro-batch pairs its own visits with its own S.

**Retrofit.** `models/qwen3_loop.py` serves dense Qwen3 and the converted `Qwen3LoopForCausalLM`. The
residual stream is a (pending delta, residual) pair as in vLLM; a gated pass (2+) keeps the residual it
receives and accumulates `g * f(h)` into the delta, so with every gate at 0 it hands on the pair bit for bit
and the converted model is the dense model at every depth in the engine's own kernels (checked on
Qwen3-1.7B-Base with trtllm-gen attention and CUDA graphs: prefill logits and 64 greedy tokens of 8 prompts
equal at depths 1, 2, 3). `RetrofitLoss` adds 0.3 x CE at the pass-1 exit and a KL to the frozen base
(`TrainConfig.teacher`) there; `--twin` is the control run with looping off.

**Per-pass parameters.** With only the gates per pass, passes 2+ apply the same weights and norms as pass 1 to
an already processed state. A converted checkpoint can give them their own parameters (`loop_config`
`pass_lora_rank` / `pass_lora_targets` / `pass_lora_scale` / `pass_norms`): a LoRA delta on the fused
projections' outputs (qkv, o, gate_up, down; A [passes - 1, rank, in], B [passes - 1, out, rank], computed as
`B @ (A @ x)` beside the shared GEMM) and RMSNorm weights per pass (input, post-attention, q and k norms). The
retrofit writes B = 0 and copies of the base norms, so the identity at initialisation still holds bit for bit
(checked on Qwen3-1.7B-Base at depths 1-3 with trtllm-gen and CUDA graphs). Checkpoints without them take the
code path they always took. The engine serves them as they are (two small GEMMs per projection and pass; no
tensor parallelism with per-pass LoRA yet).

**Other source architectures (round 20).** Llama, Qwen2 / Qwen2.5, Mistral and Qwen3-MoE go through the same
model file: `qwen3_loop.arch_spec(config)` reads what differs (q / k norm or not, q / k / v / o / MLP bias, the
sliding window of each layer, which layers are sparse-MoE) and the attention, MLP and KV layout take it from
there; the gated pass, the residual pair and the KV policy are untouched, so the identity argument above holds
as it is (checked bit for bit at depths 1-3, per-pass LoRA and norms included, on SmolLM2-1.7B, Qwen2.5-1.5B,
h2o-danube-1.8B with prompts past its 4096-token window, and Qwen3-30B-A3B). The independent references are
Hugging Face transformers' native classes (dense logits, greedy tokens, gradients) and an unrolled reference
written against them for the converted models (`tests/test_retrofit_arch.py`). A Qwen3-MoE layer is
`SparseMoE`: a router GEMM, fp32 softmax and top-k (renormalised if `norm_topk_prob`), and the experts as two
stacked tensors (`w13 [E, 2I, H]`, `w2 [E, H, I]`) fed to the Triton grouped GEMMs (`fused_experts`) when
serving and to `experts_reference` under autograd. The checkpoint's per-expert tensors are stacked at load and
split again by the HF export (`export_split`). The router load-balancing loss reads every visit's router logits
from a list the trainer hands the routers for the forward and takes back before the backward, so a recomputed
layer does not append them twice.

**Loop mechanics of passes 2+ (round 20).** Three converter options (`models/retrofit_loop.py`), each
starting as a no-op:

- **Per-token gates** scale a gated write by `sigmoid(x . w + b)` per token, `x` the branch's normed input,
  besides the vector gate. With `w = 0`, `b = 0` the gate starts at its steepest point. The vector gate (0)
  keeps the identity exact.
- **KV layouts** are `CacheLayout` bindings built by `build_layout`. A visit can be bound to another visit's
  slot read-only (`bind(..., write=False)`, `writes()`): with `share_prev(k)`, pass `r > k` reads pass k's KV
  and writes none. A visit can also read slots besides its own (`bind_read`, `extra_reads()`): with
  `first_global_window(w)`, passes 2+ write a `w`-token window slot, read pass 1's full slot, and mix the two
  per head with IQuest's gate (`gate_mix`). The engine needed no new mechanism: read-only visits, windowed KV
  families (pool rows per running request), their page accounting, the prefix cache namespaced by KV policy,
  and depth graphs writing inactive rows to a dummy row were all there for IQuest. The training attention keeps
  every visit's K/V for later read-only visits whenever the policy is not `per_loop` / `last_loop`
  (`needs_kv_reads`).
- **The restart topology** (Inkling 2 Mini) starts every pass from the prelude output (state `pre_h` /
  `pre_residual`, copied per pass since the fused norms write their inputs in place). Passes 2+ gate the inputs
  of q / k / v and the MLP with messages from the previous pass's output. The q / k / v messages are added to
  the shared qkv GEMM's output as `W_t (x'_t - x)` on the weight's row slices, so closed gates add exact zeros
  and pass 2 recomputes pass 1 bit for bit. The gate controllers are shared by the passes. Bit for bit also needs
  pass 2's GEMMs to run at pass 1's shapes, because the GEMM algorithm depends on the row count. So in an eager
  batch that mixes depths (`LoopRunner.run_from`), a restart model runs every pass over the whole batch
  (`whole_batch_loops`) instead of the deeper requests' prefix, and the stopped rows keep their state, as in a depth
  graph. Real weights showed why: on Qwen3-1.7B the prefix version departed from the dense model in a mixed batch,
  while batches of one depth were bit-equal.

Checked on tiny models: identity at depths 1-3 for every option (prefill, greedy decode, chunked prefill,
prefix-cache hits), trained-looking checkpoints equal to an independent unrolled reference, and gradients of
every checkpoint tensor equal to autograd through it (with and without recomputation). The reference rejects
a wrong KV layout or topology (relative errors 0.16-0.94 against about 1e-6). Further checks: train -> export ->
serve round trips, and the bf16 kernels (FlashInfer / trtllm-gen, CUDA graphs) bit-identical to the dense model.
Models that do not use the new bindings take the code paths they took before.
