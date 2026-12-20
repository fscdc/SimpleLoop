# Training

SimpleLoop trains looped models on the same model files the engine serves. A checkpoint you train comes out
in its own Hugging Face format (same tensor names, same config) and the engine loads it as it is. Two jobs are
covered:

- **continued training** (continued pretraining, or SFT on chat data with the loss on the assistant turns) of an
  existing loop checkpoint: Ouro, Dory, Nanbeige, IQuest (Inkling 2 Mini's short convolutions are not supported by the
  trainer yet; see [Memory](#memory) for the model sizes this trainer fits: IQuest-Coder-40B does not), with every
  parameter or with [LoRA](#lora);
- **retrofit**: turning a dense Qwen3, Llama, Qwen2 / Qwen2.5, Mistral or Qwen3-MoE checkpoint into a gated
  shallow-loop model, training it, and serving it with per-request depth.

The design behind both is in [Training (design)](../design/training.md).

## Data

The trainer reads one flat file of `uint32` token ids: documents one after the other, each followed by the
end-of-document token. Build it with `simpleloop.train.data`:

```bash
python -m simpleloop.train.data prepare --tokenizer /models/Qwen3-1.7B-Base --out /data/mix \
    --source fineweb:'/raw/fineweb-edu/*.parquet':text \
    --source math:'/raw/finemath/*.parquet':text \
    --source code:'/raw/codeparrot/*.json.gz':content
python -m simpleloop.train.data mix --data /data/mix --val-tokens 2000000 --seed 0
```

`prepare` tokenizes each source (parquet, jsonl or jsonl.gz; `name:glob:field`; parquet needs `pyarrow`, the `[train]`
extra) with the checkpoint's `tokenizer.json` and records where every document ends (`<name>.docs.npy`). Documents are cut only there:
the end-of-document token may also occur inside a document (a chat checkpoint's `<|im_end|>` ends every
turn), and the manifest counts such occurrences (`eos_inside_documents`). `mix` holds out the last `--val-tokens` of every source as `val_<name>.bin`, interleaves the
rest in blocks of whole documents in a seeded order into `train.bin`, and records everything in
`manifest.json`. Use the tokenizer of the checkpoint you will train.

The manifest records the tokenizer's fingerprint (a hash of its token-id mapping: the vocabulary and added tokens
of `tokenizer.json`, or the bytes of `tokenizer.model` / `vocab.json` / `merges.txt`) and the end-of-document id of
every source. A `prepare` that adds sources to a directory prepared with another tokenizer is refused before it
writes anything, `mix` refuses sources of different tokenizers, and the trainer refuses data whose manifest names
another tokenizer than the checkpoint's (data of an older `prepare`, or a checkpoint without tokenizer files,
cannot be checked). Sizes of 0 or less (`--max-seq-len`, `--tokens-per-micro`, `mix --block`) are refused.

Micro-batches are packed: `--tokens-per-micro` tokens per rank, cut into sequences at document ends (and at
`--max-seq-len`), each sequence attending only to itself and starting at position 0. Text data is packed as a
stream (a micro-batch is the next `--tokens-per-micro` tokens of the file, so a document may continue in the
next one); chat data by whole conversations (below).

### SFT (chat) data

```bash
python -m simpleloop.train.data chat --tokenizer /models/Ouro-1.4B-Thinking --out /data/sft \
    --source chat:'/raw/sft/*.jsonl' --max-tokens 4096
python -m simpleloop.train.data mix --data /data/sft --val-tokens 200000 --seed 0
```

`chat` renders every conversation with the checkpoint's chat template, as the HTTP server renders a chat
request, into `<name>.bin`, `<name>.docs.npy` and a loss mask `<name>.mask.bin` (one byte per token, 1: a
target). `--chat-template FILE` renders with another template, `--template-kwargs '{"enable_thinking": false}'`
passes variables to it; a tokenizer without a template and no `--chat-template` is refused. Records (parquet,
jsonl or jsonl.gz) are recognised one by one:

- OpenAI: `{"messages": [{"role": ..., "content": ...}, ...]}`; other message keys, and a record's `tools`, reach
  the template; an assistant message with `"weight": 0` is not trained (OpenAI's fine-tuning format);
- ShareGPT: `{"conversations": [{"from": "system" | "human" | "gpt" | ..., "value": ...}, ...]}`;
- `{"prompt": ..., "completion" | "response" | "output": ..., "system": ...}`: a user turn and an assistant
  turn (strings; lists of messages work too, and only the completion's assistant messages are trained).

`--source name:glob:field` names the field that holds the messages instead.

Only assistant responses carry loss. For each trained assistant message the mask covers what the template renders
for it after the generation prompt (`<|im_start|>assistant\n`): its content, its end-of-turn token (`<|im_end|>`)
and what the template puts after it (the newline). System and user turns, generation prompts and the
end-of-document token after every conversation are never targets, nor is an assistant message at position 0 (it
has no prompt). The spans are found by token prefixes, whatever the tokenizer: the conversation before the
message, rendered with the generation prompt, must be a prefix of the conversation up to and including the
message, and that a prefix of the whole conversation. A template that rewrites history fails the second test
(Qwen3's drops the reasoning of earlier turns): such a conversation falls back to one document per trained turn,
each the conversation up to that turn, trained on that turn only. A turn whose generation prompt is not a
prefix of its own rendering is skipped, with a warning: thinking templates whose generation prompt opens the
reasoning block (`<|im_start|>assistant\n<think>\n`) render a message without reasoning as
`<think>\n\n</think>`, and the tokenizer merges the two newlines; give the reasoning (`reasoning_content`) or
pass `--template-kwargs '{"enable_thinking": false}'`.

`--train-on last` trains only the last assistant message of each conversation (default: `all`). `--max-tokens N`
drops documents longer than N tokens, counting their end-of-document token (set it to `--max-seq-len` to keep
every conversation in one sequence). The manifest counts, per source, the conversations read, documents written,
trained tokens, fallbacks to one document per turn, skipped conversations and turns by reason and documents
dropped by `--max-tokens`, next to the template (`checkpoint` or the file's name), its hash and its variables;
`chat` prints the same summary.

`mix` carries the masks: when a source has one, `train.mask.bin` and `val_<name>.mask.bin` are cut exactly like
the tokens, and a source without one (text from `prepare`) contributes ones, every token a target; so chat and
text sources mix in one run. Without a masked source, `mix` writes the same files as before (and removes
masks an earlier `mix` left, which the trainer would otherwise read).

A file with a mask is packed by documents (the trainer's `--packing auto`, the default; `--packing stream|docs`
forces one): each micro-batch holds whole conversations, greedily in file order, as many as fit in
`--tokens-per-micro`, and is padded to that size with end-of-document tokens (one extra sequence without labels).
A stream would cut conversations at micro-batch boundaries, and the response in the next micro-batch would be
trained without the prompt it answers. Only a conversation longer than `--tokens-per-micro` is split over
consecutive micro-batches (one warning at start-up gives their number). The padding is less than one
conversation per micro-batch: a few percent when `--tokens-per-micro` is many times the typical conversation.
Several epochs: `--steps` past one pass over the file start the next pass, and every pass after the first visits
the micro-batches in an order of its own, seeded by `--seed` and the pass (the first keeps the file's order, which
`mix` shuffled); a resumed run reads what the uninterrupted one would have. The trainer logs at start-up how many
steps one epoch is (micro-batches per pass / (`--grad-accum` x ranks)) and how many epochs `--steps` covers.

## Continued training

```bash
torchrun --nproc_per_node 8 -m simpleloop.train \
    --model /models/Ouro-1.4B --data /data/mix/train.bin --out /ckpt/ouro-ct \
    --val-data /data/mix/val_fineweb.bin --eval-every 200 --eval-depths 1,2,3,4 \
    --depth uniform:1-4 --depth-override 1:0.125 \
    --steps 2000 --lr 2e-5 --warmup-steps 50 --tokens-per-micro 16384 --grad-accum 1 --save-every 500
```

One process per GPU (`torchrun`), or plain `python -m simpleloop.train` on one GPU. The output directory gets
`train_log.jsonl` (one line per step: losses per exit, depths, learning rate, gradient norm, tokens/s per GPU,
MFU, peak memory, layer visits recomputed per micro-batch, gate statistics; held-out losses per depth at evaluation
steps), resumable checkpoints
`ckpt-NNNNNNN/` (written to `ckpt-NNNNNNN.tmp` and renamed when complete), and the final HF checkpoint
`hf/`. Rerunning the same command resumes from the newest
checkpoint; `--no-resume` starts over, in an output directory that holds no earlier run (it refuses one with
checkpoints, exports or a log).

- **Resuming** keeps the data position: step s reads micro-batch (s x `--grad-accum` + a) x ranks + rank. A
  resume with another `--grad-accum` x number of GPUs, another `--tokens-per-micro` or other training data is
  refused (it would re-read or skip data); another number of GPUs with the same product is fine. A changed seed
  or depth policy applies from the resumed step on, with a warning.
- **A non-finite gradient** (norm inf or nan) stops the run with `FloatingPointError`: parameters, optimizer state and
  step count stay the previous step's (on GPUs fused AdamW is queued before the host reads the norm, and skips the
  step itself), and nothing of that step is saved. There is no loss scale to lower (bf16 compute, fp32 master
  weights), so a skipped step would only hide a diverging run or broken data. Resume from the last checkpoint, with a
  lower learning rate or other data.
- **Evaluations** (`--eval-every`) are logged at their step, whether or not it is a `--log-every` step. Each
  held-out file is logged as `val_<name>_d<depth>`, `<name>` its file name without the extension (with its
  directory's name in front when two files share a name). `--eval-micro-batches` counts distinct micro-batches
  per GPU; a shorter file is read once, every micro-batch weighed by its labelled tokens.
- **Failures** of what rank 0 writes alone (a checkpoint's state, an export) raise on every rank, not only on
  rank 0.
- **Loss specs** are checked field by field: an unknown or repeated field, parameters to `final`, or a weight that
  is negative or not finite are refused.

| Option | Meaning |
|---|---|
| `--depth` | loop iterations per micro-batch: `fixed:R`, `uniform:LO-HI`, `categorical:1=0.1,2=0.6,3=0.3`, `poisson_lognormal:mean=M`, `curriculum:ramp=N,then=...`, `schedule:fixed:2@300;uniform:2-3` (a fixed depth first, then mixed), `default` (the checkpoint's default depth). Every rank draws the same depth for a micro-batch (seeded by step and micro-batch). |
| `--depth-override K:F` | elastic-depth training: a fraction F of all micro-batches (of every rank) runs depth K, spread evenly and rotating over the ranks: exactly F over the run for any number of GPUs and `--grad-accum` (per step `floor` or `ceil` of F x ranks x micro-batches; on one GPU without accumulation, one step in 1/F). Use `1:0.10`-`1:0.15` when depth 1 will be served. |
| `--allow-untrained-loop-config` | train depths outside the checkpoint's trained range (refused otherwise; the engine serves them only with the same flag) |
| `--loss` | `final` (cross-entropy at the final depth), `per_loop:w1,w2,...` (weighted CE at every exit), `retrofit[:exit1=0.3,kd=0.1]` (below) |
| `--teacher`, `--teacher-depth` | a frozen teacher for distillation losses (`base`: the starting checkpoint) |
| `--bptt-last-k` | truncated backprop: gradients through the last k loops only (default: full backprop) |
| `--recompute`, `--recompute-budget` | which layer visits recompute their activations in backward: `auto` (the default: as few as fit `--recompute-budget`, 0.85 of the GPU's memory; [below](#memory)), `layer` (every visit), `none` |
| `--lr-mult REGEX=M`, `--no-decay REGEX`, `--freeze REGEX` | parameter groups: a learning-rate multiplier, no weight decay, fixed parameters |
| `--attention` | training attention kernel: `auto` (FlashAttention 4 varlen on Hopper / Blackwell), `fa4`, `fa3`, `sdpa` |

Precision is bf16 compute with fp32 master weights and fp32 AdamW state. On GPUs the model is sharded with
FSDP2 (also on one GPU), every physical layer its own unit; a looped layer is gathered once per optimizer
step and its gradient, summed over every loop that used it, is reduce-scattered once, whatever the depth. On
GPUs a step all-gathers the units the next step's forward opens with (the root and the first layer's; with LoRA the
one unit) at its end, while the GPU finishes AdamW: after `train_step()` those units hold bf16 copies, and the fp32
masters are the optimizer's parameters (which checkpoints and exports read).
`--no-fsdp` trains in the parameters' own dtype, so it is refused with a half `--dtype` (use it with
`--dtype float32`), and several ranks always shard (without FSDP nothing would synchronise them).
Parameters that no rank reached in a step (a deeper pass's gates in a shallow step, the layers before a
`--bptt-last-k` truncation) are not updated.

### Memory

Every FSDP unit stays unsharded for the whole step: bf16 parameters and fp32 gradients, about 6 bytes per
parameter on every GPU, plus the sharded fp32 master weights and AdamW state; the model is also built in
fp32 on every rank before it is sharded. Checkpoints of a few billion parameters fit a B200 or H200
comfortably (the 1.7B retrofit: 95 GB per B200 at 16k tokens per micro-batch without recomputation);
IQuest-Coder-40B would need about 240 GB per GPU and is not trainable with this trainer.

**Activation recomputation.** A layer visit holds its saved tensors (the inputs of its matmuls, norms,
attention and activation) from its forward to its backward; a recomputed visit holds only its inputs and runs its
forward again in backward: a third more matmul work when the parameters train, a half more for a fixed LoRA base.
`--recompute auto` (the default) recomputes as few visits as fit. Its first optimizer step recomputes every visit
and measures, as backward recomputes each one, what its saved tensors take; after that step the trainer keeps the
activations of as many visits of every forward as fit `--recompute-budget` (0.85) of the GPU's memory, less what
other processes hold, planning for the depth policy's deepest forward (a micro-batch larger than the first step's
keeps proportionally fewer). The decision is logged once (`recompute auto: k of n layer visits per forward keep
their activations ...`), and every step logs `recomputed_visits` per micro-batch. `--recompute layer` recomputes
every visit (the least memory; the default before), `none` no visit; neither measures anything.

On one B200, Ouro-1.4B at depth 4 (96 layer visits per forward) on SFT data with 16k tokens per micro-batch: the
visits' saved tensors take about 1.1 GB each, 110 GB in all, and `auto` keeps every one (LoRA rank 16: 127 GB, full
parameters: 143 GB; with `layer` 17 and 34 GB); it predicted the peak within 0.2 GB (full parameters: 1.1 GB
above). With an H200's memory (the budget 0.85 of 140 GB: 117 GB) it keeps 87 of the 96 visits for LoRA and 72 for
full parameters. At 32k tokens per micro-batch a B200 keeps the first 52 visits for LoRA (150 GB), which is slower
than 16k tokens with none recomputed (31.9k against 37.1k tokens/s); `--grad-accum 2` at 16k tokens runs at the 16k
speed.

Dory1.0-4B at depth 2 (112 layer visits, hidden size 2560): a visit's saved tensors take about 0.8 GB at 16k tokens,
86 GB in all, with its fused nGPT ops (**Speed** below), against 2.4 GB (274 GB) with the reference ops; `auto` keeps
every visit for LoRA (108 GB) and 105 of the 112 for full parameters (147 GB), where the reference ops had 64 and 91
recomputed.

**Speed.** Training forwards run the layers' PyTorch reference ops (the fused inference kernels are for inference); on
CUDA the trainer compiles the norms, rope and SiLU-and-mul of the model it trains (`torch.compile`, the first steps
take longer; `--no-fused-ops` turns it off), and runs the SiLU-and-mul's backward and the q / k rope as Triton kernels
with the compiled kernels' formulas (the same bits; the compiled ones loaded the inputs of both halves of a `cat` for
every output element). The host prepares a step's end and the next step's start while the GPU still runs: on CUDA
fused AdamW is queued before the gradient norm is read, and the next step's first all-gathers and micro-batch are
issued before `train_step()` returns, so the GPU no longer waits for AdamW's launch and FSDP's pre-forward (B200,
Ouro-1.4B LoRA: ~13 ms of a 0.48 s step before, ~1 ms now; the numbers are bit for bit the same). On one B200,
Ouro-1.4B at depth 4 with the command of [LoRA](#lora) without `--lora-rank` (every parameter trained, 16k tokens per
micro-batch, `--lr 2e-5`): 30.6k tokens/s (42.4% MFU, 143 GB); with `--recompute layer` 24.6k (33.9%, 34 GB); with an
H200-sized budget (above) 28.9k. LoRA's numbers are in [its section](#lora). Qwen3-1.7B retrofitted with a 6-layer
block, 16k tokens per micro-batch, the retrofit loss and a bf16 teacher: 31.5k tokens/s at depth 2 (31.5% MFU, 99 GB)
without recomputation (measured before the host-side changes of the Ouro numbers). Each step logs `tok_s_gpu`, `mfu`
and `mem_gb`.

Dory's nGPT ops (the norms, slerp residuals, gated output norm and scaled MLP activation written inline in its model
file, and the rope with its q / k norms) take autograd Functions instead (`train/ngpt.py`): each keeps only its inputs
(mostly kept by the projections anyway) and computes the reference formula, with its bf16 roundings, and autograd's
gradient of it in one or two kernels (Triton kernels for the rope + q / k norms, the slerp residuals, the gated output
norm and the MLP activation's backward, which writes both halves' gradients in place; the norms and the activation's
forward compiled with Inductor's `emulate_precision_casts`), so values differ from the reference ops only where a
reduction order flips a rounding; the logits' fp32 column scale is applied inside the cross-entropy kernel. Under
autograd the reference ops took three quarters of a Dory step's GPU time and kept their fp32 intermediates. On one
B200, Dory1.0-4B at depth 2 on SFT data, 16k tokens per micro-batch, the command of [LoRA](#lora) with `--depth
fixed:2 --lora-alpha 32`: 34.9k tokens/s (35.3% MFU, 108 GB, no visit recomputed); full parameters (`--lr 2e-5`)
26.2k tokens/s (38.8% MFU, 147 GB, 7 visits recomputed); with the slerp, gated norm and activation backward compiled
and the optimizer step not overlapped 31.1k and 23.3k, before these Functions 9.3k and 8.1k (9.4% and 12.0% MFU), with the same losses (within the
run-to-run spread). GEMMs are now 67% of the LoRA step's GPU time, the nGPT kernels 18%, attention 10%. On Dory1.0-4B's weights the bf16
training forward stays as close to the fp32 model as the reference ops do (40k labelled SFT tokens, mean KL 3.8e-4 /
5.4e-4 at depths 2 / 4, against 3.6e-4 / 5.7e-4).

`mfu` counts model FLOPs per micro-batch from the layer visits its forward made, with t its tokens and S the sum
of its sequences' squared lengths: 6 x (parameters x t + attention width x S) per visit with gradients (width =
heads x head_dim; causal attention), 2 x the same per visit without (the loops before a `--bptt-last-k`
truncation), 6 x vocabulary x hidden per labelled token and exit the loss reads (the losses run the LM head on the
labelled tokens only), and the teacher's forward (2 x per visit, plus its LM head). Recomputation in backward is
not counted.

### Serving the result

```bash
python -m simpleloop.launch_server --model-path /ckpt/ouro-ct/hf --max-loops 4
```

`hf/` has the source checkpoint's tensor names, shapes, dtypes and `config.json`, the source's tokenizer files,
generation config, chat template, `LICENSE` and `README.md`, the remote-code `*.py` modules its `auto_map` names
(the engine never runs those), and a `training_info.json` (base, steps, tokens, depth policy and trained depths,
loss, training options). Nothing else of the source directory is copied (notes, hidden files). Checkpoints and
data are named by their Hub id or directory name, not by a path of this machine (the run directory's
`train_config.json` keeps the paths). An export replaces only an earlier export (a directory with
`training_info.json`) or an empty directory; it is written into a directory of its own (`hf.tmp-*`) and renamed
over the target, so a failure leaves the previous export in place. The Python API is the same:
`Engine(ServerArgs(model_path="/ckpt/ouro-ct/hf"))`.

### From Python

```python
from simpleloop.train import DepthSampler, LoopTrainer, TrainConfig

trainer = LoopTrainer(TrainConfig(model_path="/models/Dory1.0-4B-BF16", data="/data/mix/train.bin",
                                  out_dir="/ckpt/dory-ct", depth=DepthSampler.uniform(1, 4), steps=500))
trainer.train()                      # or trainer.train_step() in your own loop
trainer.export_hf("/ckpt/dory-ct/hf-now")
```

Depth policies (`simpleloop.train.depth.DepthPolicy`) and losses (`simpleloop.train.losses`: a callable
taking a `LossContext` with every loop's exit) are plug-in points: pass an object instead of a spec string.
`trainer.close()` destroys the process group only if the trainer created it: a group you initialised before
stays usable.

## LoRA

```bash
python -m simpleloop.train --model /models/Ouro-1.4B --data /data/if/train.bin --val-data /data/if/val_if.bin \
    --out /ckpt/ouro-lora --lora-rank 16 --lora-alpha 32 --depth fixed:4 --lr 2e-4 --weight-decay 0 --steps 1540
```

`--lora-rank R` fixes every parameter of the checkpoint and trains PEFT's LoRA on the decoder layers' projections:
each checkpoint projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, Dory's
`g_proj`) computes `W x + scale B A dropout(x)`, `scale = alpha / R`, with `A` [R, in] initialised as PEFT does
(`kaiming_uniform_(a=sqrt(5))`, uniform in +-1/sqrt(in)) and `B` [out, R] at zero, so training starts from the
checkpoint exactly. The engine fuses `q/k/v_proj` and `gate/up_proj` into one module each; inside it every
projection still has its own `A` and `B` (one GEMM for the module's `A`s), so parameters, initialisation and function
are PEFT's on the unfused model.

- **Loops.** A looped layer runs its projections once per loop, and one delta serves every loop, as the weight it adds
  to does. `W + scale B A` is therefore the trained model exactly: the export merges the deltas into the weights, and
  the engine serves the result as any other checkpoint of the model (no adapter support needed).
- **Options** (defaults are PEFT's): `--lora-alpha` (8), `--lora-dropout` (0; one mask per projection),
  `--lora-rslora` (`scale = alpha / sqrt(R)`), `--lora-targets` (`all-linear`, every projection above; or names, or
  the aliases `qkv`, `gate_up`, `q`, `o`, ...; PEFT's own default for Llama-style models is `q_proj,v_proj`),
  `--lora-train-also REGEX` (base parameters trained along, e.g. `norm`; repeatable). `--freeze` still applies on top.
  The restart topology of a retrofit reads the q / k / v rows of its `qkv` weight directly for its messages, so those
  projections are refused there.
- **Variants** (`--lora-variant`, one interface to compare them): `peft` (the default, above); `fused`: one `A` and
  `B` per engine module, the shards of a fused module sharing `A` (fewer parameters, another function class). A
  `fused` adapter is still written per projection (each shard the shared `A` and its rows of `B`: the same function).
- **Output.** `--lora-export both` (the default) writes `hf/`, the merged checkpoint in the source's format, and
  `adapter/` in PEFT's format: `adapter_model.safetensors` (`base_model.model.<module>.lora_A.weight` / `lora_B.weight`,
  float32, under the module names transformers gives the model: Dory's checkpoint names differ, the model file maps
  them) and `adapter_config.json` (`peft_type: LORA`), which `PeftModel.from_pretrained` loads on the HF model of the
  checkpoint (tested on transformers' Dory: the same logits as the trained model). `simpleloop_adapter.json` records the
  base (a hash of its config) and the run; `trained_params.safetensors` holds the `--lora-train-also` parameters
  (SimpleLoop only). `merged` or `adapter` writes one of them. `python -m simpleloop.train.lora merge --base MODEL
  --adapter DIR --out DIR` merges an adapter later (the same weights as `hf/`); it also takes LoRA adapters PEFT wrote
  for these projections (no rank or alpha patterns, DoRA or LoRA bias), and refuses a base whose config differs from
  the one trained on.
- **Checkpoints.** Resumable checkpoints hold the deltas (and parameters trained along) and their optimizer state
  only; a resumed run reads the fixed base from `--model` again, and refuses other LoRA settings.
- **Memory and speed.** No gradient or optimizer state is kept for the fixed parameters, and their weight gradients
  are not computed (the MFU counts 4 x instead of 6 x their parameters per token). Under FSDP the fixed base stays
  out of FSDP, in the compute dtype (bf16) when that holds its values exactly (a bf16 checkpoint's): no fp32 master
  copy, no all-gather; the deltas form a single FSDP unit (no FSDP hooks on every layer visit). A module adds its
  deltas inside its GEMMs (forward: `scale (x A^T) B^T` written by one small `addmm`, `A` its projections' `A`s
  stacked once per forward and `B` their `B`s as one block matrix, and the base product added to it by the base
  GEMM; backward: the deltas' input gradient written first and the base's added to it), instead of separate passes
  over the module's output for the delta, its scale and the sum. One B200, Ouro-1.4B, rank 16, depth 4, 16k tokens
  per micro-batch of SFT data: 37.1k tokens/s (35.1% MFU) in 127 GB with the default `--recompute auto`, which keeps
  every layer visit's activations there ([Memory](#memory)); 35.6k with an H200's memory (87 of the 96 visits kept);
  26.1k in 17.2 GB with `--recompute layer` (the `fused` variant measured 23.8k against `peft`'s 23.4k there, before
  the trainer's host-side changes). Full-parameter training: 30.6k in 143 GB.

From Python: `TrainConfig(..., lora_rank=16, lora_targets=("all-linear",))`; `simpleloop.train.lora` has
`apply_lora`, `merge_state`, `save_adapter`, `load_adapter` and `merge_adapter`.

## Retrofit: a dense Qwen3 into a gated shallow loop

```bash
python -m simpleloop.train.retrofit --base /models/Qwen3-1.7B-Base --out /ckpt/qwen3-1.7b-loop \
    --loop-layers 11:17 --loops 2 --max-loops 3
```

Layers [11, 17) become a block that runs 1 to 3 times per request (default 2), each pass with its own KV
(`per_loop`; other layouts for passes 2+ below. A slot that every pass overwrites, `last_loop`, is refused: pass 1
of a new token would read the last pass's KV of earlier tokens, so decoding at depth 2+ would no longer be the
dense model). Pass 1 is the dense model; in
passes 2 and 3 every residual write of the block goes through a gate, `h <- h + g * f(h)`, one vector per
(layer, pass, attention or MLP). Gates start at exactly 0 (`--gate-init`), so the converted checkpoint
computes exactly what the base computes at every depth: in the engine its logits and greedy generations equal
the dense model's bit for bit. The checkpoint keeps every base tensor under its name and adds
`model.layers.{i}.loop_gate_attn` / `loop_gate_mlp`; `config.json` gets `architectures:
["Qwen3LoopForCausalLM"]` and a `loop_config` (loop range, depth range 1-3, `per_loop` KV, gate init,
provenance: the base by its Hub id or directory name). Without `--loop-layers` the block is centred at half
depth over about a fifth of the layers. `--max-loops` is at least 2. `--out` must be a new or empty directory
(not the base, nor a directory with files in it): the conversion is written beside it and renamed into place
when complete, so a failed one leaves nothing behind. The copy carries the base's tokenizer-type files and
`auto_map` modules, as an export does.

Passes 2+ can also get parameters of their own: `--pass-lora-rank 16` adds a LoRA delta of that rank to the
block's projections in those passes (`--pass-lora-targets qkv,o,gate_up,down`, `--pass-lora-scale` = alpha /
rank, default 1), and `--pass-norms` gives them their own RMSNorm weights. They start as no-ops (LoRA B = 0,
norms copied from the base), so the converted model is still the base at every depth; train them with a larger
learning rate, e.g. `--lr-mult loop_lora=10 --lr-mult 'loop_.*norm=10' --no-decay loop_lora`. The engine serves
such checkpoints directly (one GPU per model replica: retrofitted checkpoints support neither tensor parallelism nor a layer split yet).

### Loop mechanics of passes 2+

Three more converter options change how passes 2+ work. Each one starts as a no-op, so the converted checkpoint
is still the base model bit for bit at every depth. The engine serves each one (CUDA graphs, mixed depths in a
batch, chunked prefill, prefix cache) and the trainer trains it:

| Option | What passes 2+ do | Tensors added (per looped layer `i`) | At conversion |
|---|---|---|---|
| `--token-gates` | every gated residual write is also scaled per token: `h <- h + g * sigmoid(x . w + b) * f(x)`, `x` the branch's normed input (GLM-5.4) | `loop_token_gate_{attn,mlp}` [max_loops - 1, hidden], `..._bias` [max_loops - 1] | `w = 0`, `b = --token-gate-bias` (0) |
| `--kv-policy share_prev` | read pass 1's KV and write none (`share_prev(k)`: passes 1..k own a slot, later ones read pass k's) | none | KV as the base for `k = 1` |
| `--kv-policy 'first_global_window(w)'` | attend to pass 1's KV (global) and to their own KV of the last `w` tokens (local), mixed per head by `g = sigmoid(q_h . u_h + c_h)`: `g * global + (1 - g) * local` (IQuest) | `self_attn.loop_window_gate` [max_loops - 1, heads, head_dim], `..._bias` [max_loops - 1, heads] | `u = 0`, `c = --window-gate-bias` (0) |
| `--topology restart` | restart from the prelude output and read the previous pass's output through gated rank-r messages added to the q / k / v and MLP inputs (Inkling 2 Mini) | `loop_messages.{q,k,v,mlp}.down_weight` [r, 2 hidden], `forget_weight` / `gain_weight` [hidden, r] | `W_f = W_g = 0` (closed) |

- **Per-token gates.** The vector gate stays at `--gate-init` (0) and carries the exact zero. The token gate
  starts at `sigmoid(0) = 0.5`, its steepest point, so its first gradients are not saturated. A very negative
  bias would never reach exactly 0 and would start saturated.
- **`share_prev`.** The KV of passes 2+ costs nothing: bytes per token as in the base model. A later pass's query
  reads the keys and values pass k wrote for this token and earlier ones.
- **`first_global_window(w)`.** Bytes per context token are the base model's. The window slots add a fixed
  `w` rows per running request and layer visit (their own KV pool, as IQuest's). The gate starts at 0.5, but the
  residual gate (0) still makes the pass a no-op.
- **`restart`.** A gate is `x' = (1 - tanh(W_f g)) x + tanh(W_g g) m` with `g = W_down [norm(x); norm(m)]`
  (`--message-rank`, default 64). `m` is the previous pass's output, normalised and scaled by the branch's norm
  weight. The q / k / v messages reach the projections as extra GEMMs on the q / k / v weight rows (`--message-targets attn,mlp`
  shares one gate for q, k and v). Every pass starts from the prelude output, and pass 2 with closed gates
  recomputes pass 1 exactly. In a batch that mixes depths, every pass runs over the whole batch (the stopped
  requests keep their state, as in a depth graph): the GEMMs keep pass 1's shapes, so the recomputation stays bit
  for bit, at the cost of the shallow requests' share of the later passes. There are no residual gates, and the
  KV is `per_loop`. The option does not combine
  with `--token-gates`, a non-zero `--gate-init`, per-pass LoRA / norms, or the other KV layouts.

KV bytes per token on Qwen3-1.7B (28 layers of 8 KV heads x 128, loop [11, 17), bf16; base 114688 B):

| Layout (3 passes) | Bytes per context token | Extra |
|---|---|---|
| `per_loop` | 163840 (1.43x) | |
| `share_prev` | 114688 (1.0x) | |
| `share_prev(2)` | 139264 (1.21x) | |
| `first_global_window(64)` | 114688 (1.0x) | 12 window slots x 64 rows x 4096 B = 3 MiB per running request |

Learning rates: `--lr-mult loop_token_gate=10 --lr-mult loop_window_gate=10 --lr-mult loop_messages=10
--no-decay loop_` (the step metrics in `train_log.jsonl` record the gates' activations: `token_gate_{attn,mlp}_pP_{mean,std}`,
`window_gate_pP_*`, `msg_{target}_pP_{gain,forget}_*`. The logged parameter statistics are `tgate_*`, `wgate_*`
and `msg_*_{gain,forget}_abs{mean,max}`, beside `gate_*`).

Train it with the retrofit loss, the base model as the teacher, and a twin as the control:

```bash
COMMON="--data /data/mix/train.bin --val-data /data/mix/val_fineweb.bin --eval-depths 1,2,3 \
  --loss retrofit --teacher /models/Qwen3-1.7B-Base --lr 3e-5 --lr-mult loop_gate=33 --no-decay loop_gate \
  --steps 6000 --tokens-per-micro 16384"
torchrun --nproc_per_node 8 -m simpleloop.train --model /ckpt/qwen3-1.7b-loop --out /ckpt/loop $COMMON \
    --depth 'schedule:fixed:2@1200;uniform:2-3' --depth-override 1:0.125
torchrun --nproc_per_node 8 -m simpleloop.train --model /ckpt/qwen3-1.7b-loop --out /ckpt/twin $COMMON --twin
```

- **Loss** (`retrofit`): cross-entropy at the final exit, plus 0.3 x cross-entropy at the pass-1 exit when the
  micro-batch loops, plus 0.1 x KL(base || model) at the pass-1 exit (the frozen base model is the teacher).
- **Depth**: a fixed depth 2 first, then 2 or 3; one rank in eight runs depth 1 (served: it is the dense
  model).
- **Twin** (`--twin`): the same run with looping off (depth 1, same data, loss and learning rate), the control
  any gain must be measured against.

A teacher other than the trained checkpoint reads the model's token ids, and the KL compares logits column by
column, so it must have the same `vocab_size` and the same tokenizer files (the same contents; their location does
not matter). A teacher that differs, or one with no tokenizer file to compare, is refused before the first step.

Serve the trained checkpoint with per-request depth:

```bash
python -m simpleloop.launch_server --model-path /ckpt/loop/hf --max-loops 3
curl localhost:30000/generate -d '{"text": "...", "sampling_params": {"max_new_tokens": 64, "num_loops": 3}}'
```

Dense `Qwen3ForCausalLM` checkpoints are served too (the base, the twin), on the same kernels.

### Source architectures

The retrofit converts five Hugging Face architectures with the same options (`--loop-layers`, gates, per-pass
LoRA and norms). One model file, `models/qwen3_loop.py`, serves each dense source and its conversion; the
differences between the families are a table read from `config.json` (`arch_spec`), not separate code paths:

| Source `architectures` | Converted to | What differs from Qwen3 | Tested on |
|---|---|---|---|
| `Qwen3ForCausalLM` | `Qwen3LoopForCausalLM` | (q / k RMSNorm per head) | `Qwen/Qwen3-1.7B-Base` |
| `LlamaForCausalLM` | `LlamaLoopForCausalLM` | no q / k norm; `attention_bias` / `mlp_bias` if set; Llama-3 / linear rope scaling | `HuggingFaceTB/SmolLM2-1.7B` |
| `Qwen2ForCausalLM` (Qwen2, Qwen2.5) | `Qwen2LoopForCausalLM` | q / k / v bias, no q / k norm; sliding window only with `use_sliding_window` (layers from `max_window_layers` on) | `Qwen/Qwen2.5-1.5B` |
| `MistralForCausalLM` | `MistralLoopForCausalLM` | no q / k norm; `sliding_window` on every layer | `h2oai/h2o-danube-1.8b-base` (4096-token window; its 80-wide heads run on FlashAttention 4: trtllm-gen and FlashInfer have no kernel for them) |
| `Qwen3MoeForCausalLM` | `Qwen3MoeLoopForCausalLM` | sparse-MoE MLPs (softmax router, top-k, optional renormalisation, `mlp_only_layers`, `decoder_sparse_step`) | `Qwen/Qwen3-30B-A3B-Base` (128 experts, top-8) |

The converted `config.json` keeps the source's `model_type` with a `_loop` suffix, so Hugging Face tooling does
not load it as the plain family. Sliding-window layers keep their window in every pass (each pass has its own
windowed KV). Only SiLU-gated MLPs are converted (`hidden_act: silu`, all five families' default).

**Qwen3-MoE.** The experts are served in bf16 by the engine's grouped expert GEMMs (Triton, captured in CUDA
graphs) on one GPU: no tensor or expert parallelism (Qwen3-30B-A3B takes 61 GB of a B200). In the block,
passes 2+ reuse the routers and experts of pass 1; per-pass LoRA applies to the attention projections only
(`--pass-lora-targets qkv,o`, the default when the block holds MoE layers; `gate_up` / `down` are refused
there). Training adds the router load-balancing loss of Hugging Face's Qwen3-MoE (Switch-Transformer style:
number of experts x the sum over experts of the fraction of routed tokens times the mean router probability,
over every MoE layer visit of the step, pass 2+ visits included) with `--router-aux-loss-coef` (the checkpoint's
`router_aux_loss_coef` is 0.001; default 0, off). Routers can be frozen like any parameter:

```bash
torchrun --nproc_per_node 4 -m simpleloop.train --model /ckpt/qwen3-30b-a3b-loop --out /ckpt/moe-loop \
    --data /data/mix/train.bin --loss final --depth uniform:1-3 --router-aux-loss-coef 0.001 \
    --freeze 'mlp\.gate\.' \
    --freeze '^model\.embed_tokens\.' --freeze '^lm_head\.' --freeze '^model\.norm\.' \
    --freeze '^model\.layers\.([0-9]|1[0-8]|29|3[0-9]|4[0-7])\.' \
    --lr 1e-4 --lr-mult loop_gate=10 --no-decay loop_gate --no-decay loop_lora
```

`mlp\.gate\.` matches the routers (`model.layers.{i}.mlp.gate.weight`) and nothing else. What fits: the
trainer keeps every FSDP unit unsharded for the whole step, so all of Qwen3-30B-A3B's 30.5B parameters are
held in bf16 on every GPU (61 GB), plus fp32 gradients of the trained ones and the sharded fp32 master weights
and AdamW state. Full fine-tuning does not fit a B200 (about 230 GB per GPU on eight). The command above (the
loop block trained, layers 19-28, routers and everything else frozen, no teacher, 4096 tokens per
micro-batch) took 124 GiB per B200 on four; a bf16 teacher for the retrofit loss would add 61 GB per GPU.
Expert parallelism is not implemented.

## A depth head for `num_loops="auto"`

A depth head chooses each request's depth from its prompt ([automatic depth](loop_depth.md#automatic-depth-num_loopsauto)).
It is trained on the frozen model in three steps with `simpleloop.train.depth_head`:

```bash
python -m simpleloop.train.depth_head table --model /models/Ouro-1.4B --data examples.jsonl --out table.pt
python -m simpleloop.train.depth_head fit --table table.pt --out depth_head.safetensors --delta 0.02
python -m simpleloop.train.depth_head export --model /models/Ouro-1.4B --head depth_head.safetensors \
    --out /models/Ouro-1.4B-auto
```

- **Examples** are JSON lines `{"prompt", "continuation", "source"}`. Each field is text or token ids. A text
  prompt is tokenized as the engine tokenizes it; the continuation is tokenized without special tokens. Use
  prompts like the ones you will serve, with a continuation you want the model to predict well (a gold answer,
  the rest of a document).
- **`table`** runs one teacher-forced forward per batch of examples at the deepest depth K, keeping every
  exit. From it, each example gets:
    - the mean cross-entropy of its continuation after each depth, L^(t) for t = 1 … K;
    - the head's input: the looped block's pass-1 output over the prompt's decision window (`--window`, the
      engine's `chunked_prefill_size`), pooled as the engine pools it. The window is recorded in the table and
      in the fitted head's configuration (`window`); serve the head with `--chunked-prefill-size` equal to it,
      since the engine decides on a prompt's first `chunked_prefill_size` tokens (longer prompts are otherwise
      scored on other rows than in training);
    - zero-training readouts at the last prompt token: each exit's next-token margin and entropy, and the
      change of the block's output between passes.

    The table is one file, so heads and thresholds can be refit without the model.
- **`fit`** labels depth t as "continue" when some deeper depth lowers the loss by more than `--delta`:
  y_t = 1[min over t' > t of L^(t') < L^(t) − δ]. It then fits one logistic regression per t on standardized
  features, with binary cross-entropy, class weights (each class weighs the same in total) and an L2 penalty
  chosen on a held-out split (`--val-frac`, in (0, 1); the split needs at least 1 held-out and 2 training
  examples, and the table's features and losses must be finite). The report gives each output's positive rate,
  validation AUC and accuracy, at the head's threshold (`val_acc_tau`: continue when the score is at least
  `tau`, as the engine decides) and at 0.5 (`val_acc_0.5`). The standardization is folded into the weights, so
  the served head is exactly `sigmoid(u_t · pool(z) + b_t)`. `--sources` restricts the fit to some of the examples' sources; `--k-min`
  forces at least that depth and `--max-loops` fits a head over a smaller K (e.g. `--k-min 2 --max-loops 3`
  chooses between depths 2 and 3); `--tau` sets the threshold the head declares (the engine's
  `depth_head_tau` overrides it); `--no-class-weights` fits plain binary cross-entropy.
- **`export`** writes a checkpoint directory that serves the head. `--out` must be a new or empty directory
  (links of an earlier export would stay). The source checkpoint's files are linked (absolute links: copy the
  directory with `cp -rL` to move or publish it), `config.json` gets `loop_config.depth_head`, and the head goes
  in `depth_head.safetensors` (`depth_head.weight`, `depth_head.bias`, float32, its configuration in the file's
  metadata). A head file can also be passed to the engine directly (`depth_head=`): the fitted file, an
  export's `depth_head.safetensors`, or the export directory itself.

**Measure before serving a head.** On Ouro-1.4B and Dory1.0-4B (GSM8K, ARC-Challenge, HellaSwag), heads
fitted this way did not beat a random mixture of fixed depths at the same mean depth.

- On GSM8K they sent prompts shallow: the loss of the gold solution stops improving at depth 2, but
  generation accuracy keeps rising.
- A table can instead hold 1 − correctness of generations at each fixed depth as its "loss" (`losses`, one column
  per depth). Fit such a table with `--delta 0 --no-class-weights`; balanced class weights make the rare
  "continue" labels of the deeper outputs stop requests too early.
- Even so, gains were within a point or two of the mixture.

Compare a head against fixed depths, on your own traffic, at equal compute.

The trainer's model loader and `export_hf` ignore a head: continued training of a checkpoint that carries one
drops it, since its features change with the model.

## Checks

- `scripts/check_train_parity.py MODEL`: the bf16 training forward against the engine's prefill on real
  weights (both measured against the float32 engine; the bf16 envelope rule of the tests). Prints a `PARITY`
  JSON line and exits with status 1 when the check fails.
- `scripts/check_retrofit_identity.py BASE CONVERTED`: the converted checkpoint equals the base in the engine
  at depth 1, 2 and 3. Prints an `IDENTITY` JSON line and exits with status 1 when the check fails.
- `scripts/eval_loop_lm.py MODEL --data-dir DIR --depths 1,2,3` (`python -m simpleloop.bench text accuracy`,
  [Benchmarking](../developer_guide/benchmarking.md#text-accuracy)): GSM8K (8-shot), MMLU (5-shot subset), HellaSwag and
  ARC-Challenge through the engine at each depth (`--per-item` keeps every item's correctness;
  `--tasks gsm8k --gsm8k-split train` scores the 7465 GSM8K training problems instead of the 1319 test ones,
  a paired standard error about 2.4 times smaller, valid when neither checkpoint trained on them).
- `scripts/compare_evals.py ARM.json TWIN.json`: paired comparison of two `--per-item` results (difference,
  its paired standard error, McNemar p-value per task and depth): the way to compare an arm with its twin. It
  refuses two results that scored different items (each result records its GSM8K split and MMLU seed).
