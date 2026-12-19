"""``python -m simpleloop.train`` (one GPU) or ``torchrun --nproc_per_node N -m simpleloop.train`` (FSDP2).

Example (continued training of Dory at depths 1-4):

    torchrun --nproc_per_node 8 -m simpleloop.train --model /models/Dory1.0-4B-BF16 \\
        --data /data/pilot/train.bin --val-data /data/pilot/val_fineweb_edu.bin --out /ckpt/dory-ct \\
        --depth uniform:1-4 --steps 500 --lr 3e-5 --tokens-per-micro 16384 --grad-accum 2

Writes ``train_log.jsonl``, resumable checkpoints ``ckpt-NNNNNNN/`` and the final HF checkpoint
``hf/`` (serve it with ``python -m simpleloop.launch_server --model-path <out>/hf``).

LoRA SFT of Ouro on chat data (``python -m simpleloop.train.data chat``): add ``--lora-rank 16``; ``hf/`` is then the
merged checkpoint and ``adapter/`` the deltas alone (PEFT's adapter format).
"""

from __future__ import annotations

import argparse
import json
import logging

from simpleloop.train.lora import DEFAULT_TARGETS
from simpleloop.train.trainer import LoopTrainer, TrainConfig


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m simpleloop.train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--model", required=True, help="checkpoint directory (or HF hub id) to train from")
    a("--out", required=True, help="output directory (logs, checkpoints, hf/)")
    a("--data", required=True, help="packed token file (python -m simpleloop.train.data)")
    a("--val-data", action="append", default=[], help="held-out token file (repeatable)")
    a("--eos-id", type=int, default=None)
    a("--tokens-per-micro", type=int, default=16384)
    a("--max-seq-len", type=int, default=4096)
    a("--grad-accum", type=int, default=1)
    a("--steps", type=int, default=100)
    a("--lr", type=float, default=3e-5)
    a("--min-lr-ratio", type=float, default=0.1)
    a("--warmup-steps", type=int, default=10)
    a("--schedule", default="cosine", choices=["cosine", "linear", "constant"])
    a("--weight-decay", type=float, default=0.1)
    a("--grad-clip", type=float, default=1.0)
    a("--depth", default="default", help="fixed:R | uniform:LO-HI | categorical:R=P,... | "
                                          "curriculum:ramp=N,then=R=P,... | default (the checkpoint's)")
    a("--depth-override", default=None, help="K:F: a rotating fraction F of the ranks runs depth K on every "
                                             "micro-batch (elastic-depth training; e.g. 1:0.125)")
    a("--bptt-last-k", type=int, default=None, help="truncated backprop: gradients through the last k loops")
    a("--recompute", default="auto", choices=["auto", "layer", "none"],
      help="layer visits whose activations are recomputed in backward: auto (as few as fit --recompute-budget, "
           "measured in the first step), layer (every visit), none")
    a("--recompute-budget", type=float, default=0.85, help="auto recompute: the fraction of the GPU's memory to plan for")
    a("--loss", default="final", help="final | per_loop:w1,w2,... | retrofit[:exit1=0.3,kd=0.1]")
    a("--teacher", default=None, help="frozen teacher checkpoint for distillation ('base': --model)")
    a("--router-aux-loss-coef", type=float, default=0.0,
      help="sparse-MoE models: weight of the router load-balancing loss (0: off; Qwen3-MoE pretrained with 0.001)")
    a("--teacher-depth", type=int, default=None)
    a("--attention", default="auto", choices=["auto", "fa4", "fa3", "sdpa"])
    a("--deterministic", action="store_true", help="deterministic attention backward")
    a("--no-fsdp", action="store_true")
    a("--no-fused-ops", action="store_true",
      help="reference PyTorch ops in training forwards (no torch.compile, no fused Dory nGPT ops)")
    a("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    a("--max-loops", type=int, default=None)
    a("--kv-policy", default=None)
    a("--allow-untrained-loop-config", action="store_true")
    a("--lr-mult", action="append", default=[], help="REGEX=MULT: learning-rate multiplier (repeatable)")
    a("--freeze", action="append", default=[], help="REGEX of parameters kept fixed (repeatable)")
    a("--no-decay", action="append", default=[], help="REGEX of >= 2-D parameters without weight decay")
    a("--packing", default="auto", choices=["auto", "stream", "docs"],
      help="micro-batches of consecutive tokens (stream) or of whole documents, padded (docs); auto: docs for data "
           "with a loss mask (SFT data from `python -m simpleloop.train.data chat`)")
    a("--lora-rank", type=int, default=0, help="LoRA: train rank-R deltas on the decoder layers' projections, the base "
                                               "fixed (0: train every parameter)")
    a("--lora-alpha", type=float, default=8.0, help="LoRA scale = alpha / rank (PEFT's default alpha: 8)")
    a("--lora-rslora", action="store_true", help="LoRA scale = alpha / sqrt(rank) (PEFT's use_rslora)")
    a("--lora-variant", default="peft", choices=["peft", "fused"],
      help="peft: one delta per checkpoint projection, as PEFT (default); fused: one per engine module (q/k/v and "
           "gate/up share A)")
    a("--lora-dropout", type=float, default=0.0)
    a("--lora-targets", default=",".join(DEFAULT_TARGETS),
      help="comma-separated checkpoint projections (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, "
           "g_proj: Dory's output gate), all-linear (every one), or aliases (qkv, gate_up, q, o, ...)")
    a("--lora-train-also", action="append", default=[], help="REGEX of base parameters trained with the deltas "
                                                             "(repeatable; e.g. norm)")
    a("--lora-export", default="both", choices=["merged", "adapter", "both"],
      help="what exports write: the merged checkpoint (hf/), the adapter alone (adapter/), or both")
    a("--twin", action="store_true", help="the control run: looping off (depth 1), everything else unchanged")
    a("--seed", type=int, default=0)
    a("--save-every", type=int, default=0)
    a("--keep-last", type=int, default=2)
    a("--export-every", type=int, default=0)
    a("--log-every", type=int, default=1)
    a("--eval-every", type=int, default=0)
    a("--eval-micro-batches", type=int, default=8)
    a("--eval-depths", default="", help="comma-separated depths for held-out losses")
    a("--loss-chunk", type=int, default=8192)
    a("--peak-tflops", type=float, default=None)
    a("--no-resume", action="store_true", help="start over (--out-dir must not hold an earlier run)")
    a("--stop-after", type=int, default=None, help="end this run at that step (the schedule still spans --steps)")
    return ap


def config_from_args(args) -> TrainConfig:
    return TrainConfig(
        model_path=args.model, out_dir=args.out, data=args.data, val_data=args.val_data, eos_id=args.eos_id,
        tokens_per_micro=args.tokens_per_micro, max_seq_len=args.max_seq_len, grad_accum=args.grad_accum,
        steps=args.steps, lr=args.lr, min_lr_ratio=args.min_lr_ratio, warmup_steps=args.warmup_steps,
        schedule=args.schedule, weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        depth="fixed:1" if args.twin else args.depth, twin=args.twin, no_decay=tuple(args.no_decay),
        depth_override=None if args.twin or not args.depth_override else
        (int(args.depth_override.split(":")[0]), float(args.depth_override.split(":")[1])),
        bptt_last_k=args.bptt_last_k, recompute=args.recompute, recompute_budget=args.recompute_budget, loss=args.loss, teacher=args.teacher,
        router_aux_loss_coef=args.router_aux_loss_coef,
        teacher_depth=args.teacher_depth, attention=args.attention, deterministic=args.deterministic, fused_ops=not args.no_fused_ops,
        fsdp=False if args.no_fsdp else None, dtype=args.dtype, max_loops=args.max_loops, kv_policy=args.kv_policy,
        allow_untrained_loop_config=args.allow_untrained_loop_config,
        lr_mults={k: float(v) for k, v in (m.rsplit("=", 1) for m in args.lr_mult)}, freeze=args.freeze,
        packing=args.packing, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        lora_rslora=args.lora_rslora, lora_variant=args.lora_variant,
        lora_targets=tuple(t for t in args.lora_targets.split(",") if t), lora_train_also=args.lora_train_also,
        lora_export=args.lora_export,
        seed=args.seed, save_every=args.save_every, keep_last=args.keep_last, export_every=args.export_every,
        log_every=args.log_every, eval_every=args.eval_every, eval_micro_batches=args.eval_micro_batches,
        eval_depths=[int(x) for x in args.eval_depths.split(",") if x], loss_chunk=args.loss_chunk,
        peak_tflops=args.peak_tflops, resume=not args.no_resume, stop_after=args.stop_after,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    trainer = LoopTrainer(config_from_args(args))
    if trainer.rank != 0:
        logging.getLogger().setLevel(logging.WARNING)
    try:
        trainer.train()
        if trainer.rank == 0:
            print(json.dumps({"done": True, "step": trainer.step, "out": args.out}))
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
