"""FSDP2 check of the trainer (run under torchrun; tests/test_train_gpu.py launches it).

Trains a checkpoint for a few steps and reports, per optimizer step, how many all-gathers and
reduce-scatters FSDP2 issued (loop-aware wrapping: one of each per FSDP unit and step, whatever the
depth and the number of micro-batches), then saves the final parameters (rank 0) for a comparison with
a one-rank run over the same micro-batches.

    torchrun --nproc_per_node 2 scripts/check_train_fsdp.py --ckpt DIR --data train.bin --out params.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

COUNTS = {"all_gather": 0, "reduce_scatter": 0}


def _counting(name, fn):
    def wrapped(*a, **k):
        COUNTS[name] += 1
        return fn(*a, **k)

    return wrapped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--depth", default="fixed:3")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--attention", default="sdpa")
    ap.add_argument("--override", default=None, help="K:F rank override (ranks at different depths)")
    ap.add_argument("--loss", default="final")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--allow-untrained", action="store_true")
    ap.add_argument("--router-aux-loss-coef", type=float, default=0.0)
    ap.add_argument("--freeze", action="append", default=[])
    ap.add_argument("--resume-at", type=int, default=0, help="save a checkpoint before this step and resume from it")
    ap.add_argument("--export", action="store_true", help="export HF at the end and check it against the full state")
    args = ap.parse_args()
    dist.all_gather_single = _counting("all_gather", dist.all_gather_single)
    dist.reduce_scatter_single = _counting("reduce_scatter", dist.reduce_scatter_single)
    from simpleloop.train.trainer import LoopTrainer, TrainConfig

    def build(resume: bool) -> LoopTrainer:
        return LoopTrainer(TrainConfig(
            model_path=args.ckpt, out_dir=args.out + ".run", data=args.data, eos_id=0, tokens_per_micro=args.tokens,
            max_seq_len=64, grad_accum=args.accum, steps=args.steps, lr=1e-3, warmup_steps=1, depth=args.depth,
            dtype=args.dtype, attention=args.attention, resume=resume, seed=1, loss=args.loss, teacher=args.teacher,
            allow_untrained_loop_config=args.allow_untrained, router_aux_loss_coef=args.router_aux_loss_coef,
            freeze=args.freeze,
            depth_override=tuple(float(x) for x in args.override.split(":")) if args.override else None))

    grads: list[dict] = []
    after_adamw = {}

    def record(tr: LoopTrainer) -> None:
        step_fn = tr.optimizer.step

        def recording_step(*a, **k):  # every step's reduced gradients, unsharded (collective: all ranks call)
            g = {}
            for name, p in tr.model.named_parameters():
                if p.grad is not None:
                    t = p.grad.detach()
                    g[name] = (t.full_tensor() if hasattr(t, "full_tensor") else t).float().cpu()
            grads.append(g)
            out = step_fn(*a, **k)
            after_adamw.update(COUNTS)
            return out

        tr.optimizer.step = recording_step

    tr = build(False)
    trainers = [tr]
    record(tr)
    units = len(tr.layers) + 1
    per_step = []
    ahead = {k: 0 for k in COUNTS}
    for step in range(args.steps):
        if args.resume_at and step == args.resume_at:  # a checkpoint while the next step is gathered, resumed by a new
            tr.save_checkpoint()  # trainer (the old one's ahead all-gathers serve no step)
            tr = build(True)
            assert tr.step == step, (tr.step, step)
            trainers.append(tr)
            record(tr)
            ahead = {k: 0 for k in COUNTS}
        before = dict(COUNTS)
        m = tr.train_step()
        # (collectives issued after AdamW gather the next step's parameters while the GPU finishes this step: the next
        # step's)
        own = {k: after_adamw[k] - before[k] + ahead[k] for k in COUNTS}
        ahead = {k: COUNTS[k] - after_adamw[k] for k in COUNTS}
        per_step.append(own | {"loss": m["loss"], "depths": m["depths"]})
    full = tr.full_state_dict()
    export_ok = None
    if args.export:  # the HF export taken right after a step, against the full fp32 state (collective)
        from safetensors.torch import load_file

        from simpleloop.train.model_io import export_hf_state_dict

        tr.export_hf(args.out + ".hf")
        if tr.rank == 0:
            want = export_hf_state_dict(tr.model, full)
            got = load_file(os.path.join(args.out + ".hf", "model.safetensors"))
            if "lm_head.weight" in got and "lm_head.weight" not in want:  # (tied: the export writes a copy)
                want["lm_head.weight"] = want["model.embed_tokens.weight"]
            bad = sorted(set(got) ^ set(want)) or [k for k, v in got.items() if not torch.equal(v, want[k].to(v.dtype))]
            export_ok = bad[:4] if bad else True
    if tr.rank == 0:
        torch.save({k: v.float() for k, v in full.items()}, args.out)
        torch.save(grads, args.out + ".grads")
        print("RESULT " + json.dumps({"world": tr.world, "units": units, "steps": per_step, "export_ok": export_ok}),
              flush=True)
    for t in reversed(trainers):
        t.close()


if __name__ == "__main__":
    main()
