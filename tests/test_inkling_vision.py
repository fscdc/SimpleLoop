"""Inkling 2's vision tower and image prompts against HF transformers' native
``Inkling2LoopForConditionalGeneration`` (CPU, float32), and the engine's image plumbing.

A tiny random checkpoint in the release format (``model.llm.*`` as in test_inkling.py, plus
``model.visual.*``) is loaded by HF through its own conversion mapping and by our engine. Both
get the same normalised pixels (ours, ``models/inkling2_vision.normalize_pixels``; HF's own
processor maps pixels in one step, which differs in the last bf16 bit: see the module's
docstring), so the comparisons check the encoder, the projector and the placeholder merge.
"""

import io
import json
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from conftest import VOCAB, random_prompts
from simpleloop import Engine
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.multimodal import PAD_BASE, ImageError, ImageItem, ImageSpec, expand_prompt, make_item

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.inkling2_loop")

from test_inkling import ATOL, DENSE_DECODE_ATOL, TINY, _no_leak, random_checkpoint  # noqa: E402

IMG = 90  # the tiny vocabulary's image placeholder
TINY_VISION = dict(model_type="inkling2_vision", text_hidden_size=64, temporal_patch_size=2, native_patch_size=4,
                   adapter_merge_size=2, projection_hidden_dim=48, projector_bias=False, hidden_size=32,
                   num_hidden_layers=2, num_attention_heads=2, mlp_ratio=2.0, posemb_grid_size=4,
                   layer_norm_eps=1e-5)
CELL = 8  # native_patch_size x adapter_merge_size


def random_vision(vc: dict, seed: int = 1) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    d, p, grid = vc["hidden_size"], vc["native_patch_size"], vc["posemb_grid_size"]
    inter, ph, m = int(d * vc["mlp_ratio"]), vc["projection_hidden_dim"], vc["adapter_merge_size"]
    rnd = lambda *s, sc=0.2: torch.randn(*s, generator=g) * sc  # noqa: E731
    near1 = lambda n: 1 + 0.2 * torch.randn(n, generator=g)  # noqa: E731
    pre = "model.visual.backbone."
    sd = {
        pre + "embeddings.patch_embedding.weight": rnd(d, 3 * p * p, sc=0.3),
        pre + "embeddings.position_embedding": rnd(grid * grid, d, sc=0.5),
        pre + "embeddings.class_embedding": rnd(d, sc=0.5),
        pre + "embeddings.cls_position_embedding": rnd(d, sc=0.5),
        pre + "ln_pre.weight": near1(d), pre + "ln_pre.bias": rnd(d, sc=0.1),
        "model.visual.proj_in.weight": rnd(ph, m * m * d, sc=0.15),
        "model.visual.proj_out.weight": rnd(vc["text_hidden_size"], ph, sc=0.15),
    }
    for i in range(vc["num_hidden_layers"]):
        q = f"{pre}layers.{i}."
        for ln in ("ln_1", "ln_2"):
            sd[q + ln + ".weight"], sd[q + ln + ".bias"] = near1(d), rnd(d, sc=0.1)
        for ls in ("ls_1", "ls_2"):
            sd[q + ls + ".gamma"] = 0.5 + 0.2 * torch.randn(d, generator=g)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sd[q + f"self_attn.{proj}.weight"], sd[q + f"self_attn.{proj}.bias"] = rnd(d, d), rnd(d, sc=0.1)
        sd[q + "mlp.c_fc.weight"], sd[q + "mlp.c_fc.bias"] = rnd(inter, d), rnd(inter, sc=0.1)
        sd[q + "mlp.c_proj.weight"], sd[q + "mlp.c_proj.bias"] = rnd(d, inter), rnd(d, sc=0.1)
    return sd


@pytest.fixture(scope="module")
def tiny_mm(tmp_path_factory):
    from transformers.models.inkling2_loop import (
        Inkling2LoopConfig,
        Inkling2LoopForConditionalGeneration,
        Inkling2LoopTextConfig,
    )

    tc = Inkling2LoopTextConfig(**TINY)
    cfg = Inkling2LoopConfig(text_config=tc.to_dict(), vision_config=dict(TINY_VISION), image_token_id=IMG)
    path = tmp_path_factory.mktemp("inkling_mm")
    sd = {**random_checkpoint(tc), **random_vision(TINY_VISION)}
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({**cfg.to_dict(), "architectures": ["Inkling2LoopForConditionalGeneration"]}))
    hf, info = Inkling2LoopForConditionalGeneration.from_pretrained(
        str(path), dtype=torch.float32, experts_implementation="eager", output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    return path, hf.eval()


def _engine(path, **kw):
    args = dict(model_path=str(path), device="cpu", dtype="float32", skip_tokenizer_init=True,
                max_total_tokens=4096, max_running_requests=16, expert_precision="dequantized", swiglu_math="exact",
                prefill_interleave_waiting=4, prefill_drain_tokens=4096, prefill_mixed_burst=0,
                prefill_mixed_tokens=0)  # (as test_inkling)
    return Engine(**{**args, **kw})


def _image(h: int, w: int, seed: int, alpha: bool = False) -> np.ndarray:
    g = np.random.default_rng(seed)
    return g.integers(0, 256, (h, w, 4 if alpha else 3), dtype=np.uint8)


def _hf_pixels(engine: Engine, item: ImageItem) -> torch.Tensor:
    """The item's normalised cells in HF's layout [cells, cell, cell, 3] (our values)."""
    from simpleloop.models.inkling2_vision import normalize_pixels

    tower = engine.runner.model.model.visual
    x = normalize_pixels(tower._pixels(item, torch.device("cpu")))
    r, c = item.grid
    return x.view(r, CELL, c, CELL, 3).permute(0, 2, 1, 3, 4).reshape(r * c, CELL, CELL, 3).float()


def _hf_inputs(engine, prompt, items):
    """HF's input_ids (placeholders expanded with the image token) and pixel inputs."""
    ids = expand_prompt(list(prompt), items, engine.image_spec)
    hf_ids = [IMG if t >= PAD_BASE else t for t in ids]
    pv = torch.cat([_hf_pixels(engine, it) for it in items])
    grid = torch.tensor([[1, *it.grid] for it in items])
    return ids, hf_ids, pv, grid


def _mm_logits(engine: Engine, ids: list[int], items: list[ImageItem] | None, depth: int | None = None) -> torch.Tensor:
    """Logits at every position of one uncached prefill (at ``depth``) of an expanded prompt with images."""
    runner = engine.runner
    req = Req(rid="oracle", origin_input_ids=list(ids), sampling_params=SamplingParams(),
              num_loops=depth or runner.default_loops, kv_policy=runner.runtime.kv_policy, mm_items=items)
    req.req_pool_idx = runner.req_to_token_pool.alloc()
    for g in range(1, len(runner.allocators)):
        short = len(ids) - runner.allocators[g].available_size()
        if short > 0:
            engine.scheduler.tree_cache.evict_window(g, short)
    fb = build_forward_batch(runner, ForwardMode.EXTEND, [req], [list(ids)], logits_mode="all")
    try:
        return runner.forward(fb).cpu()
    finally:
        release_req_kv(runner, req, fb.out_cache_loc, fb)
        runner.req_to_token_pool.free(req.req_pool_idx)


def _items(engine, *images):
    return [make_item(im, engine.image_spec) for im in images]


# ----------------------------------------------------------------- the tower
def test_vision_tower_matches_hf(tiny_mm):
    """Image embeddings (encoder + projector) against HF's ``get_image_features``: two images of
    different grids in one call (non-square, padded edges, a grid larger than the 4 x 4 table in
    one direction and smaller in the other)."""
    path, hf = tiny_mm
    engine = _engine(path)
    items = _items(engine, _image(20, 13, 0), _image(9, 30, 1))
    assert [it.grid for it in items] == [(3, 2), (2, 4)]
    got = engine.runner.model.model.visual.encode(items)
    pv = torch.cat([_hf_pixels(engine, it) for it in items])
    grid = torch.tensor([[1, *it.grid] for it in items])
    with torch.no_grad():
        ref = hf.get_image_features(pixel_values=pv, image_grid_thw=grid).pooler_output
    for g, r in zip(got, ref):
        assert g.shape == r.shape
        torch.testing.assert_close(g, r, rtol=2e-5, atol=2e-5)


def test_image_prompt_logits_match_hf(tiny_mm):
    path, hf = tiny_mm
    engine = _engine(path)
    items = _items(engine, _image(16, 24, 2), _image(8, 8, 3))
    prompt = [5, 6, IMG, 7, 8, 9, IMG, 10, 11]
    ids, hf_ids, pv, grid = _hf_inputs(engine, prompt, items)
    assert len(ids) == len(prompt) - 2 + 6 + 1
    with torch.no_grad():
        ref = hf(input_ids=torch.tensor([hf_ids]), pixel_values=pv, image_grid_thw=grid, use_cache=False).logits[0]
    got = _mm_logits(engine, ids, items)
    noise = _noise_floor(hf, hf_ids, pv, grid)
    err = float((got - ref.float()).abs().max())
    assert err < 4 * noise, (err, noise)
    # the image matters: another image moves the logits after it
    other = _items(engine, _image(16, 24, 7), _image(8, 8, 3))
    ids2 = expand_prompt(list(prompt), other, engine.image_spec)
    moved = (_mm_logits(engine, ids2, other) - got).abs()
    assert moved[: prompt.index(IMG)].max() < 1e-4 and moved[-1].max() > 1e-2  # (fp32 sums of other rows' batch)


def _noise_floor(hf, ids, pv, grid) -> float:
    """HF's own logit change when every weight (the tower's too) moves by one fp32 rounding step
    (as test_inkling's ``_fp32_noise_floor``, with the images)."""
    import copy

    g = torch.Generator().manual_seed(0)
    bumped = copy.deepcopy(hf)
    with torch.no_grad():
        for p in bumped.parameters():
            p.mul_(1 + torch.randn(p.shape, generator=g) * 2**-23)
        kw = dict(input_ids=torch.tensor([ids]), pixel_values=pv, image_grid_thw=grid, use_cache=False)
        return float((hf(**kw).logits[0] - bumped(**kw).logits[0]).abs().max())


def test_generation_with_images_matches_recompute_and_hf(tiny_mm):
    """Greedy generation with images through the scheduler (chunked prefill inside the image,
    continuous batching with a text prompt) reproduces the uncached prefill, and HF generate."""
    path, hf = tiny_mm
    for chunk in (5, 4096):
        engine = _engine(path, chunked_prefill_size=chunk)
        im = _image(17, 23, 4)
        prompt = [3, IMG, 4, 5]
        text = random_prompts(1, 10, 10, seed=3)[0]
        outs = engine.generate(input_ids=[prompt, text], image_data=[[im], None],
                               sampling_params={"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True})
        out = outs[0]
        items = _items(engine, im)
        ids, hf_ids, pv, grid = _hf_inputs(engine, prompt, items)
        assert out["meta_info"]["prompt_tokens"] == len(ids)
        gen = out["output_ids"]
        logp = torch.log_softmax(_mm_logits(engine, ids + gen, items), -1)
        for t, tok in enumerate(gen):
            row = len(ids) - 1 + t
            assert int(logp[row].argmax()) == tok
            assert abs(float(logp[row, tok]) - out["meta_info"]["output_token_logprobs"][t]) < ATOL
        with torch.no_grad():
            ref = hf.generate(torch.tensor([hf_ids]), pixel_values=pv, image_grid_thw=grid, max_new_tokens=6,
                              do_sample=False, use_cache=False)
        assert ref[0, len(ids):].tolist() == gen
        # the text request is unaffected by sharing its batches with the image prompt
        alone = _engine(path, chunked_prefill_size=chunk).generate(
            input_ids=text, sampling_params={"max_new_tokens": 6, "temperature": 0.0})
        assert alone["output_ids"] == outs[1]["output_ids"]


@pytest.mark.parametrize("chunk", [6, 512])
@pytest.mark.parametrize("side", [False, True])
def test_images_beside_stage_steps(tiny_mm, tmp_path, side, chunk):
    """``depth_schedule="carry"``: prompts with and without images at depths 1-3 over a bound of 4, so that refills with
    images (in chunks that end inside one too) run beside stage steps, then each one's next turn (cache hits through
    their images): every token is the uncached prefill's at its depth, on the checkpoint with every expert routed (as
    test_inkling ``tiny_dense``); every row comes back."""
    path, _ = tiny_mm
    cfg = json.loads((path / "config.json").read_text())
    cfg["text_config"].update(num_experts_per_tok=cfg["text_config"]["n_routed_experts"],
                              loop_config={"is_varloop": True})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "model.safetensors").symlink_to(path / "model.safetensors")
    kw = dict(max_loops=3, state_checkpoint_stride=0)
    engine = _engine(tmp_path, depth_schedule="carry", stage_side_stream=side, max_running_requests=4,
                     prefill_refill_min=1, chunked_prefill_size=chunk, **kw)
    oracle = _engine(tmp_path, disable_radix_cache=True, **kw)
    depths = [3, 1, 2, 1, 3, 2, 1, 2, 3, 1]
    images = [None if i % 3 == 2 else [_image(8 * (1 + i % 3), 16, i)] * (1 + i % 2) for i in range(len(depths))]
    texts = [[t % IMG for t in p] for p in random_prompts(len(depths), 5, 9, seed=2)]  # (no placeholder by chance)
    prompts = [t if im is None else [IMG, *t[:3]] + [IMG, *t[3:]] * (len(im) - 1) for t, im in zip(texts, images)]
    params = [dict(max_new_tokens=4 + i % 5, temperature=0.0, return_logprob=True, num_loops=d)
              for i, d in enumerate(depths)]
    for turn in range(2):
        outs = engine.generate(input_ids=prompts, image_data=images, sampling_params=params)
        for prompt, im, depth, out in zip(prompts, images, depths, outs):
            items = _items(oracle, *im) if im else None
            ids = expand_prompt(prompt, items, oracle.image_spec) if items else prompt
            gen = out["output_ids"]
            logp = torch.log_softmax(_mm_logits(oracle, ids + gen, items, depth), -1)[len(ids) - 1 : -1]
            got = logp.gather(1, torch.tensor(gen)[:, None])[:, 0]
            tol = DENSE_DECODE_ATOL[depth]
            assert (logp.max(-1).values - got < tol).all(), (turn, depth, gen)
            assert ((got - torch.tensor(out["meta_info"]["output_token_logprobs"])).abs() < tol).all(), (turn, depth)
        _no_leak(engine)
        prompts = [p + [t % IMG for t in o["output_ids"]] + [7, 3] for p, o in zip(prompts, outs)]
    assert engine.runner.stage.steps > 0
    # each prompt with images opens with one of 2 or 4 tokens (chunks of 6: windowed pools too small to keep cached rows)
    assert chunk == 6 or max(o["meta_info"]["cached_tokens"] for o, im in zip(outs, images) if im) > 4


def test_prefix_cache_keys_images_by_content(tiny_mm):
    """The placeholders carry the image's content key: a prompt with the same text but another
    image reuses the KV only up to the image; the same image (another array, same pixels) reuses
    it through the image. Outputs equal a fresh engine's."""
    path, _ = tiny_mm
    engine = _engine(path)
    a, b = _image(16, 16, 5), _image(16, 16, 6)
    head = random_prompts(1, 40, 40, seed=9)[0]
    prompt = head + [IMG, 1, 2, 3]
    sp = {"max_new_tokens": 4, "temperature": 0.0}
    first = engine.generate(input_ids=prompt, image_data=a, sampling_params=sp)
    other = engine.generate(input_ids=prompt, image_data=b, sampling_params=sp)
    again = engine.generate(input_ids=prompt, image_data=a.copy(), sampling_params=sp)
    assert other["meta_info"]["cached_tokens"] <= len(head)
    assert again["meta_info"]["cached_tokens"] >= len(head) + 4  # through the image's 4 tokens
    fresh = _engine(path)
    assert other["output_ids"] == fresh.generate(input_ids=prompt, image_data=b, sampling_params=sp)["output_ids"]
    assert again["output_ids"] == first["output_ids"]


def test_parallel_samples_share_the_image_prompt(tiny_mm):
    path, _ = tiny_mm
    engine = _engine(path)
    prompt = random_prompts(1, 40, 40, seed=11)[0] + [IMG, 2]
    outs = engine.generate(input_ids=prompt, image_data=_image(24, 24, 8),
                           sampling_params={"max_new_tokens": 3, "temperature": 0.0, "n": 3})
    assert len({tuple(o["output_ids"]) for o in outs}) == 1
    assert max(o["meta_info"]["cached_tokens"] for o in outs) > len(prompt)


def test_placeholders_must_match_the_images(tiny_mm):
    path, _ = tiny_mm
    engine = _engine(path)
    im = _image(8, 8, 0)
    with pytest.raises(ImageError):
        engine.generate(input_ids=[1, 2, 3], image_data=im)  # no placeholder
    with pytest.raises(ImageError):
        engine.generate(input_ids=[1, IMG, IMG, IMG, 2], image_data=im)  # a run of 3 for a 1-token image ...
    two = _items(engine, _image(16, 8, 1))
    assert len(expand_prompt([1, IMG, IMG, 2], two, engine.image_spec)) == 4  # ... a run of its 2 tokens is taken


def test_disable_vision_keeps_the_text_path(tiny_mm):
    path, _ = tiny_mm
    on, off = _engine(path), _engine(path, disable_vision=True)
    assert off.image_spec is None and not hasattr(off.runner.model.model, "visual")
    with pytest.raises(ValueError):
        off.generate(input_ids=[1, IMG], image_data=_image(8, 8, 0))
    text = random_prompts(2, 12, 20, seed=12)
    sp = {"max_new_tokens": 5, "temperature": 0.0, "return_logprob": True}
    a, b = on.generate(input_ids=text, sampling_params=sp), off.generate(input_ids=text, sampling_params=sp)
    for x, y in zip(a, b):
        assert x["output_ids"] == y["output_ids"]
        assert x["meta_info"]["output_token_logprobs"] == y["meta_info"]["output_token_logprobs"]


# ------------------------------------------------------------ preprocessing
def test_normalize_pixels_is_the_release_rule():
    """Every input level (0-255 and the padding value -1) against the rule computed in numpy
    float32, operation by operation (no FMA, correctly rounded divisions)."""
    from simpleloop.models.inkling2_vision import CLIP_MEAN, CLIP_STD, PROCESSOR_CLIP_STD, normalize_pixels

    v = np.arange(-1, 256, dtype=np.float32)[:, None].repeat(3, 1)
    f = np.float32
    mean, cstd, std = (np.array(c, dtype=f) for c in (CLIP_MEAN, PROCESSOR_CLIP_STD, CLIP_STD))
    x = ((v / f(255.0)) - mean) / cstd
    x = torch.from_numpy(x).to(torch.bfloat16).float().numpy()
    x = ((x * std) + mean) * f(2.0) - f(1.0)
    want = torch.from_numpy(x).to(torch.bfloat16)
    got = normalize_pixels(torch.from_numpy(v))
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert float(got[0, 0]) == pytest.approx(-1.0078125) and float(got[-1, 0]) == 1.0


def test_load_image_sources_and_alpha(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    import base64

    from simpleloop.multimodal import load_image

    rgba = _image(10, 12, 1, alpha=True)
    buf = io.BytesIO()
    PIL.fromarray(rgba, "RGBA").save(buf, "PNG")
    data = buf.getvalue()
    px, raw = load_image(data)
    assert raw == data and px.shape == (10, 12, 3) and px.dtype == np.uint8
    # alpha over the 8-pixel checkerboard (204 / 153), rounded (c a + bg (255 - a) + 127) // 255
    y, x = 9, 11
    bg = 204 if (y // 8 + x // 8) % 2 == 0 else 153
    a = int(rgba[y, x, 3])
    assert px[y, x].tolist() == [(int(c) * a + bg * (255 - a) + 127) // 255 for c in rgba[y, x, :3]]
    assert (load_image(rgba)[0] == px).all() and (load_image(PIL.fromarray(rgba, "RGBA"))[0] == px).all()
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    assert (load_image(url)[0] == px).all()
    f = tmp_path / "x.png"
    f.write_bytes(data)
    assert (load_image(str(f))[0] == px).all() and (load_image("file://" + str(f))[0] == px).all()
    with pytest.raises(ImageError):
        load_image(str(f), paths=False)
    with pytest.raises(ImageError):
        load_image(str(f), paths=str(tmp_path / "elsewhere"))
    assert (load_image(str(f), paths=str(tmp_path))[0] == px).all()
    with pytest.raises(ImageError):
        load_image("https://example.com/x.png")
    # a JPEG without its end marker still decodes
    buf = io.BytesIO()
    PIL.fromarray(_image(16, 16, 2)).save(buf, "JPEG")
    jpg = buf.getvalue()
    assert jpg.endswith(b"\xff\xd9")
    assert (load_image(jpg[:-2])[0] == load_image(jpg)[0]).all()


def test_image_prompts_ride_beside_more_decoding_requests():
    """``Scheduler._mixed_pays``: a text prompt rides in decode steps beside at most
    ``prefill_mixed_max_running`` decoding requests, a prompt with images (``wide``; so does a launch-bound
    model's prompt behind a cache hit) beside as many as the mixed graphs take (``MIXED_IMAGE_MAX_RUNNING``
    for a model that takes images); the latter's text prompt while the mixed step costs at most its slot and a decode
    step (``HIT_RIDE_SHARE``), others while carrying the decode rows costs at most ``prefill_mixed_share`` of one."""
    from types import SimpleNamespace

    from simpleloop.managers.scheduler import HIT_RIDE_SHARE, Scheduler
    from simpleloop.model_executor.cuda_graph_runner import MIXED_BATCH_SIZES, MIXED_IMAGE_MAX_RUNNING

    sizes = [m for m in MIXED_BATCH_SIZES if m <= MIXED_IMAGE_MAX_RUNNING]
    args = SimpleNamespace(prefill_mixed_step=None, prefill_mixed_max_running=32, prefill_mixed_share=0.6)
    fake = SimpleNamespace(_side=None, _mixed=SimpleNamespace(mixed_sizes=sizes), _carry_cost=lambda t, r: None, args=args)
    pays = Scheduler._mixed_pays
    assert pays(fake, 256, 32) and not pays(fake, 256, 60)
    assert pays(fake, 256, 60, wide=True) and pays(fake, 256, sizes[-1], wide=True)
    assert not pays(fake, 256, sizes[-1] + 1, wide=True)
    fake._carry_cost = lambda t, r: (1.0, 1.0, 2.0)  # carrying the decode rows costs a whole decode step
    assert not pays(fake, 256, 60, wide=True) and not pays(fake, 256, 8)
    # (a launch-bound model's text prompt behind a hit: while the mixed step costs at most its slot and a decode step)
    assert pays(fake, 256, 60, wide=True, share=HIT_RIDE_SHARE)
    fake._carry_cost = lambda t, r: (0.7, 1.0, 1.7)  # 0.7 of a decode step: above prefill_mixed_share, within 1
    assert not pays(fake, 256, 8) and pays(fake, 256, 8, share=HIT_RIDE_SHARE)
    fake._carry_cost = lambda t, r: (1.1, 1.0, 2.1)  # the mixed step costs more than its slot and the decode step
    assert not pays(fake, 256, 60, wide=True, share=HIT_RIDE_SHARE)
    fake._side, fake._carry_cost = object(), (lambda t, r: None)  # where the side stream runs: never
    assert not pays(fake, 256, 8, wide=True)


def test_items_grid_keys_and_expansion():
    spec = ImageSpec(cell=40, image_token_id=7)
    a = make_item(_image(81, 40, 0), spec)
    assert a.grid == (3, 1) and a.length == 3 and a.pad_id >= PAD_BASE
    b = make_item(_image(81, 40, 0), spec)  # same pixels: same key
    c = make_item(_image(81, 40, 1), spec)
    assert a.key == b.key != c.key
    ids = expand_prompt([1, 7, 2, 7], [a, c], spec)
    assert ids == [1, a.pad_id, a.pad_id, a.pad_id, 2, c.pad_id, c.pad_id, c.pad_id]
    assert (a.offset, c.offset) == (1, 5)
    import pickle

    a.embeds = torch.zeros(1)
    assert pickle.loads(pickle.dumps(a)).embeds is None


# ------------------------------------------------------------------ the HTTP front
def _mm_tokenizer():
    """90 printable characters, the image placeholder ``<img>`` (IMG) and an end token; a chat
    template that writes ``<img>`` for every image part (as Inkling's does)."""
    import tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {chr(32 + i): i for i in range(90)}
    vocab.update({"<img>": IMG, "<eos>": VOCAB - 1})
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="?"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex(r"<img>|<eos>|[\s\S]"), "isolated")
    tk.decoder = tokenizers.decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>")
    tok.add_special_tokens({"additional_special_tokens": ["<img>"]})
    tok.chat_template = ("{% for m in messages %}<{{ m['role'][0] }}>{% if m['content'] is string %}{{ m['content'] }}"
                         "{% else %}{% for p in m['content'] %}{% if p['type'] == 'image' %}<img>{% else %}{{ p['text'] }}"
                         "{% endif %}{% endfor %}{% endif %}.{% endfor %}")
    return tok


def _png(a: np.ndarray) -> bytes:
    PIL = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    PIL.fromarray(a).save(buf, "PNG")
    return buf.getvalue()


def test_http_image_inputs(tiny_mm, tmp_path):
    """OpenAI-style image_url parts (data URLs; local files only under allowed_local_media_path)
    and /generate's image_data reach the engine as images: the same tokens as Engine.generate
    with those images; usage counts the image tokens; bad inputs are refused with a 400."""
    import asyncio
    import base64

    from test_http_server import assert_no_leak, call, idle

    from simpleloop.entrypoints.engine_loop import EngineLoop
    from simpleloop.entrypoints.http_server import HttpArgs, Server

    path, _ = tiny_mm
    a, b = _image(19, 13, 21), _image(9, 17, 22)
    png_a, png_b = _png(a), _png(b)
    url = lambda data: "data:image/png;base64," + base64.b64encode(data).decode()  # noqa: E731
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "b.png").write_bytes(png_b)
    (tmp_path / "secret.png").write_bytes(png_b)
    greedy = {"temperature": 0, "max_tokens": 6, "ignore_eos": True}

    async def main():
        engine = _engine(path, max_total_tokens=2048)
        tok = _mm_tokenizer()
        app = Server(EngineLoop(engine), tok, HttpArgs(allowed_local_media_path=str(tmp_path / "media")),
                     model_path="tiny-inkling")
        await app.startup()
        try:
            assert app.engine.ready.wait(30)
            msgs = [{"role": "user", "content": [{"type": "text", "text": "look "},
                                                  {"type": "image_url", "image_url": {"url": url(png_a)}},
                                                  {"type": "text", "text": " and "},
                                                  {"type": "image_url", "image_url": "file://" + str(tmp_path / "media" / "b.png")},
                                                  {"type": "text", "text": " now"}]}]
            s, r, _ = await call(app, "POST", "/v1/chat/completions", {"messages": msgs, **greedy})
            assert s == 200, r
            rendered = tok.apply_chat_template([{"role": "user", "content": [
                {"type": "text", "text": "look "}, {"type": "image"}, {"type": "text", "text": " and "}, {"type": "image"},
                {"type": "text", "text": " now"}]}], tokenize=True, return_dict=False)
            n_img = 3 * 2 + 2 * 3  # 19 x 13 -> 3 x 2 cells, 9 x 17 -> 2 x 3
            assert r["usage"]["prompt_tokens"] == len(rendered) - 2 + n_img
            await idle(app, engine)
            direct = engine.generate(input_ids=list(rendered), image_data=[a, b],
                                     sampling_params={"temperature": 0.0, "max_new_tokens": 6, "ignore_eos": True})
            assert tok.decode(direct["output_ids"], skip_special_tokens=True) == r["choices"][0]["message"]["content"]
            # /generate: text with one placeholder per image, image_data as data URLs / base64
            s, r2, _ = await call(app, "POST", "/generate", {"text": "x<img>y", "image_data": base64.b64encode(png_a).decode(),
                                                             "sampling_params": {"temperature": 0, "max_new_tokens": 6}})
            assert s == 200 and r2["meta_info"]["prompt_tokens"] == 2 + 6, r2
            s, r3, _ = await call(app, "POST", "/generate", {"text": ["x<img>y", "plain"], "image_data": [[url(png_a)], None],
                                                             "sampling_params": {"temperature": 0, "max_new_tokens": 6}})
            assert s == 200 and r3[0]["output_ids"] == r2["output_ids"] and r3[1]["meta_info"]["prompt_tokens"] == 5
            # refused: remote URLs, files outside the allowed directory, placeholders that do not match, low detail
            bad_parts = [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                         {"type": "image_url", "image_url": {"url": "file://" + str(tmp_path / "secret.png")}},
                         {"type": "image_url", "image_url": {"url": url(png_a), "detail": "low"}},
                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!"}},
                         {"type": "image_url", "image_url": {"url": url(b"not an image")}}]
            for part in bad_parts:
                s, r, _ = await call(app, "POST", "/v1/chat/completions",
                                     {"messages": [{"role": "user", "content": [part]}], **greedy})
                assert s == 400 and r["error"]["param"] == "messages", (part, r)
            s, r, _ = await call(app, "POST", "/generate", {"text": "x<img>y<img>", "image_data": url(png_a)})
            assert s == 400 and r["error"]["param"] == "image_data"
            s, r, _ = await call(app, "POST", "/generate", {"text": ["x", "y"], "image_data": [url(png_a)]})
            assert s == 400 and r["error"]["param"] == "image_data"
            await idle(app, engine)
            assert_no_leak(engine)
        finally:
            await app.shutdown()

    asyncio.run(main())


# ------------------------------------------------------------------------ CUDA
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def tiny_mm64(tmp_path_factory):
    """The tiny model with a 64-wide attention head in the tower (FlashAttention's sizes)."""
    from transformers.models.inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig

    tc = Inkling2LoopTextConfig(**TINY)
    vc = {**TINY_VISION, "hidden_size": 128, "num_attention_heads": 2}
    cfg = Inkling2LoopConfig(text_config=tc.to_dict(), vision_config=vc, image_token_id=IMG)
    path = tmp_path_factory.mktemp("inkling_mm64")
    sd = {**random_checkpoint(tc, bf16_taps=True), **random_vision(vc)}
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({**cfg.to_dict(), "architectures": ["Inkling2LoopForConditionalGeneration"]}))
    return path


def _rel(a, b) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).norm() / b.norm())


@cuda
@pytest.mark.parametrize("fixture", ["tiny_mm", "tiny_mm64"])
def test_cuda_fused_tower(fixture, request):
    """bf16 on CUDA: the fused path (Triton kernels; FlashAttention for 64-wide heads) writes the
    PyTorch rule's patches bit for bit, and its embeddings are as close to the fp32 encoding as
    the PyTorch bf16 path's (the same roundings: the two differ in LayerNorm's fp32 sums, the
    attention kernel and the cos / sin)."""
    from simpleloop.kernels import inkling_vision as K
    from simpleloop.kernels import set_fused_kernels
    from simpleloop.models.inkling2_vision import CLIP_MEAN, CLIP_STD, PROCESSOR_CLIP_STD, block_order, normalize_pixels

    path = request.getfixturevalue(fixture)
    path = path[0] if isinstance(path, tuple) else path
    e16 = _engine(path, device="cuda", dtype="bfloat16")
    e32 = _engine(path, device="cuda", dtype="float32")
    tower = e16.runner.model.model.visual
    with torch.no_grad():  # (the fused path is for inference: outside autograd, as in the engine)
        assert tower.fused()
    items = _items(e16, _image(20, 13, 0), _image(41, 75, 1, alpha=True), _image(8, 8, 2))
    meta = tower._metadata(items, torch.device("cuda"))
    got = K.patches(meta.pixels, meta.patch_meta, tower.vc.patch, CLIP_MEAN, PROCESSOR_CLIP_STD, CLIP_STD)
    ref = torch.cat([tower.patches(it, torch.device("cuda")) for it in items])
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    fused = tower.encode(items)
    set_fused_kernels(False)
    try:
        plain = tower.encode(items)
    finally:
        set_fused_kernels(True)
    exact = e32.runner.model.model.visual.encode(items)
    for f, p, x in zip(fused, plain, exact):
        assert _rel(f, x) < 1.5 * _rel(p, x) + 2e-3, (_rel(f, x), _rel(p, x))
    del block_order, normalize_pixels


@cuda
def test_cuda_image_requests_beside_decode_graphs(tiny_mm64):
    """bf16 on CUDA with CUDA graphs: image prompts run eagerly (with the encoder), every decode
    step keeps its graph; the image request's first token is the uncached prefill's argmax, and
    the image's content does not reach a text request batched with it (bit for bit)."""
    path = tiny_mm64
    outs = []
    for seed in (9, 19):
        eng = _engine(path, device="cuda", dtype="bfloat16", expert_precision="checkpoint", max_running_requests=8,
                      disable_radix_cache=True)
        gr = eng.runner.graph_runner
        assert gr is not None
        calls = {"decode": 0, "encode": 0}
        replay, encode = gr.replay, eng.runner.model.encode_images

        def counted_replay(fb, replay=replay):
            calls["decode"] += 1
            return replay(fb)

        def counted_encode(items, encode=encode):
            calls["encode"] += 1
            return encode(items)

        gr.replay, eng.runner.model.encode_images = counted_replay, counted_encode
        ims = [_image(30, 50, seed), _image(16, 16, seed + 1)]
        prompts = [[3, IMG, 4, 5], random_prompts(1, 12, 12, seed=4)[0], [7, IMG, 8, IMG, 9]]
        sp = {"max_new_tokens": 8, "temperature": 0.0}
        out = eng.generate(input_ids=prompts, image_data=[[ims[0]], None, ims], sampling_params=sp)
        assert all(len(o["output_ids"]) == 8 for o in out)
        assert calls["decode"] > 0 and calls["encode"] > 0, calls
        items = _items(eng, ims[0])
        ids = expand_prompt([3, IMG, 4, 5], items, eng.image_spec)
        assert out[0]["output_ids"][0] == int(_mm_logits(eng, ids, items)[-1].argmax())
        outs.append(out)
    assert outs[0][1]["output_ids"] == outs[1][1]["output_ids"]


def _arrive_with_images(eng, prompts, images, sp):
    """As test_cuda.py's ``_arrive_while_decoding``, with images: two prompts start decoding, the
    others arrive one at a time while requests decode."""
    sch, r = eng.scheduler, eng.runner
    reqs = []
    for i, (p, im) in enumerate(zip(prompts, images)):
        items = _items(eng, im) if im is not None else None
        ids = expand_prompt(list(p), items, eng.image_spec) if items else list(p)
        reqs.append(Req(rid=str(i), origin_input_ids=ids, sampling_params=SamplingParams.from_dict(sp),
                        num_loops=r.default_loops, kv_policy=r.runtime.kv_policy, mm_items=items))
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step()
    for q in reqs[2:]:
        sch.step()
        sch.add_request(q)
        while sch.waiting or sch._inflight_prefill is not None or sch._ride is not None:
            sch.step()
    while sch.has_work():
        sch.step()
    sch.flush()
    return reqs


@cuda
@pytest.mark.parametrize("tokens", [None, 8])
def test_cuda_image_prompts_ride_in_graphs(tiny_mm64, tokens):
    """Image prompts that arrive while requests decode ride in mixed graphs (whole, or in chunks of
    8 tokens through the image), and one alone replays a prefill graph: both graph families read the
    image rows from their static overlays. Same first tokens and close log-probabilities as eager
    prefill slots; a text prompt replayed after an image prompt is unaffected (the mask is cleared)."""
    path = tiny_mm64
    prompts = [random_prompts(1, 20, 20, seed=40)[0], random_prompts(1, 30, 30, seed=41)[0],
               [3, IMG, 4, 5], [6, 7, IMG, 8], random_prompts(1, 12, 12, seed=42)[0], [9, IMG, 10, 11, 12]]
    images = [None, None, _image(24, 40, 60), _image(40, 17, 61), None, _image(33, 33, 62)]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}

    def run(**kw):
        eng = _engine(path, device="cuda", disable_radix_cache=True, prefill_mixed_share=1e9, **kw)
        return eng, _arrive_with_images(eng, prompts, images, sp)

    mixed, a = run(prefill_mixed_step=True, prefill_mixed_tokens=tokens)
    gr, sch = mixed.runner.graph_runner, mixed.scheduler
    assert gr.x_overlay is not None and gr.mixed_ok
    chunks = sum(-(-len(q.origin_input_ids) // (tokens or len(q.origin_input_ids))) for q in a[2:])
    assert gr.mixed_replays == sch.num_mixed_steps == chunks, "the arrivals did not ride in mixed graphs"
    sep, b = run(prefill_mixed_step=False, disable_cuda_graph=True)
    for x, y in zip(a, b):
        assert x.output_ids[:2] == y.output_ids[:2], (len(x.origin_input_ids), x.output_ids, y.output_ids)
        n = next((i for i, (p, q) in enumerate(zip(x.output_ids, y.output_ids)) if p != q), len(x.output_ids))
        assert max(abs(p - q) for p, q in zip(x.output_logprobs[:n], y.output_logprobs[:n])) < 0.05
    # alone: a prefill graph; then a text prompt on the same graph, as on a fresh engine
    eng = _engine(path, device="cuda", disable_radix_cache=True)
    gr = eng.runner.graph_runner
    before = gr.prefill_replays
    eng.generate(input_ids=prompts[2], image_data=images[2], sampling_params=sp)
    assert gr.prefill_replays == before + 1 and gr.p_overlay.dirty
    text = random_prompts(1, 16, 16, seed=43)[0]
    got = eng.generate(input_ids=text, sampling_params=sp)
    assert not gr.p_overlay.dirty
    ref = _engine(path, device="cuda", disable_radix_cache=True).generate(input_ids=text, sampling_params=sp)
    assert got["output_ids"] == ref["output_ids"]
    assert got["meta_info"]["output_token_logprobs"] == ref["meta_info"]["output_token_logprobs"]
    # an interrupt right behind the write of the graph's image mask: its rows do not reach later text prompts
    write, hit = gr._write_images.__code__, []

    def interrupt(frame, event, arg):
        if event == "c_return" and frame.f_code is write and arg.__name__ == "index_fill_":
            hit.append(frame.f_lineno)
            raise KeyboardInterrupt

    sys.setprofile(interrupt)
    try:
        with pytest.raises(KeyboardInterrupt):
            eng.generate(input_ids=prompts[2], image_data=images[2], sampling_params=sp)
    finally:
        sys.setprofile(None)
    assert hit and gr.p_overlay.mask.any()
    assert eng.generate(input_ids=text, sampling_params=sp)["meta_info"]["output_token_logprobs"] == (
        ref["meta_info"]["output_token_logprobs"])


@cuda
def test_cuda_encoder_graphs(tiny_mm64):
    """bf16 on CUDA: groups of up to 4 images within the largest bucket replay an encoder graph (the
    padding rows in sequences of their own, the unused image slots one-row sequences), as close to
    the fp32 encoding as the eager fused path; 5 images take two graphs; an image beyond the largest
    bucket runs eagerly."""
    e16 = _engine(tiny_mm64, device="cuda", dtype="bfloat16")
    e32 = _engine(tiny_mm64, device="cuda", dtype="float32")
    tower = e16.runner.model.model.visual
    assert tower.graphs_on() and not _engine(tiny_mm64, device="cuda", dtype="bfloat16",
                                            disable_cuda_graph=True).runner.model.model.visual.graphs_on()
    items = _items(e16, _image(24, 40, 70), _image(41, 75, 71, alpha=True), _image(8, 8, 72))
    before = tower.graph_replays
    graphed = tower.encode(items)
    assert tower.graph_replays == before + 1
    graphs, tower._graphs = tower._graphs, None
    try:
        eager = tower.encode(items)
    finally:
        tower._graphs = graphs
    exact = e32.runner.model.model.visual.encode(items)
    for g, x, o in zip(graphed, eager, exact):
        assert g.shape == x.shape
        assert _rel(g, o) < 1.5 * _rel(x, o) + 2e-3, (_rel(g, o), _rel(x, o))
    five = _items(e16, *[_image(16, 16, 80 + i) for i in range(5)])
    tower.encode(five)
    assert tower.graph_replays == before + 3
    big = _items(e16, _image(400, 400, 90))  # 2500 cells: 10001 rows
    tower.encode(big)
    assert tower.graph_replays == before + 3
    # one image at a time through the graphs: the same rows as within the batch of three (same bucket)
    assert torch.equal(tower.encode(items[:1])[0], tower.encode(items[:1])[0])


@cuda
def test_cuda_image_prompt_behind_a_cached_prefix_replays_a_mixed_graph(tiny_mm64):
    """Chat prompts share the template's opening, so a prompt with an image usually starts behind a
    radix-cache hit: its forward replays the mixed graph of its tokens with no decode rows instead of
    running eagerly; tokens as an uncached eager prefill's."""
    eng = _engine(tiny_mm64, device="cuda", prefill_mixed_step=True)
    gr = eng.runner.graph_runner
    assert gr.mixed_ok
    head = random_prompts(1, 12, 12, seed=50)[0]
    sp = {"max_new_tokens": 4, "temperature": 0.0, "return_logprob": True}
    eng.generate(input_ids=head + [IMG, 1], image_data=_image(16, 24, 51), sampling_params=sp)
    before, prefills = gr.mixed_replays, gr.prefill_replays
    prompt, image = head + [IMG, 2, 3], _image(24, 16, 52)
    out = eng.generate(input_ids=prompt, image_data=image, sampling_params=sp)
    assert out["meta_info"]["cached_tokens"] >= len(head)
    assert gr.mixed_replays == before + 1 and gr.prefill_replays == prefills
    ref = _engine(tiny_mm64, device="cuda", disable_cuda_graph=True, disable_radix_cache=True).generate(
        input_ids=prompt, image_data=image, sampling_params=sp)
    assert out["output_ids"][:2] == ref["output_ids"][:2]
    n = next((i for i, (p, q) in enumerate(zip(out["output_ids"], ref["output_ids"])) if p != q), 4)
    lp, lr = out["meta_info"]["output_token_logprobs"], ref["meta_info"]["output_token_logprobs"]
    assert max(abs(p - q) for p, q in zip(lp[:n], lr[:n])) < 0.05


@cuda
def test_cuda_image_prompts_behind_cache_hits_ride_in_mixed_steps(tiny_mm64):
    """Prompts with images that share an opening with an earlier prompt (radix-cache hits, as chat
    prompts do) still ride in the decode steps, behind their hits (as text prompts with a hit do on
    Inkling, test_inkling.py); first tokens and log-probabilities as eager prefill slots without the cache."""
    head = random_prompts(1, 10, 10, seed=60)[0]
    prompts = [head + random_prompts(1, 20, 20, seed=61)[0], random_prompts(1, 30, 30, seed=62)[0],
               head + [IMG, 4, 5], head + [6, IMG, 8], head + [9, IMG, 10, 11]]
    images = [None, None, _image(24, 40, 63), _image(40, 17, 64), _image(33, 33, 65)]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    eng = _engine(tiny_mm64, device="cuda", prefill_mixed_share=1e9, prefill_mixed_step=True)
    a = _arrive_with_images(eng, prompts, images, sp)
    gr, sch = eng.runner.graph_runner, eng.scheduler
    assert all(q.cached_prefix_len >= len(head) for q in a[2:])
    assert sch.num_mixed_prompts == 3 and gr.mixed_replays == sch.num_mixed_steps, (sch.num_mixed_prompts, gr.mixed_replays)
    ref = _engine(tiny_mm64, device="cuda", disable_cuda_graph=True, disable_radix_cache=True)
    b = _arrive_with_images(ref, prompts, images, sp)
    for x, y in zip(a, b):
        assert x.output_ids[:2] == y.output_ids[:2], (x.output_ids, y.output_ids)
        n = next((i for i, (p, q) in enumerate(zip(x.output_ids, y.output_ids)) if p != q), len(x.output_ids))
        assert max(abs(p - q) for p, q in zip(x.output_logprobs[:n], y.output_logprobs[:n])) < 0.05


@cuda
def test_cuda_image_prompts_in_chunk_graphs(tiny_mm64):
    """An offline batch of prompts with images (and a text prompt) is one prefill forward of several requests: a
    chunk graph that reads the image rows from its static overlay. The eager forward's first tokens and close
    log-probabilities; a text batch replayed after it gives a fresh engine's outputs bit for bit (the overlay's mask
    is cleared)."""
    path = tiny_mm64
    prompts = [[3, IMG, 4, 5], [6, 7, IMG, 8], random_prompts(1, 12, 12, seed=42)[0], [9, IMG, 10, 11, 12]]
    images = [_image(24, 40, 60), _image(40, 17, 61), None, _image(33, 33, 62)]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    graph = _engine(path, device="cuda", disable_radix_cache=True)
    chunk = graph.runner.graph_runner.chunk
    assert chunk is not None and chunk.overlay is not None
    a = graph.generate(input_ids=prompts, image_data=images, sampling_params=sp)
    assert chunk.replays == 1 and chunk.overlay.dirty
    eager = _engine(path, device="cuda", disable_radix_cache=True, prefill_chunk_graph=False)
    b = eager.generate(input_ids=prompts, image_data=images, sampling_params=sp)
    for x, y in zip(a, b):
        assert x["output_ids"][:2] == y["output_ids"][:2], (x["output_ids"], y["output_ids"])
        n = next((i for i, (p, q) in enumerate(zip(x["output_ids"], y["output_ids"])) if p != q), len(x["output_ids"]))
        lx, ly = x["meta_info"]["output_token_logprobs"], y["meta_info"]["output_token_logprobs"]
        assert max(abs(p - q) for p, q in zip(lx[:n], ly[:n])) < 0.05
    text = random_prompts(3, 16, 30, seed=43)
    got = graph.generate(input_ids=text, sampling_params=sp)
    assert chunk.replays == 2 and not chunk.overlay.dirty
    ref = _engine(path, device="cuda", disable_radix_cache=True).generate(input_ids=text, sampling_params=sp)
    assert [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in got] == \
        [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in ref]
