# Image inputs

Inkling 2 Mini takes images. Its vision tower turns each image into one language-model token per 40 × 40-pixel cell, and those tokens sit in the prompt where the image's placeholder was. The tower is part of the checkpoint (`model.visual.*`) and runs natively in the engine: no code from the checkpoint is executed, and no other library's model code is imported.

Video is not supported: the checkpoint has no video path (its patch embedding takes single frames, its chat template knows images only), and neither reference implementation offers one.

## In the engine

A prompt holds one image placeholder per image, the image token `<|unused_200054|>` (id 200054), where the chat template writes it. `Engine.generate` takes the images in `image_data`:

```python
from simpleloop import Engine

engine = Engine(model_path="thinkingmachines/Inkling-2-Mini")
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is in this picture?"}]}]
prompt = engine.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
out = engine.generate(prompt, {"max_new_tokens": 256, "temperature": 0}, image_data="cat.jpg")
print(out["text"])
```

- **One prompt:** `image_data` is an image or a list of images, in the order of the placeholders.
- **A list of prompts:** `image_data` has one entry per prompt: an image, a list of images, or `None`.
- **An image** is a local path or `file://` URL, encoded bytes (PNG, JPEG, WebP, ... anything Pillow decodes), a data URL (`data:image/png;base64,...`), base64 text, a PIL image, or a uint8 array (`[H, W]`, `[H, W, 3]` RGB or `[H, W, 4]` RGBA). Remote `http(s)` URLs are not fetched.
- With `input_ids`, put the image token id where each image goes. A run of placeholders equal to the image's token count is taken as already expanded.
- `meta_info["prompt_tokens"]` counts the image tokens. `engine.image_spec` gives the cell size and the placeholder id, or `None` for a model without images (or with `disable_vision`).

Decoding needs Pillow (`pip install -e ".[vision]"` or `pip install pillow`); arrays and PIL images need nothing else.

## Over HTTP

The [HTTP server](http_server.md) accepts OpenAI's image parts in chat messages:

```bash
curl http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}},
    {"type": "text", "text": "What is in this picture?"}]}],
  "max_tokens": 256}'
```

- A part is `{"type": "image_url", "image_url": {"url": ...}}`, or `"image_url": "<url>"`, or `{"type": "input_image", "image_url": "<url>"}`. `detail` may be `"auto"` or `"high"`: images are always used at their full resolution, so `"low"` is refused.
- The URL is a data URL. A local file (`file:///path`, or a path) is accepted only under the directory the server was started with: `--allowed-local-media-path DIR`. Remote `http(s)` URLs are refused: fetch the image on the client and send its bytes.
- `/generate` takes SGLang's `image_data`: for one prompt a string or a list of strings (data URLs, base64, or allowed local files), for a list of prompts a list with one entry per prompt (`null` for none). The text holds one `<|unused_200054|>` per image.
- Images are decoded on the server's front, on threads beside its event loop, before the request reaches the engine; an image that cannot be decoded, or placeholders that do not match the images, are a 400.
- `usage.prompt_tokens` counts the image tokens.

## What the engine does with an image

**Preprocessing.** No resizing: the image is padded to whole 40-pixel cells with -1 (on the 0–255 scale), and an image of W × H pixels takes ⌈W / 40⌉ × ⌈H / 40⌉ tokens (a 640 × 480 photo: 192 tokens; 1024 × 1024: 676). An image with transparency is composited over an 8-pixel grey checkerboard first. Pixels are normalized as the release's processor does: CLIP-normalized and rounded to bf16, then mapped to [-1, 1]. This is vLLM's rule (Thinking Machines' port), bit for bit; HF's processor maps the pixels in one step, which differs in the last bf16 bit for a quarter of the 256 levels.

**Encoder.** A ViT over 20-pixel patches (23 layers, width 1024, 2D rotary positions, a CLS token per image), then the 2 × 2 patches of each cell concatenated and projected to the language model's width. Images in the same prefill forward are encoded together; each image attends only to itself. On GPUs the elementwise work runs in fused Triton kernels (pixels to patches, embeddings with the resized position grid and both LayerNorms, the rotary embedding, each residual with the next LayerNorm); the PyTorch reference path rounds at the same points. A call of up to 4 images and 8192 patches (a 640 × 480 photo has 768) replays a CUDA graph captured at start-up for the smallest of ten patch buckets that holds them (the images' CLS tokens take rows of their own), its attention on FlashAttention 4 (B200) or 3 (H200); without graphs the encoder of a photo is bound by launching its kernels (B200: 8.4 ms for 1.5 ms of kernels, 2.0 ms as a graph). Larger images run eagerly, where the kernels set the time (on B200 the attention is cuDNN's, through PyTorch's SDPA).

**Merge.** The encoder's rows replace the placeholders' embeddings after the embedding norm, as both references do. Positions stay one per token.

**Scheduling.**

- Images are encoded when a forward first reaches one of their tokens, and the rows are kept until the image's last token is prefilled: a long prompt is chunked through an image as through text.
- Image prompts replay the same CUDA graphs as text prompts: a fresh prompt the prefill graph of its length, an arrival while requests decode a mixed graph (whole or in chunks). Those graphs read the image rows from a static buffer (`where(mask, image rows, embeddings)`: text rows are the embeddings, bit for bit), which the replay fills after encoding. Chat prompts share the template's opening, so an image prompt usually starts behind a prefix-cache hit of a few tokens: it still rides in a mixed step (as a text prompt with a hit does on Inkling 2 Mini), and in a slot of its own it replays the mixed graph of its tokens with no decode rows (eagerly, Inkling 2 Mini's prefill costs about 60 ms of kernel launches on B200, 10–25 ms as a graph). While requests decode, an image prompt never shares a prefill slot with other prompts, so each replays a graph. Image prompts ride in decode steps beside up to 128 decoding requests (text prompts up to `prefill_mixed_max_running`, 32): beyond 32 a slot would cost an image prompt its encoder and a forward of its own between two decode steps (H200, COCO photos at 16 requests/s with about 60 requests decoding: end-to-end latency p50 3.64 → 3.13 s, TTFT p99 103 → 84 ms, TTFT p50 43 → 46 ms). A batch of several prompts in one forward (an offline batch, queued while nothing decoded) replays a [chunk graph](cuda_graphs.md#chunk-graphs) up to 4096 tokens on B200 (1024 on H200), as text does: 8 photos' prompts take about 40 ms on B200 against 77 ms eagerly. Larger forwards run eagerly, where the device and not the launches sets their time (32 photos: about 105 ms). Decode steps keep their graphs: image tokens exist only in prompts. Text and image requests share batches.
- An image's placeholder tokens carry a pseudo token id derived from the image's content (62 bits of the SHA-256 of its encoded bytes, or of its pixels for arrays), so the radix prefix cache shares KV through an image only when the image is the same; two prompts with the same text and different images share the text before the image. `n > 1` samples of a prompt with images share its KV like any prompt's.
- Not with speculative decoding (such requests are refused), and not on the side stream (prompts with images take slots or mixed steps).

**Memory.** The tower's weights take 0.63 GB. `disable_vision=True` (`--disable-vision`) leaves the tower out, for text-only serving; requests with images are then refused.

## Accuracy

Checked on the release checkpoint against both references on 12 images (8 COCO photos, a 224 × 225 JPEG, three metro maps of 674² to 3282 × 1600 pixels, two of them with transparency), on B200 and H200:

- **Decoding and preprocessing.** The decoded pixels equal vLLM's for every image, and the encoder's input, the normalized patches, equals vLLM's bit for bit (the fused kernel and the PyTorch path alike). HF's processor differs from both in the last bf16 bit for 19–33% of the values (its one-step rule, above).
- **Image rows.** Against the fp32 oracle (HF's tower in fp32 on the same pixels), the relative error of our bf16 rows is 2.1–4.9% per image, vLLM's 1.8–4.8% and HF's bf16 tower's 1.7–5.3%: the tower's bf16 noise, which every implementation shows. Our tower in fp32 is within 2–5e-6 of HF's.
- **Logits of prompts with images** (HF in bf16 with dequantized experts, our engine with `expert_precision="dequantized"`; positions after the image, where the text is predicted). Against HF fed our image rows, which isolates the language model and the merge: mean KL 2.6e-3 to 1.4e-2 with the same argmax everywhere, as on text (a 36-token chat prompt: 6.8e-3). HF's own outputs move as much when its tower's rows are replaced by vLLM's (mean KL 2.3e-3 to 6.7e-2) as when they are replaced by ours (3.7e-3 to 5.6e-2): our rows are as close to HF's as the other reference's are. Two images in one message keep their order.

These are B200 numbers. On H200 the same checks give: pixels and patches equal to vLLM's for every image; image rows 2.1–4.7% from the oracle (vLLM's 1.9–4.8%); after-image KL against HF fed our rows 4.8e-3 to 1.3e-2 (text-only control 8.1e-3). On real chat prompts Inkling 2 Mini is sensitive to any last-bit change ([Checkpoint-precision experts](expert_precision.md#accuracy)): HF against itself with one input value moved by one bf16 step gives a mean KL of 0.17 on real text.

Text-only requests are unaffected by the tower: every LM-head row of an end-to-end run (eager and CUDA graphs, batches of 1 to 40) is bit-identical to the engine without image support, on B200 and H200.

The checks are reproducible with `scripts/check_real_model.py --arch inkling --images DIR` ([Testing](../developer_guide/testing.md#real-weight-checks)); the comparison with vLLM's decoder, processor and encoder needs vLLM's environment and is not part of the repository.
