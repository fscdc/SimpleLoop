"""One benchmark framework for the engine and its baselines: ``python -m simpleloop.bench``.

Two tracks, each with speed and accuracy suites (``python -m simpleloop.bench list``):

  text        speed: throughput, serving, long-context, http, depth-mix, depth-sched, lflash
              accuracy: few-shot tasks through the engine at given depths (gsm8k, mmlu, hellaswag, arc)
  multimodal  speed: images (fixed batches of image prompts), http (image chat over HTTP)
              accuracy: public image benchmarks (mmmu, chartqa)

Shared parts:

  engines/    adapters for SimpleLoop, vLLM and SGLang; a baseline is imported only when selected and never
              runs checkpoint remote code
  workloads   random / variable-length / real-text token prompts, Poisson arrivals, image sets
  stats       percentiles, latency statistics, decode rates
  schema      one result record (JSON lines): model, engine, GPU, commit, settings, metrics
  registry    the suites and the accuracy tasks
  report      result files -> markdown tables in the style of docs/performance/benchmarks.md

The scripts under ``scripts/`` (bench_throughput.py, bench_serving.py, eval_loop_lm.py, ...) are thin
wrappers over these modules with their old flags and outputs. This package imports nothing heavy at import
time: the vLLM / SGLang environments import it to run their baselines.
"""
