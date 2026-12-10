# Week 1: The mental model

**Focus.** Install the one model everything else hangs on. Roofline, arithmetic intensity, and why decode waits on memory while prefill waits on compute.

**Deliverable.** A hand-derived arithmetic intensity figure for the model you will serve, and the ability to say which phase is bandwidth-bound and why.

- [ ] Deliverable done

---

## Mon · read · Making Deep Learning Go Brrrr, first half

- [x] Done · date: 2026-12-10 (read the whole post, covers Tue too)

Read Making Deep Learning Go Brrrr From First Principles, first half through the compute versus memory-bandwidth versus overhead regimes. The factory analogy is the model you keep for ten weeks.

- text: [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) · Horace He
- my highlighted PDF: `lab/reading/w01-brrr-horace-he.pdf` (local only, gitignored)

### Summary

**TL;DR:** GPU time goes to three things: **compute**, **memory bandwidth** and **overhead**. Find which one you're bound by first, because each has a different fix and the wrong fix does nothing.

**The factory analogy.** The GPU's compute units are a factory: fast but with little on-site storage (SRAM). Data lives in a big, cheap warehouse (DRAM, what `nvidia-smi` shows and what OOMs). Every kernel ships data from warehouse to factory and back (memory bandwidth). Someone has to send the factory instructions (overhead). Compute has grown faster than bandwidth for decades, so the factory increasingly waits on deliveries.

**1. Compute**
- Compute is the one cost you can't reduce without changing the math. So the goal is to spend as much time as possible compute-bound, by shrinking the other two.
- Peak FLOPS are matmul-only. On an A100: 312 TFLOPS on Tensor Cores vs 19.5 TFLOPS for everything else (9.75 for truly general ops, per footnote 1).
- BERT operator breakdown:

  | Operator class | % FLOPs | % runtime |
  |---|---|---|
  | Matmuls (tensor contraction) | 99.80 | 61.0 |
  | Normalization | 0.17 | 25.5 |
  | Pointwise (element-wise) | 0.03 | 13.5 |

  Non-matmul ops are 0.2% of the FLOPs but ~39% of the runtime. The cause isn't slow math; it's data movement.

**2. Memory bandwidth**
- A pointwise op like `torch.cos` reads every element from DRAM, does almost nothing to it, and writes it back. Nearly all of its time is shipping. That makes it a *memory-bound* op.
- **Operator fusion** is "the most important optimization in deep learning compilers": keep the data in the factory and do several ops before writing back. `x.cos().cos()` goes from 4 global memory accesses to 2, a 2x speedup.
- Consequences: a fused `x.cos().cos()` costs about the same as `x.cos()`, and `gelu` costs about the same as `relu`. Recomputing values can be *cheaper* than storing and reloading them (rematerialization).
- Catches: fusion needs to see ahead, so it can't happen in eager mode, and it needs generated kernels (NVFuser, XLA, Triton).

**3. Reasoning with a calculator**
- A100: 1.5 TB/s of bandwidth vs 19.5 TFLOPS. In fp32 that's ~400 B numbers loaded in the time it takes to do ~20 T operations. A unary op needs **~100 ops per element** before compute, not memory, is the bottleneck.
- The `repeat` experiment (`x = x * 2` in a loop, fused) raises **compute intensity**, i.e. FLOPs per byte moved:
  - Runtime stays flat until ~64 repeats: memory-bound, compute idle, only 0.2 TFLOPS.
  - FLOPS then grow linearly with intensity until they plateau near 9.75 TFLOPS peak: compute-bound.
  - Achieved bandwidth starts near peak and falls as compute takes over.
- On real systems: achieved FLOPS ÷ peak FLOPS is how compute-bound you are. 80% of peak means at least 80% compute-bound.

**4. Overhead**
- Overhead is everything that isn't moving tensors or computing: the Python interpreter, the PyTorch dispatcher, CUDA kernel *launches*.
- Python does ~32 M additions/sec. In the time of one Python FLOP, an A100 does ~9.75 M. PyTorch on tiny tensors manages only ~280 K ops/sec.
- It's usually hidden because PyTorch runs **asynchronously**: the CPU queues kernels ahead of the GPU. When kernels are too small, the CPU can't stay ahead and the GPU idles as "an expensive paperweight."
- **Test:** scale up the data. If doubling the batch size raises runtime by only ~10%, you're overhead-bound. Or look for gaps between GPU kernels in the PyTorch profiler. `nvidia-smi` GPU-Util is roughly the share of time a kernel is running.
- Fixes trade flexibility for speed: tracing (`jit.trace`, FX, `jax.jit`), CUDA Graphs, or a real JIT (TorchDynamo, now `torch.compile`).

**Diagnosis table** (the post's conclusion)

| If you're… | Fix |
|---|---|
| Overhead-bound | Tracing, CUDA Graphs, operator fusion, get out of Python |
| Bandwidth-bound | Operator fusion |
| Compute-bound | Use Tensor Cores, buy more GPU |

### Why this matters for the rest of the course

The post is about training-style PyTorch in 2022, but every inference optimization in weeks 2–9 is one of these moves:

- **Prefill vs decode.** Prefill pushes the whole prompt through big matmuls: high intensity, compute-bound. Decode produces one token per step, re-reading *every weight* for very little math per byte. That's the low-`repeat` regime: memory-bound with compute idle. Friday's exercise is computing exactly how low for Llama-3.1-8B.
- **Batching (weeks 2, 4)** is turning up `repeat`. Each weight byte loaded is reused across more sequences, which is footnote 3's point about `[B, D] × [D, D]` matmuls when B is small.
- **Quantization (week 6)** moves fewer bytes per weight, which helps decode directly because decode is bandwidth-bound.
- **Speculative decoding (week 7)** spends idle compute verifying several draft tokens per weight load. That's why it stops helping once batching has already made you compute-bound: the crossover you'll measure.
- **FlashAttention** is operator fusion applied to attention, keeping tiles in SRAM instead of writing the attention matrix to DRAM.
- **CUDA Graphs in vLLM** are the overhead fix. Decode kernels are tiny, so launch overhead matters. That's also why vLLM takes a while to start (graph capture).

### My highlights

*Compute*
- "Compute: Time spent on your GPU computing actual floating point operations (FLOPS). Memory: Time spent transferring tensors within a GPU. Overhead: Everything else."
- "If you're spending all of your time performing big chonky matmuls (i.e. a compute-bound regime), then rewriting your model logic into C++ to reduce overhead won't help."
- "In order to get your money's worth out of your expensive matrix multiplication, you need to reduce the amount of time spent in the other parts."
- "We send instructions to our factory (overhead), send it materials (memory-bandwidth), all to keep our factory running efficiently (compute). So, if our factory increases efficiency faster than the rate at which we can supply it materials, it becomes harder for our factory to achieve its peak efficiency."
- "Modern machine learning accelerators all have hardware specialized for matrix-multiplication, such as Nvidia's 'Tensor Cores'."
- "Our non-matmul ops only make up 0.2% of our FLOPS, so it doesn't matter that our GPU computes non-matmul ops 15x slower."

*Bandwidth*
- "So why do our non-matmul ops take so much more time than they should? … the culprit is often how long it takes to transport materials to and from the factory. In other words, the memory bandwidth."
- Moving data "from CUDA global memory to CUDA shared memory" is what's "typically referred to as 'bandwidth cost' or 'memory bandwidth cost'."
- The warehouse is "probably somewhere where land is cheap and we have a lot of space (DRAM). Then, we can ship supplies to and from our factories (memory bandwidth)."
- "This cost of moving stuff to and from our compute units is what's called the 'memory bandwidth' cost."
- "We need to ship our data from our storage to the warehouse, then perform a tiny bit of computation for each piece of data, and then ship that storage back."
- "We should just keep the data at the factory, perform all of our compute, and then send it back!"
- "This is operator fusion - the most important optimization in deep learning compilers. Simply put, instead of writing our data to global memory just to read it again, we elide the extra memory accesses by performing several computations at once."

*Reasoning about bandwidth*
- "A100 has 1.5 terabytes/second of global memory bandwidth, and can perform 19.5 teraflops/second of compute."
- "Benchmark it with a fusing compiler, we can then calculate the FLOPS and memory bandwidth achieved for various values of repeat."
- Increasing `repeat` "is also known as increasing compute intensity."
- "[Runtime] doesn't increase noticeably at all until we're performing 64 multiplications. That means that up until that point, we're mostly memory-bandwidth bound - our compute is mostly sitting idle. As a result, we start off by achieving a measly 0.2 teraflops. As we double the compute intensity, this number grows linearly, until we get close to our peak of 9.75 teraflops. Once we're close to our peak teraflops, we are considered to be 'compute bound'."

*Overhead*
- "Overhead is when your code is spending time doing anything that's not transferring tensors or computing things."
- "Frameworks like PyTorch also have many layers of dispatch before you get to your actual kernel. If you perform the same experiment with PyTorch, we can only get 280 thousand operations per second."
- "Increase the size of your data. If that doesn't increase the runtime proportionally, you're overhead bound. For example, if you double your batch size but your runtime only increases by 10%, you're likely overhead bound."
- "Another way is to use the PyTorch profiler."

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · read · Making Deep Learning Go Brrrr, second half

- [x] Done · date: 2026-12-10 (summary and highlights are in Monday's section)

Finish the post. Operator fusion, overhead, and why adding FLOPS does nothing for a memory-bandwidth-bound kernel.

- text: [Same post, second half](https://horace.io/brrr_intro.html) · Horace He

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Wed · read · CS336 Lecture 5, GPUs, first 30 min

- [ ] Done · date:

Stanford CS336 lecture 5, GPUs, first 30 minutes: execution model and memory hierarchy. Read the slides alongside if the pace is fast.

- video: [CS336 Lecture 5: GPUs](https://www.youtube.com/watch?v=6OBtO9niT00) · Stanford · Percy Liang, Tatsunori Hashimoto
- text: [CS336 lecture slides](https://github.com/stanford-cs336/spring2025-lectures) · Stanford CS336 repo

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Thu · read · CS336 Lecture 5, second 30 min

- [ ] Done · date:

CS336 lecture 5, second 30 minutes: arithmetic intensity, roofline, and why data movement dominates. This is the half that matters most.

- video: [CS336 Lecture 5, second half](https://www.youtube.com/watch?v=6OBtO9niT00) · Stanford Online
- text: [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) · kipply · the same math in text

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Fri · build, skim · Hand-derive arithmetic intensity for your model

- [ ] Done · date:

Hand-derive arithmetic intensity for your target model, using kipply's numbers as the worked example. The value is producing your own figure.

- text: [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) · kipply

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

Watch CS336 lecture 10 on inference, then read the prefill versus decode opening of the Databricks post.

- video: [CS336 Lecture 10: Inference](https://www.youtube.com/watch?v=fcgPYo3OtV0) · Stanford Online
- text: [LLM Inference Performance Engineering](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) · Databricks

**Notes:**

---

## Week 1 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
