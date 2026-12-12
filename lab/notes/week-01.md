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

- [x] Done · date: 2026-12-10

Stanford CS336 lecture 5, GPUs, first 30 minutes: execution model and memory hierarchy. Read the slides alongside if the pace is fast.

- video: [CS336 Lecture 5: GPUs](https://www.youtube.com/watch?v=6OBtO9niT00) · Stanford · Percy Liang, Tatsunori Hashimoto
- text: [CS336 lecture slides](https://github.com/stanford-cs336/spring2025-lectures) · Stanford CS336 repo
- my original notes: Notion, *Second Brain / Notes / Inference Engineering Course*

### In my words (from my Notion notes)

**CPU vs GPU.** A CPU core is built around a few powerful ALUs plus control logic. A GPU is built around a large number of simple compute units.

**GPU compute.** The GPU is made of **SMs (streaming multiprocessors)**. Each SM contains many **SPs** (CUDA cores), which execute threads.

**GPU memory.**

![GPU memory hierarchy](img/week-01/wed-1.png)

- L1 and shared memory are inside each SM
- L2 cache is on the die
- Global memory (DRAM/HBM) sits next to the GPU chip

**Execution model.**

![GPU execution model](img/week-01/wed-2.png)

- **Threads** do the work in parallel
- **Blocks** are groups of threads with their own shared memory, assigned to SMs
- **Warps:** threads always execute in warps of 32 consecutively numbered threads

**Memory model.**

![GPU memory model](img/week-01/wed-3.png)

Each thread can access:
- its own registers
- shared memory within its block
- global memory, which anything shared *across* blocks has to go through (read/write)

**TPUs.**

![TPU architecture](img/week-01/wed-4.png)

- The MXU (matrix multiply unit) is the game changer: hardware specialized for matmul

**Trends.**

![Compute vs memory trends](img/week-01/wed-5.png)

- Tensor Cores made matmuls dramatically more efficient
- Memory isn't keeping up over time, so we have to manage it ourselves (see the correction below)

### Summary

**TL;DR:** A GPU is thousands of simple cores that trade single-thread latency for throughput. The hierarchy goes from tiny and fast (registers, shared memory inside the SM) to large and slow (HBM off-chip). Speed comes from keeping data close to the compute and giving every SM enough work.

| Level | Where | Scope | Speed / size |
|---|---|---|---|
| Registers | Inside SM | One thread | Fastest, tiny |
| L1 / shared memory | Inside SM | One block | Very fast, ~hundreds of KB per SM |
| L2 cache | On die | Whole GPU | Fast, tens of MB |
| Global memory (HBM/DRAM) | Next to the die | Whole GPU, across blocks | Slow, tens of GB; this is what `nvidia-smi` shows |

| Software | Runs on | Key fact |
|---|---|---|
| Thread | SP / CUDA core | Smallest unit of work |
| Warp (32 threads) | Within an SM | Executes one instruction in lockstep |
| Block | One SM | Shares fast shared memory; can't talk to other blocks except through global memory |
| Grid | Whole GPU | All the blocks of one kernel launch |

**How it connects to Brrr:** shared memory is Horace He's "factory" and HBM is the "warehouse". Operator fusion means keeping data in shared memory/registers instead of round-tripping through HBM.

### Correction to my notes

> "VRAM efficiency is not improving with time"

More precisely, **memory bandwidth grows much more slowly than compute**: the "memory wall". Per the [AI and Memory Wall](https://arxiv.org/abs/2403.14123) paper (Gholami et al.), peak hardware FLOPS grew about **60,000×** over 20 years, DRAM bandwidth about **100×** and interconnect bandwidth about **30×**. VRAM *capacity* and *speed* do improve. The problem is that the gap to compute keeps widening, so each new GPU is *more* likely to be memory-bound, not less.

Also missing from my list at the top of the Notion page: the third Brrr component, **overhead** (Python, framework dispatch, kernel launches). It's covered in Monday's summary.

### What's important but not in my notes (Claude's additions)

- **Why GPUs exist at all.** Around 2005 single-core clock speeds stopped improving (the end of Dennard scaling), so performance had to come from parallelism. A CPU optimizes for *latency*: finishing one thread fast with big caches and branch prediction. A GPU optimizes for *throughput*: thousands of threads, and hiding memory latency by switching to another warp while one waits.
- **Warp divergence.** The 32 threads in a warp share one instruction stream (SIMT). If an `if/else` splits them, the warp runs *both* branches one after the other with half the threads masked off. Branchy code wastes GPU throughput.
- **Waves and occupancy.** Blocks are spread over SMs. If a kernel has fewer blocks than SMs, some SMs sit idle; if the block count isn't a multiple of the SM count, the last "wave" runs partly empty. Small kernels can't fill a big GPU, which is the same problem as Brrr's overhead story, seen from the hardware side.
- **Memory coalescing.** HBM is read in bursts. When the 32 threads of a warp read *adjacent* addresses, the reads merge into a few wide transactions; scattered reads waste most of each burst. Data layout matters, not just data size.
- **Tiling.** Load a tile of the input into shared memory once and reuse it many times from there. That's how matmul kernels, and later FlashAttention, beat HBM bandwidth. It's operator fusion and data reuse at the kernel level.
- **Real numbers for scale (H100 SXM):** 132 SMs, up to ~228 KB of shared memory per SM, 50 MB of L2, 80 GB of HBM3 at ~3.35 TB/s. Look up the L40S equivalents on Friday, since that's the card I'll serve on.
- **Why this matters for inference:**
  - The **KV cache and the weights live in HBM**. Every decode step re-reads all the weights from HBM, which is why decode is bandwidth-bound.
  - **FlashAttention** is tiling applied to attention: it never writes the full attention matrix to HBM.
  - **PagedAttention** (week 2) puts the KV cache in non-contiguous HBM blocks, so its kernel has to handle the extra indirection without destroying coalescing.

**Where it sits on the roofline:** the memory hierarchy is *why* the roofline has a bandwidth slope. Moving a kernel's data from HBM into shared memory and reusing it there raises its arithmetic intensity and moves it toward the compute roof.

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Thu · read · CS336 Lecture 5, second 30 min

- [x] Done · date: 2026-12-11 (lecture part 2 + kipply's full post)

CS336 lecture 5, second 30 minutes: arithmetic intensity, roofline, and why data movement dominates. This is the half that matters most.

- video: [CS336 Lecture 5, second half](https://www.youtube.com/watch?v=6OBtO9niT00) · Stanford Online
- text: [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) · kipply · the same math in text
- my highlighted PDF: `lab/reading/w01-transformer-inference-arithmetic-kipply.pdf` (local only, gitignored; two formulas missing from the published page are restored in it)
- my original notes: Notion, *Second Brain / Notes / Inference Engineering Course*

### Part A · CS336 Lecture 5, part 2: making ML workloads fast on GPUs

#### In my words (from my Notion notes)

**The roofline model**

![Roofline model](img/week-01/thu-01-roofline.png)

**Control divergence** (not a memory issue)
- SIMT = Single Instruction, Multiple Threads: all 32 threads of a warp run the same instruction
- Conditionals add overhead: when threads branch differently, some of them sit unused

**Low-precision computation**

![Low precision](img/week-01/thu-02-precision-a.png)

- Fewer bits to move

![Low precision](img/week-01/thu-03-precision-b.png)

![Low precision](img/week-01/thu-04-precision-c.png)

- Not everything should be low precision, e.g. sums (see the correction below)

**Operator fusion**

![Operator fusion](img/week-01/thu-05-fusion-a.png)

![Operator fusion](img/week-01/thu-06-fusion-b.png)

- `torch.compile` does it easily

**Recomputation**

![Recomputation](img/week-01/thu-07-recompute-a.png)

![Recomputation](img/week-01/thu-08-recompute-b.png)

- My question: what are forward and backward propagation? (answered below)

**Memory coalescing and DRAM**
- DRAM is read in "burst mode"

![DRAM burst reads](img/week-01/thu-09-coalescing-a.png)

- Coalescing for matrix multiplication

![Coalescing in matmul](img/week-01/thu-10-coalescing-b.png)

**Tiling**
- Group and order threads to minimize global memory access
- Store and reuse information in shared memory

![Tiling](img/week-01/thu-11-tiling-a.png)

- Without tiling, the same matrix element is read from global memory many times

![Tiling](img/week-01/thu-12-tiling-b.png)

![Tiling](img/week-01/thu-13-tiling-c.png)

- Memory alignment via padding
- Disadvantage: awkward (e.g. prime) dimensions make tiling inefficient

**Part 3: FlashAttention** (no notes yet; summary below)

#### Answers to my questions

**Forward vs backward propagation**
- **Forward pass:** the input flows through the layers, first to last, producing the output. Inference is *only* forward passes: prefill is one forward pass over the prompt, and each decode step is one forward pass for one new token.
- **Backward pass:** training only. Starting from the loss (how wrong the output was), go back through the layers computing gradients, i.e. how each weight should change. It needs the intermediate values (activations) saved during the forward pass.
- **Recomputation** is about those saved values. Storing all of them costs memory and memory traffic, so you keep only some and recompute the rest during the backward pass. You spend FLOPs (cheap, often idle) to avoid memory reads and writes (expensive). It's the same trade as Brrr's rematerialization.
- **In inference** there's no backward pass, but the same trade shows up: FlashAttention recomputes instead of storing the attention matrix, and kipply suggests skipping the KV cache at tiny batch sizes.

#### Corrections to my notes

- **"Not all things should be low precision, e.g. store sum in FP16."** The lesson is the reverse: multiply in low precision (BF16/FP16/FP8), but **accumulate sums in FP32**. Adding many small 16-bit numbers into a big running sum loses precision (small values get rounded away) or overflows. Tensor Cores do this automatically: 16-bit inputs, 32-bit accumulator.
- **"Prime dimension makes it useless."** Not useless, just wasteful. If a dimension isn't a multiple of the tile size, the last tiles are partly empty but cost as much as full ones. Padding to a multiple (64, 128) fixes it.

#### Summary: six ways to make GPU code fast

| Technique | Problem it fixes | Idea | Where you'll meet it in inference |
|---|---|---|---|
| Avoid control divergence | idle threads in a warp | keep all 32 threads on the same path | inside kernels; not a serving knob |
| Low precision | too many bytes moved; slow math | BF16/FP8 inputs, FP32 accumulation | week 6 quantization; FP8 KV cache |
| Operator fusion | memory round-trips between ops | one kernel does several ops | vLLM's fused kernels, `torch.compile` |
| Recomputation | memory traffic for stored values | recompute instead of store and reload | FlashAttention |
| Memory coalescing | wasted DRAM bursts | neighbouring threads read neighbouring addresses | KV cache layout, PagedAttention block design |
| Tiling | reading the same data from HBM again and again | load a tile into shared memory once, reuse it | every matmul kernel; FlashAttention |

**The roofline in one picture:**

```
achieved FLOPS
   │              _______________________  ← flat roof = peak compute (A_f)
   │            /
   │          /  ← slope = memory bandwidth (A_bm)
   │        /
   │      /
   └─────────┬────────────────────────────  arithmetic intensity (FLOPs per byte)
        ridge point = A_f / A_bm
```

- **Left of the ridge:** memory-bound. Raise intensity (fusion, tiling, batching) or move fewer bytes (low precision).
- **Right of the ridge:** compute-bound. Only faster math helps (Tensor Cores, lower-precision math).

#### What's important but not in my notes (Claude's additions)

- **BF16 vs FP16.** Both are 16 bits. BF16 keeps FP32's exponent range with less precision, so values don't overflow; that's why LLMs train and serve in BF16. FP8 comes in two flavours: E4M3 (more precision, used for weights and activations) and E5M2 (more range).
- **Tile and wave quantization.** Matmul speed drops when dimensions aren't multiples of the tile size, or when the number of tiles doesn't divide evenly over the SMs (the last "wave" runs partly empty). That's why model sizes are multiples of 64 or 128: Llama's vocabulary is 128,256 = 128 × 1,002.
- **FlashAttention (lecture part 3).** Plain attention writes the full S × S score matrix to HBM, reads it back for the softmax, and again for the multiply with V, so memory traffic grows with S². FlashAttention loads tiles of Q, K and V into shared memory, computes the softmax piece by piece with a running max and sum ("online softmax"), and never stores the S × S matrix. The result is exactly the same, with far less memory traffic. It's tiling, fusion and recomputation together. In serving, FlashAttention-style kernels handle prefill, and decode uses kernels specialised for reading the (paged) KV cache.

### Part B · Transformer Inference Arithmetic (kipply)

#### My highlights

- "…and then sampling additional tokens one by one (this is where the autoregressiveness surfaces)."
- "The transformer performs self-attention, which requires the kv values for each item currently in the sequence (whether it was prompt/context or a generated token)."
- "Flop bound would then mean that there is time when nothing is being passed through memory, and memory bound would mean that no floperations are occurring."
- "…two things we store in our GPUs — kv cache and weights."
- "We can multiply by two to get bytes. So to calculate the size of the weights for a 52B model: 52e12 · 2 = 104e12 bytes ≈ 104GB." (kipply's typo: it should be 52e9 · 2 = 104e9 bytes. The 104 GB is right.)
- "We'd need at least three GPUs just to have all the weights loaded in."
- "Higher batch sizes are more efficient in terms of how much GPU time it takes to process the same request. On the other hand, at batch sizes this low we're bound to be memory bound, and should forego the kv cache and just pay the flops cost instead."

#### Summary, section by section

**1. KV cache**
- Inference = **prefill** (the whole prompt in parallel) + **decode** (one token at a time; that's "autoregressive").
- Each token makes Q, K and V. A new token's Q is compared with the K of every earlier token, and their V's are blended by those scores. So token #101 needs the K and V of tokens #1–100.
- Old tokens' K and V never change, so cache them: **trade memory for compute**. Without the cache, total work grows quadratically.
- Shape per layer: `[batch, 2, n_heads, seq_len, d_head]`.
- Bytes per token: `2 (K and V) · 2 (bytes per 16-bit number) · n_layers · n_heads · d_head`, where `n_heads · d_head = d_model`.
- 52B model (64 layers, d = 8192): about **2 MB per token**, so a 2,000-token conversation needs about 4 GB.
- Llama-3.1-8B with GQA (8 KV heads): 2 · 2 · 32 · 8 · 128 = **128 KB per token**.

![My KV cache shape notes](img/week-01/thu-14-kv-shape.png)

**2. Memory vs compute: the 208 ratio**
- Computing K and V for one token takes 2·2·n_layers·d² FLOPs, and streaming W_k and W_v takes the same number of bytes (2 bytes per weight, 2 FLOPs per weight). These bytes are the **weights**, not the cache.
- A100: 312e12 FLOP/s ÷ 1.5e12 bytes/s = **208**. For one token, memory time is 208× compute time, so up to 208 tokens processed together take the same time as one.
- So prefill (many tokens at once) is compute-bound, and decode (one token per request) is memory-bound unless batched.

![My memory vs compute time calculation](img/week-01/thu-15-mem-vs-compute-time.png)

**3. Capacity**
- GPU memory holds weights + KV cache. 52B in FP16 = 104 GB, so at least 3 A100-40GBs just for the weights. With 3 GPUs (120 GB), 16 GB is left for the cache: about 8,000 tokens in total (e.g. batch 4 × 2,048 tokens).
- At tiny batch sizes compute sits idle, so kipply suggests even skipping the KV cache: recomputing is free when memory-bound.

**4. Model parallelism**
- **Pipeline parallel** splits by layers. Each GPU stores only its layers, so the model fits, but a single request uses one GPU at a time. Several requests in flight fill the pipeline: more throughput, same latency. Communication is cheap: one d-vector per stage boundary.
- **Tensor parallel** splits every layer. All GPUs work on the same token at once, so each token is up to N× faster. The cost is exchanging partial results inside every layer: an all-reduce, which is reduce-scatter + all-gather.
- Attention splits by heads (independent until W_o). In the MLP, W1 is split by columns and W2 by rows. Each needs one all-reduce.
- Communication per token per layer: 4 · (N−1)/N · d_model values per GPU. NVLink on the A100: 300 GB/s each way.

![Tensor parallel](img/week-01/thu-16-tensor-parallel.png)

**5. Latency**
- Step time = max(memory time, compute time, comms).
- Memory time = 2P bytes ÷ (N · A_bm): fixed per step.
- Compute time = B · 2P ÷ (N · A_f): grows with batch size.
- Comms: small batch ≈ 4 · n_layers · 8 µs (per-message delay); large batch ≈ B · 8 · n_layers · d ÷ A_c (data volume).
- Gopher (260B) on 16 A100s: batch 1 → **22 ms** per step (1 token); batch 512 → **53 ms** per step (512 tokens).
- More GPUs can't push latency to zero: memory and compute time shrink as 1/N, message delays don't.
- These are best-case floors; real systems are slower (see section 9).

![Small-batch latency](img/week-01/thu-17-small-batch.png)

![Latency](img/week-01/thu-18-latency-a.png)

![Latency](img/week-01/thu-19-latency-b.png)

**6. Batch sizes**
- Below B* = A_f / A_bm (208 on the A100): memory-bound, so extra batch is free throughput. Above it: compute-bound, so extra batch only adds latency.
- Each of the 4 sync points per layer needs compute ≥ comms. FLOPs per comms byte ≈ d / N must exceed A_f / A_c (1,040 on A100 + NVLink). The weakest step is W_o.
- Three strategies: low-traffic API (small batches), busy API (the smallest compute-bound batch), offline bulk jobs (the biggest batch that fits).

**7. FLOPs counting**
- Per layer per token: q, k, v 6d² + W_o 2d² + MLP 16d² = **24d² FLOPs from 12d² weights**. FLOPs = 2 × weights.
- 52B: 24 · 64 · 8192² ≈ 103B FLOPs per token ≈ 2 × 51.5B. The embeddings make up the rest of the 52B.
- Vector ops (layer norm, softmax, ReLU) are about d, not d², so negligible in FLOPs.
- The catch: attention over the context costs about 4 · d · S per layer per token, roughly 30% extra for Llama-8B at an 8k context.

**8. Intermediate memory costs** (not covered in our session)
- The vector ops are negligible in FLOPs but **not in time**: they're memory-bound (softmax, the q·k product, ReLU, dropout), and every unfused kernel adds a read and a write.
- In a 336M-parameter model (d = 1024) they took **43% of the time**. They grow with d while matmul FLOPs grow with d², so at 52B (d 8× larger) they drop to about **5%**.
- Fusion is the fix: kipply counts the softmax doing about 3× more memory passes than necessary.

**9. Comparing against real benchmarks** (not covered in our session)
- A 13B model (40 layers, d = 5120) on FasterTransformer, batch 1, 512-token context:
  - **1 GPU:** predicted 16.8 ms per token, measured **22.0 ms** (76% of ideal). Explained by reaching only about 90% of peak bandwidth (→ 18.5 ms), intermediate activations (+2.2 ms → 20.7 ms) and small stuff (embeddings, sampling, kernel launches).
  - **2 GPUs:** predicted 8.4 ms + about 1 ms comms, measured **13.5 ms** (62%). Smaller tensors get less bandwidth (about 87%), activations take about 2 ms, and comms (40–50 µs per layer, about 1.7 ms) weren't overlapped with compute.
- In prefill, the matmuls reached only 54–72% of peak FLOPS.
- **Lesson:** the formulas are floors. Expect real decode at roughly 70–90% of the bandwidth limit, and matmuls well below peak FLOPS.

#### Answers to my questions while reading

- **Is d_model the embedding?** No. d_model is a *size* (4,096 for Llama-8B); the embedding is the vector of that size a token starts as. After each layer it's called a hidden state: same size, now shaped by context.
- **Why 2 bytes for K and V?** It's not about K and V: every number in FP16/BF16 is 16 bits = 2 bytes. In FP8 it's 1 byte, which halves the cache.
- **What's n_heads · d_head?** The token vector cut into slices, one per head: 64 × 128 = 8,192 = d_model.
- **What is a head?** One independent attention computation on one slice of the vector, free to learn its own relationship (e.g. which noun "it" refers to).
- **Does pipeline parallel need one GPU to hold the whole model?** No. "Loading" means two things: *storing* the weights (done once, split across GPUs, so the model fits) and *streaming* them to the compute units every token (only one GPU at a time, for one request).
- **Is the pipeline "assembly line" speculative decoding?** No. It fills the pipeline with **other users'** independent requests, and each request still waits for its own previous token. Speculative decoding guesses future tokens of the **same** request.
- **Latency in one line:** step time = the slower of (reading all the weights) and (doing everyone's math). See section 5 for the formulas.

#### Corrections to my Notion notes

- **"Pipeline parallel doesn't exhaust the memory as each GPU loads its respective weights."** kipply means memory **bandwidth**: with one request, only one GPU streams weights at a time, so 3 of the 4 GPUs' bandwidth sits unused. Capacity (fitting the model) is fine.
- **"How much memory required? 2·2·n_layers·d², same as compute."** The number is right, but it's the bytes of the **weights W_k and W_v** streamed to compute K and V, not the size of the KV cache (that's 2·2·n_layers·d per token).
- **"How much time H100 takes."** kipply's numbers are for the A100 (312 TFLOPS, 1.5 TB/s, ratio 208). An H100 SXM (about 989 TFLOPS dense BF16, 3.35 TB/s) has a ratio of about 295, so it's even more memory-bound in decode.

#### What's important but not in kipply (Claude's additions)

- **Llama differs from kipply's model:** GQA (8 KV heads, so a 4× smaller KV cache), a SwiGLU MLP with 3 matrices of 4096 × 14336, about 8.03B parameters in total. 2P still holds: about 16B FLOPs per token.
- **Mixture-of-experts models** (most large open models today) use only a few experts per token. So FLOPs per token = 2 × *active* parameters, but memory must hold (and, across a batch, stream) *all* the parameters. The roofline math still works with those two numbers.
- **vLLM knobs for these ideas:** `--tensor-parallel-size`, `--pipeline-parallel-size`, `--max-num-seqs` (batch size cap), `--kv-cache-dtype fp8` (1-byte cache).
- **kipply's exercises** at the end of the post are good practice. Number 10 (52B on 4 GPUs at batch 256: compute ≈ 21 ms, comms ≈ 4 ms) checks the latency formulas.

**Where it sits on the roofline:**
- CS336 part 2 is the toolbox for moving a kernel to the right on the roofline (fusion, tiling) or getting more out of the bandwidth (low precision, coalescing).
- kipply puts a whole model on the roofline: decode intensity ≈ batch size, and the ridge is A_f / A_bm (208 on the A100). Prefill sits right of the ridge; small-batch decode sits far to the left.

**Surprised me / I'd push back on:**

**Open questions → test in lab:** (suggested by Claude; delete what doesn't interest me)
- [ ] Week 2: does my batch-1 decode on the L40S reach 70–90% of the bandwidth floor, like kipply's FasterTransformer run?
- [ ] Week 5: where is the knee in throughput vs batch size, and is it near the L40S ridge point?
- [ ] Week 6: does FP8 make batch-1 decode close to 2× faster?

---

## Fri · build, skim · Hand-derive arithmetic intensity for your model

- [ ] Done · date:

> **⏸ Deferred (decided 2026-12-11).** Skipped for now; I'll come back to it when it's needed, at the latest before week 2's first serving run or week 5's load tests, since those benchmarks are checked against these numbers. The steps are below so I can pick it up cold.

Hand-derive arithmetic intensity for your target model, using kipply's numbers as the worked example. The value is producing your own figure.

- text: [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) · kipply

**What the exercise means:** arithmetic intensity = FLOPs done ÷ bytes moved. A GPU's ridge point = peak FLOPS ÷ memory bandwidth. Below the ridge you're memory-bound; above it, compute-bound. (Thursday's notes, Part B sections 2 and 5–7, have all the theory.)

**Steps** (pen and calculator; no GPU needed):
1. **Model size:** Llama-3.1-8B's parameter count P and weight bytes in BF16 (Thursday Part B, "What's important but not in kipply", has P ≈ 8.03B).
2. **Decode at batch 1:** FLOPs per token (≈ 2P), bytes read per token (all the weights), and their ratio: the intensity.
3. **L40S ridge point:** NVIDIA's datasheet, peak FP16/BF16 Tensor Core FLOPS (the **dense** figure, not the sparsity one with an asterisk) ÷ memory bandwidth.
4. **Compare:** how far below the ridge is batch-1 decode? Roughly what batch size reaches it?
5. **Prefill:** a 1,000-token prompt reads the weights once for 1,000 tokens. What's its intensity, and which side of the ridge is it on?
6. **Bonus:** weight bytes ÷ bandwidth = the minimum time per decode token at batch 1. Convert that to a maximum tokens/second.
7. **Optional, free:** do the same for my Mac's GPU bandwidth and compare with a small model running locally (Ollama / LM Studio).

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

> **⏸ Skipped for now (decided 2026-12-12). Revisit after week 7.** The lecture was too dense to follow before doing the hands-on weeks. By week 7 I'll have built most of what it covers (PagedAttention, continuous batching, quantization, speculative decoding), so it'll work as a recap. Meanwhile, the summary below is organized by topic with ▶ timestamps: before each week, read just the matching part. The Databricks opening is also still to read.
>
> **The two ideas to keep for now:**
> 1. Generating tokens is memory-bound: each step reads all the weights for little math, and only batching many users fixes that.
> 2. Batching doesn't help attention: each user has their own KV cache, so more users means proportionally more reading. That's why shrinking the KV cache (e.g. GQA in Llama-3.1-8B) matters.

Watch CS336 lecture 10 on inference, then read the prefill versus decode opening of the Databricks post.

- video: [CS336 Lecture 10: Inference](https://www.youtube.com/watch?v=fcgPYo3OtV0) · Stanford Online
- text: [LLM Inference Performance Engineering](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) · Databricks

### Lecture 10 summary

Timestamps (▶) point back into the video.

**TL;DR:** Generation is sequential, so it's **memory-limited**. The KV cache is the main bottleneck, and *"it's all about the memory for speed."* The biggest wins come from changing the model architecture to shrink the cache; after that come quantization, speculative decoding and systems tricks (continuous batching, PagedAttention).

#### 1. Why inference matters (▶ 0:00)
- Inference isn't just chatbots. It's also batch jobs, evaluation, **test-time compute** (thinking = generating more tokens) and even **RL training**, which samples responses.
- Training is a one-time cost; inference is paid on every request. Scale examples: OpenAI about 100B words/day; Cursor about 1B accepted lines of code/day.

#### 2. The three metrics (▶ 2:23)

| Metric | Meaning | Set by |
|---|---|---|
| **TTFT** (time to first token) | wait before anything appears | prefill (compute-limited) |
| **Latency** (per token, after the first) | how fast tokens stream | decode (memory-limited) |
| **Throughput** | tokens/s across all users | batch size |

High throughput ≠ low latency: a system can push many tokens overall while each user waits.

#### 3. Arithmetic intensity of one matmul (▶ 8:11)
X (B × D) × W (D × F), in BF16:
- FLOPs = 2·B·D·F
- Bytes = 2·B·D (read X) + 2·D·F (read W) + 2·B·F (write the output)
- When B ≪ D, F: **intensity ≈ B**.
- H100 "accelerator intensity" = 989 TFLOPS ÷ 3.35 TB/s ≈ **295**. Compute-limited only if B > 295.
- B = 1 (a matrix-vector product) → intensity ≈ 1 → memory-limited. **That's generation.**

#### 4. KV cache (▶ 14:28)
- Naive generation re-runs the whole prefix for every new token (T² work per token). For causal models the prefix's work never changes, so cache K and V in HBM: about T work per token instead.
- **Prefill** builds the cache (parallel, compute-limited). **Generation** appends one token at a time (sequential, memory-limited).
- Cache size: for each sequence × token × layer × KV head, an H-dimensional K and V vector, at 2 bytes per number.

#### 5. Prefill vs generation: the MLP (▶ 17:56)
- Notation: S = prompt tokens being attended to; T = tokens being processed now. In prefill T = S; in generation T = 1.
- **MLP intensity = B·T.**
  - Prefill: T is large, so it's fine even at B = 1.
  - Generation: T = 1, so intensity = B = **the number of concurrent requests**. Efficiency depends on traffic.

#### 6. Attention intensity: the key insight (▶ 22:13)
- **Attention intensity = S·T / (S + T)**: about S/2 in prefill (good), and **about 1 in generation, whatever the batch size**.
- **Why batching doesn't help attention:** in the MLP every sequence reuses the *same weights* (read once, shared by the batch). In attention, every sequence reads *its own* KV cache ("every sequence is its own unique snowflake"), so bytes grow with B just as fast as FLOPs.
- **Summary:** prefill is compute-limited; generation is memory-limited. MLP intensity = B (needs many concurrent requests). Attention intensity = 1, and it can't be raised.

#### 7. Latency and throughput napkin math (▶ 27:36)
Llama-2-13B on one H100, 1,000-token sequences:
- **Memory** = parameters (2 bytes each) + **B ×** KV cache per sequence
- **Latency** ≈ bytes to read ÷ memory bandwidth (memory-limited, so FLOPs are ignored)
- **Throughput** = B ÷ latency

| Batch | Latency per token | Throughput | Note |
|---|---|---|---|
| 1 | ≈ 8 ms | ≈ 124 tok/s | best latency |
| 64 | higher | much higher | the trade-off |
| 256 | higher still | diminishing returns | **≈ 240 GB: doesn't fit on an H100** |

- **Smaller batch = better latency; larger batch = better throughput.** Throughput flattens because B is in both the numerator and the denominator (KV reads grow with B), and memory caps the batch anyway.
- **The easy win (▶ 34:16):** run **M copies** of the model. No communication, same latency, M× throughput. *"Don't forget easy things."* Shard the model (and the KV cache) only when it doesn't fit.
- **TTFT** is mostly prefill time: compute-limited, so it's mostly set by the architecture and how busy the GPU is.

#### 8. Shrinking the KV cache with architecture (▶ 37:18)
*"Technically this lecture is on inference, but secretly it's on model architectures."*

| Technique | What it shares or shrinks | Example | Trade-off |
|---|---|---|---|
| **GQA** (▶ 39:32) | fewer KV heads; groups of query heads share one | Llama 3 (incl. 8B: 32 Q heads, 8 KV heads) | accuracy ≈ unchanged. Llama-2-13B with 5:1 GQA: less memory, much higher throughput, and batch 256 now fits |
| **MQA** | a single KV head | early models | too little expressiveness |
| **MLA** (▶ 43:37) | projects K and V into a small latent vector | DeepSeek-V2: ~16,000 → 512 dims | needs extra dims for RoPE; accuracy kept |
| **CLA** (▶ 46:06) | shares KV *across layers* (GQA shares across heads) | research | slight perplexity cost; better accuracy-per-cache-byte |
| **Local / sliding-window** (▶ 47:50) | attends only to the last K tokens, so the cache stays constant size | Mistral, Longformer | loses long-range recall, so mix with global layers. **Character.AI:** 1 global layer per 6, plus cross-layer KV sharing |

#### 9. Beyond transformers (▶ 52:43)
- **State-space models** (S4 → H3/Hyena → **Mamba**): a fixed-size state instead of a growing KV cache. Early SSMs failed at *associative recall* (look up a key far back); Mamba fixed that up to about 1B scale. **Jamba** (52B MoE) is a hybrid: mostly Mamba, a few transformer layers.
- **Linear attention** (▶ 57:15): rewrite the softmax kernel so attention runs like an RNN, linear in sequence length. **MiniMax** (456B MoE) uses it, with some full-attention layers kept.
- The pattern in strong recent models: **most layers are linear or local attention, with a few full-attention layers.** The trade-off is state size vs recall ability.
- **Diffusion for text** (▶ 1:01:07): generate all tokens at once, then refine over several passes. Not autoregressive, so it saturates the GPU easily. Inception Labs' models are very fast on code; general quality is still an open question.

#### 10. Quantization (▶ 1:04:56)
- Fewer bytes → lower latency and higher throughput, at some accuracy risk. FP32 is for training; **BF16 is the inference default**; then FP8/INT8, and even INT4.
- **Post-training quantization** (common) vs quantization-aware training (needs retraining).
- **INT8 absmax:** scale by the largest value to fit in −128…127; dequantize to do the math.
- **LLM.int8():** large *outlier* values (common in big models) are kept in 16-bit, the rest in INT8. It saves memory but is actually slower.
- **AWQ** (activation-aware weight quantization): uses activations to decide which weights matter. Low-bit weights, about **3× speedup**. → week 6.

#### 11. Pruning + distillation (▶ 1:08:48)
NVIDIA: score layers, heads and hidden dims on calibration data, cut the unimportant ones, then **distill** the original model into the pruned one. 15B → 8B with hardly any MMLU drop; → 4B with some drop.

#### 12. Speculative decoding: lossless (▶ 1:11:10)
- **Checking is faster than generating:** scoring K given tokens is a prefill (parallel, compute-limited).
- **Algorithm:**
  1. A small **draft** model p generates K tokens.
  2. The **target** q scores all of them in one pass.
  3. Accept each token with probability **min(1, q/p)**.
  4. On the first rejection, sample from the normalized **max(q − p, 0)** and stop.
- **Exact samples from the target model**, guaranteed (it's a form of rejection sampling). About **2× speedup**.
- Draft ≈ much smaller than the target (e.g. 1B for 8B), ideally distilled from it. Variants: **Medusa** (extra heads predict several tokens in parallel), **EAGLE** (the draft uses the target's internal features). → week 7, with Llama-3.2-1B as the draft.

#### 13. Systems: serving live traffic (▶ 1:17:30)
- Real traffic is messy: requests arrive and finish at different times, with different lengths, some sharing prefixes.
- **Continuous batching** (Orca): the scheduler gets control back after *every* decode step, and new requests join immediately; *"the train doesn't wait for you."*
- **Selective batching:** flatten all requests' tokens together for the MLP (the bulk of the compute); handle attention per request.
- **PagedAttention** (vLLM): the KV cache lives in fixed-size blocks placed wherever there's space, like OS virtual-memory pages. This removes internal fragmentation (space reserved for tokens never generated) and external fragmentation (gaps between requests). Shared prefixes use **reference counts + copy-on-write**. → weeks 2 and 4.

#### 14. Closing message (▶ 1:21:22)
Inference is memory-limited and dynamic. Systems work matters, but *"probably even more opportunity in the modeling and architecture"*: what you really care about is accuracy per resource budget, not running one particular model faster.

### Corrections and caveats

- **"FLOPs for a feedforward pass is 6 × tokens × parameters"** (▶ 7:47) is the *training* number (forward 2 + backward 4). An **inference forward pass is 2 × parameters per token**, as in Thursday's FLOPs counting.
- The batch example says "batch size of 16" but then "all 64 sequences". From the GQA section (▶ 41:20, "batch size of 64") it's **64**.
- The lecture's "latency" means **time per output token**, not TTFT. vLLM and your week 3 dashboards call it **ITL** (inter-token latency) or TPOT.
- "3.3 bytes per second" for the H100 is a slip for **3.35 TB/s**.

### How it connects to what I've covered (Claude's additions)

- **The ratios match.** The lecture's 295 for the H100 is kipply's 208 for the A100 (peak FLOPS ÷ bandwidth), and "intensity = B" is kipply's "intensity = batch size".
- **Attention intensity ≈ 1 completes kipply's picture.** kipply left out KV cache reads. With batching, the MLP can become compute-bound, but attention never does. So **at long contexts and high batch, KV cache reads become the bottleneck**, which is why every technique in section 8 targets the cache.
- **Llama-3.1-8B is already the GQA example:** 8 KV heads for 32 query heads gives the 128 KB per token you worked out on Thursday, instead of 512 KB.
- **The course weeks this lecture previews:**

| Lecture topic | Course week |
|---|---|
| TTFT, latency, throughput | week 3 dashboards, week 5 load tests |
| PagedAttention, block tables | week 2 |
| Continuous batching, prefix sharing (RadixAttention extends copy-on-write sharing to a tree of prefixes) | week 4 |
| Quantization: AWQ, LLM.int8() | week 6 |
| Speculative decoding: draft + verify, EAGLE | week 7 |
| M copies vs sharding | week 8 (data parallel replicas vs tensor parallel) |
| Character.AI's local/global + KV sharing | week 9 reading |

- **Questions for the lab:**
  - [ ] Week 5: does throughput flatten as batch grows, like the Llama-2-13B table, and where does memory stop me?
  - [ ] Week 5: at long input lengths, does decode stay slow even at high batch (attention intensity ≈ 1)?

**Still to do:** read the prefill vs decode opening of the Databricks post.

---

## Week 1 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
