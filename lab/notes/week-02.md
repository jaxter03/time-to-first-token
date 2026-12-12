# Week 2: vLLM: deploy it, then read its internals

**Focus.** Stand the service up, then go into the block manager and scheduler until the paging design is obvious from the code.

**Deliverable.** An OpenAI-compatible endpoint serving a 7-8B model, plus your own notes explaining PagedAttention and the V1 scheduler from source.

- [ ] Deliverable done

---

## Mon · read, skim · PagedAttention announcement and paper

- [x] Done · date: 2026-12-12 (blog post read and highlighted; the paper's block-table section is covered by the Q&A below, but I haven't opened the paper itself)

Read the PagedAttention announcement for the mechanism: prior systems waste 60 to 80 percent of KV memory on fragmentation and over-reservation, fixed-size blocks cut waste under 4 percent. Then skim the paper's block-table section.

- text: [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) · vLLM blog · local PDF: `lab/reading/w02-pagedattention-vllm-blog.pdf`
- paper: [Efficient Memory Management for LLM Serving](https://arxiv.org/abs/2309.06180) · Kwon, Li, Zhuang, Sheng et al · SOSP 2023

**TL;DR:** Decode is memory-bound, so throughput depends on how many requests fit in one batch, and that depends on KV cache memory. Old systems reserved one contiguous chunk per request for the maximum length and wasted 60–80% of it. PagedAttention stores the KV cache in small fixed-size blocks, placed anywhere and found through a per-request **block table**, like OS virtual memory. Waste drops below 4%, many more requests fit, and blocks can be shared between sequences.

### My notes (from Notion, cleaned up)

**First principle.** During autoregressive decoding, every input token produces its attention key and value tensors, and they're kept in GPU memory to generate the next tokens.

**Problems with the KV cache:**
- **Large:** up to 1.7 GB for a single sequence (LLaMA-13B).
- **Dynamic:** its size depends on sequence length, which isn't known in advance.
- Existing systems waste **60–80%** of KV memory to fragmentation and over-reservation.

**Basic idea:** based on the classic idea of virtual memory and paging in operating systems. Keys and values that are continuous for the sequence are stored in **non-continuous** memory.

**Toy example.** One array of 24 slots; each slot holds K and V of one token (per layer).

*Non-paged:* each request reserves 8 slots, because the server doesn't know how long it will be. Bookkeeping is just a start address per request. Lots of slots are wasted.

```
slots  0–7  : [The ][cat ][sat ][ ·  ][ ·  ][ ·  ][ ·  ][ ·  ]   reserved for A
slots  8–15 : [Hi  ][there][ · ][ ·  ][ ·  ][ ·  ][ ·  ][ ·  ]   reserved for B
slots 16–23 : [I   ][love][pizza][so ][ ·  ][ ·  ][ ·  ][ ·  ]   reserved for C
```

*Paged* (blocks of 4 slots):
- Step 0: A, B, C and D all start; each gets one block for its prompt.
- Step 1: each request generates one token. A writes "on", B writes "friend". C's block P2 is full, so it gets new block P4; D's block P3 is full, so it gets P5.
- Step 2: B has finished, so its block is freed (and A reuses it).

```
P0 (slots  0–3) : [The ][cat ][sat ][ ·  ]   A
P1 (slots  4–7) : [Hi  ][there][ · ][ ·  ]   B
P2 (slots  8–11): [I   ][love][pizza][so ]   C
P3 (slots 12–15): [Once][upon][ a  ][time]   D
P4 (slots 16–19): free
P5 (slots 20–23): free
```

Comparison:

![Paged vs non-paged comparison, part 1](img/week-02/mon-01-comparison.png)

![Paged vs non-paged comparison, part 2](img/week-02/mon-02-comparison.png)

**Waste:** only the slots of each request's last block can be empty, which keeps waste below 4%.

**Parallel sampling.** One prompt can be shared to generate several outputs. For safe sharing, PagedAttention keeps **reference counts** of physical blocks and uses **copy-on-write**.

![Copy-on-write](img/week-02/mon-03-copy-on-write.png)

### My highlights (PDF)

1. p1: vLLM utilizes **PagedAttention**, our new attention algorithm that effectively manages attention keys and values.
2. p2: Serving throughput when each request asks for one output completion: vLLM achieves **14x–24x** higher throughput than HF and **2.2x–2.5x** higher than TGI. With three parallel output completions: **8.5x–15x** higher than HF and **3.3x–3.5x** higher than TGI.
3. p2: In the autoregressive decoding process, all the input tokens to the LLM produce their attention key and value tensors, and these tensors are kept in GPU memory to generate next tokens.
4. p2: **Large:** takes up to 1.7 GB for a single sequence in LLaMA-13B. **Dynamic:** its size depends on the sequence length, which is highly variable and unpredictable. … Existing systems waste **60%–80%** of memory due to fragmentation and over-reservation.
5. p3: PagedAttention, an attention algorithm inspired by the classic idea of **virtual memory and paging** in operating systems.
6. p3: PagedAttention allows storing continuous keys and values in **non-contiguous memory space**.
7. p4: … as in OS's virtual memory: one can think of **blocks as pages, tokens as bytes, and sequences as processes**.
8. p4: The contiguous **logical blocks** of a sequence are mapped to non-contiguous **physical blocks** via a **block table**.
9. p7: Memory waste only happens in the **last block** of a sequence. In practice, this results in near-optimal memory usage, with a mere waste of **under 4%**.
10. p7: Another key advantage: efficient memory sharing. For example, in **parallel sampling**, multiple output sequences are generated from the same prompt.
11. p9: Different sequences can share blocks by mapping their logical blocks to the **same physical block**.
12. p9: To ensure safe sharing, PagedAttention keeps track of the **reference counts** of the physical blocks and implements the **Copy-on-Write** mechanism.
13. p14: Memory sharing greatly reduces the memory overhead of complex sampling algorithms, such as parallel sampling and **beam search**, cutting their memory usage by **up to 55%**. This can translate into **up to 2.2x** improvement in throughput.
14. p14: LMSYS and vLLM built the FastChat-vLLM integration to support growing demand (up to 5x more traffic). In an early internal micro-benchmark, the vLLM backend achieved **up to 30x** higher throughput than the initial HF backend.

### Summary of the post, passage by passage

**1. Cut the cache into blocks.** Each request's KV cache is split into fixed-size blocks (16 tokens by default; 4 in the post's diagrams). The PagedAttention kernel looks up where each block lives and reads it from there.

**2. Borrow from OS virtual memory.**

| Operating system | PagedAttention |
|---|---|
| process | sequence (request) |
| page (4 KB) | block (16 tokens) |
| byte (smallest addressable unit) | token (one slot) |
| page table | block table |
| demand paging | allocate a new block only when the last one is full |

"Tokens as bytes" means a token is the smallest unit you address, not that it's one byte. For Llama-3.1-8B a token's slot is 128 KB across all layers, so a 16-token block is **2 MB**.

**3. Waste only in the last block, under 4%.** Every block except the last is full, so a request wastes at most 15 slots, about 8 on average (≈ 1 MB for my model). As a percentage this depends on length: ≈ 8% at 100 tokens, ≈ 1.6% at 500, ≈ 0.4% at 2,000. The paper measured that older systems kept actual token data in only **20–38%** of KV memory. The rest was lost in three ways:

| Waste | What it is |
|---|---|
| Reserved | slots held now for tokens that come later |
| Internal fragmentation | slots reserved but never used (the answer ended early) |
| External fragmentation | free gaps between reservations, too small for a new request |

Less waste → more requests per batch → the same weight read serves more tokens → more throughput.

**4. Sharing with reference counts and copy-on-write.** The OS idea is `fork()`: a copied program shares its parent's pages until one of them writes. Example, prompt "The future of artificial intelligence is", two outputs:

```
Step 0  P0 [The][future][of][artificial]  ref 2     block_table[A] = [0, 1]
        P1 [intelligence][is][ · ][ · ]     ref 2     block_table[B] = [0, 1]

Step 1  A writes "likely": P1 is shared (ref 2) → copy P1 to P2, A → [0, 2], P1 ref 1, then write
        B writes "a":      P1 ref is now 1 → write directly, no copy
```

- **Full blocks never need copying.** Past tokens' K and V never change, so full blocks are read-only and can be shared forever. Only the partly-filled last block is ever copied, at most once per sequence. That's 2 MB for my model, a few µs.
- **Freeing:** when a sequence finishes, each of its blocks loses one count; a block returns to the free list at 0.
- **At real size:** a 1,000-token prompt with 4 answers stores 512 MB of prompt KV without sharing vs ≈ 136 MB with it.

**5. What sharing is worth.**
- Up to **55% less memory** for parallel sampling and beam search, which translates into up to **2.2×** throughput.
- In the paper, the savings are much bigger for **beam search** (37.6–55.2%) than for parallel sampling (6.1–9.8%). Beams keep branching from long common beginnings, so more of their blocks are shared.
- The post closes with LMSYS: vLLM served Chatbot Arena and Vicuna, at up to **30×** the throughput of their first Hugging Face backend.

### From my questions (Q&A)

**Q: Without paging, how does the server find a request's tokens? Does it scan VRAM?**
No. Each request has a start address, and token i is at `start + i × bytes_per_token`. With paging it's one more step: `block_table[seq][i // 16]` gives the physical block, and `i % 16` gives the slot inside it. Neither searches VRAM.

```
non-paged:  C's position 5 → slot = start[C] + 5 = 16 + 5 = 21
paged:      C's position 5 → block_table[C][5 // 4] = P4 → slot = 4 × 4 + (5 % 4) = 17
```

**Q: Is the KV cache "loaded into VRAM"?**
No, it lives in VRAM the whole time. It's written there as each token is computed and stays until the request ends. "Fetching" means reading it **from VRAM into the SMs** (registers / shared memory) to do the attention math. An SM has only a few hundred KB, so even a contiguous KV cache is read in chunks.

**Q: Does paging make the GPU read VRAM more times?**
No. Both approaches read every KV byte **exactly once per decode step**. For a 1,000-token request on my model, that's 4 MB per layer either way. Paging adds 63 block-table lookups ≈ 252 bytes, about 0.006%.

**Q: How does a block travel to the compute cores? All at once, or slot by slot?**
Neither. Memory moves in **32–128-byte chunks**, and many threads request chunks at the same time.
- One K vector for one head = 128 numbers × 2 bytes = 256 bytes; one block's K for one head = 16 × 256 bytes = **4 KB**.
- A warp of 32 threads loads 16 bytes each per instruction = 512 bytes = 2 tokens. So a block takes **8 load instructions**, issued back to back without waiting.
- The kernel **prefetches the next block** while computing on the current one.
- Requests and heads run in parallel on different SMs; very long sequences are split across several SMs and combined at the end.
- Each trip from VRAM takes ≈ 600 ns, so to keep 864 GB/s flowing about **520 KB must always be in flight** (864 GB/s × 600 ns) ≈ 3.6 KB per SM. That's why kernels run many warps, and one more reason big batches help.

**Q: But VRAM → compute cores is the expensive, bandwidth-limited part, right?**
Yes. That's why decode is memory-bound. Every step reads all the weights (shared by the batch) plus every request's own KV cache. On my L40S, the bandwidth-only minimums are:

| Situation | Weights | KV | Step time (min) | Tokens/s |
|---|---|---|---|---|
| 1 request, 1,000 tokens | 16 GB | 0.13 GB | ≈ 18.7 ms | ≈ 53 |
| 64 requests, 1,000 tokens each | 16 GB | 8.2 GB | ≈ 28 ms | ≈ 2,300 |
| 32 requests, 4,000 tokens each | 16 GB | 16.4 GB | ≈ 37.5 ms | ≈ 850 |

Paging doesn't change this cost. What helps is **reading fewer bytes**: GQA (already in Llama-3.1-8B), FP8 KV cache and quantized weights (week 6), and prefix caching (week 4).

**Q: What is the L40S?**
NVIDIA's data-center GPU from the Ada Lovelace generation (the same chip family as the RTX 4090), and my RunPod GPU.

| | L40S | A100 | H100 SXM |
|---|---|---|---|
| VRAM | 48 GB GDDR6 | 40/80 GB HBM2e | 80 GB HBM3 |
| Bandwidth | **864 GB/s** | 1.6–2.0 TB/s | 3.35 TB/s |
| BF16 dense | ≈ 362 TFLOPS | 312 TFLOPS | ≈ 989 TFLOPS |
| FP8 | yes | no | yes |
| NVLink | no (PCIe only) | yes | yes |

Use the **dense** numbers from spec sheets, not "with sparsity". Its weak spot is bandwidth, which is what limits decode.

**Q: Where does the OS comparison stop working?**
- In the OS, the **hardware** (MMU/TLB) translates addresses. In vLLM, the attention **kernel reads the block table itself**.
- When memory runs out, the OS swaps pages to disk. vLLM **preempts** a request: either swaps its blocks to CPU memory or drops them and recomputes later (V1 recomputes by default).
- The OS also uses page tables for protection between programs; vLLM doesn't need that.

**Q: Why 16 tokens per block?**

| Smaller blocks | Larger blocks |
|---|---|
| ✅ less waste in the last block | ❌ more waste in the last block |
| ❌ more lookups per step | ✅ fewer lookups |
| ❌ smaller reads, less efficient bandwidth use | ✅ big, efficient reads |
| | ❌ prefixes must match a whole block before they can be shared |

The paper found 16 a good balance. Flag: `--block-size`. (On my RTX PRO 4500, vLLM 0.35 picked **64** by itself; see Tuesday.)

### Corrections to my notes

- **"Wastes around 80%"** → the post says **60–80%**. The paper measured that only 20–38% of KV memory held real token data.
- **"Allows storing of continuous keys and values"** → the key part is that keys and values that are continuous *for the sequence* are stored in **non-contiguous** memory.
- **Under "Disadvantage": "only slots of last blocks are empty, below 4%"** → that's the main **advantage**. The real downsides:
  - the attention kernel is a bit slower: the paper measured **20–26%** higher attention-kernel latency than a highly tuned contiguous kernel, from the block-table lookups and less-optimized code. Newer kernels (FlashAttention / FlashInfer with paged KV) mostly close this gap.
  - more complexity: a block manager, reference counts, and preemption when blocks run out.
- **The "Block size trade off" heading was empty** → see the table in the Q&A above.
- **"Same sequence can be shared"** → it's the same **prompt** that's shared, by several output sequences.
- **"Takes 1.7 GB for a single sequence"** → that's specifically **LLaMA-13B** at full length. My model with GQA is 128 KB per token, so ≈ 1 GB at 8,192 tokens.

### Things the post leaves out (Claude's additions)

- **The 24× isn't from paging alone.** It also comes from **continuous batching** (requests join and leave every step; week 4) and optimized kernels. Paging is what lets those big batches fit in memory.
- **More requests fit, but each user's tokens come slower.** On my L40S with 500-token requests: about 28 requests fit without paging (reserving 8,192 tokens each) vs 256 with paging (capped by `--max-num-seqs`). Throughput rises from ≈ 1,350 to ≈ 6,800 tokens/s, but time per token goes from ≈ 21 to ≈ 37.5 ms.
- **vLLM doesn't use less VRAM; it uses it better.** At startup it takes ≈ 90% of VRAM (`--gpu-memory-utilization 0.9`) and turns everything left after the weights into the block pool. On Tuesday `nvidia-smi` will show the GPU nearly full before any request. Look for **"GPU KV cache size: N tokens"** in the startup logs: that's the pool.
- **One block table serves all layers.** Each layer has its own KV array, but block id 4 means the same position in every layer.
- **What happens when blocks run out: preemption.** The scheduler pauses a request and frees its blocks, then recomputes them later. That's Thursday's scheduler reading.
- **vLLM V1 differs from this 2023 post.** It shares **only full blocks**, which are never written again, so there's **no copy-on-write**. A request with `n` answers is split into `n` requests, and their shared prompt blocks are found by **prefix caching**: each full block is identified by a hash of its tokens. Reference counts remain. When tracing the code on Friday, look for **block hashing and reference counts**, not copy-on-write. Prefix caching also lets *different* users with the same system prompt share blocks (week 4).

**In my words:**

**Where it sits on the roofline:** PagedAttention doesn't change the roofline itself. Decode stays memory-bound, and each request's KV cache is still read in full every step (attention intensity ≈ 1). What it changes is **how many requests fit in a batch**. More requests sharing each weight read raises the intensity of the weight matmuls (≈ batch size), moving decode **to the right**, toward the ridge point.

**Surprised me / I'd push back on:**

**Open questions → test in lab:**
- [x] Week 2 (Tue): what "GPU KV cache size: N tokens" does vLLM report, and how close is it to my estimate? → On the RTX PRO 4500 (used instead of the L40S): **95,232 tokens**, predicted ≈ 96,000–104,000. See Tuesday.
- [x] Week 2 (Tue): batch-1 decode speed vs the bandwidth ceiling → **52.4 tokens/s** vs 55.8 on the RTX PRO 4500 (94%). See Tuesday.
- [ ] Week 5: how does throughput change with `--max-num-seqs` (e.g. 16, 64, 256), and where does time per token become unacceptable?

---

## Tue · build · Serve a 7-8B model behind vLLM

- [x] Done · date: 2026-12-12 (on an RTX PRO 4500, not the planned L40S; see "What broke")

Serve Llama-3.1-8B-Instruct or Qwen2.5-7B behind vLLM's OpenAI-compatible server. Save the launch command, you reuse it for ten weeks.

- docs: [Modal vLLM example](https://modal.com/docs/examples/vllm_inference) · Modal docs
- tool: [RunPod](https://www.runpod.io) · GPU rental

Screenshots of every step: `img/week-02/tue/` (01–31; name, username and email blacked out).

**What I ran:**

*Setup (one-time):*

| Piece | Choice |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` (gated; access approved) |
| GPU | **1 × RTX PRO 4500 Blackwell**, 32 GB, RunPod Secure Cloud, On-Demand, $0.72/h (+ disk ≈ $0.73/h total) |
| Data center | **EU-RO-1** |
| Storage | network volume `inference-course`, 50 GB (≈ $4.50/month), mounted at `/workspace` |
| Template | `runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404`, container disk 40 GB, HTTP ports `8888, 8000`, TCP `22` |
| Env vars | `HF_TOKEN = {{ RUNPOD_SECRET_hf_token }}` (token kept as a RunPod secret), `HF_HOME = /workspace/hf` |

**Script:** [`lab/serve/vllm-llama8b.sh`](../serve/vllm-llama8b.sh) does all of the below (install if needed, reuse the API key, log versions, launch). On a new pod:

```bash
git clone https://github.com/jaxter03/time-to-first-token /workspace/time-to-first-token   # first time only; it stays on the volume
git -C /workspace/time-to-first-token pull
tmux new -s vllm
bash /workspace/time-to-first-token/lab/serve/vllm-llama8b.sh
```

The same steps by hand:

*Each session: install vLLM on the pod's own disk (≈ 1–2 min):*

```bash
pip install -q uv
uv venv --python 3.12 ~/vllm-env
source ~/vllm-env/bin/activate
uv pip install vllm --torch-backend=auto
```

*Launch (inside `tmux new -s vllm`):*

```bash
source ~/vllm-env/bin/activate
mkdir -p /workspace/logs
export VLLM_API_KEY=$(openssl rand -hex 16)
echo "$VLLM_API_KEY" > /workspace/.vllm_api_key && chmod 600 /workspace/.vllm_api_key

vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --api-key "$VLLM_API_KEY" \
  2>&1 | tee /workspace/logs/vllm-$(date +%F-%H%M).log
```

*Tests (second terminal, after `export VLLM_API_KEY=$(cat /workspace/.vllm_api_key)`):* `GET /v1/models`, one chat completion, then batch-1 speed with `time curl … "max_tokens":500, "ignore_eos":true`.

**Numbers:**

| What | Value |
|---|---|
| Driver / CUDA | 595.112.07 / 13.2 |
| vLLM / PyTorch | **0.35.0** / 2.14.0+cu132 |
| GPU memory (nvidia-smi / PyTorch) | 32,623 MiB / 31.4 GiB usable |
| Model loading | **14.96 GiB** in 28.3 s (first start incl. download: ≈ 4.5 min) |
| GPU KV cache size | **95,232 tokens** = 1,488 blocks × **64 tokens** |
| Max concurrency at 8,192 tokens/request | **11.62×** |
| Memory in use, idle | 28,270 MiB (`VLLM::EngineCore` 28,260 MiB), 3.5 GiB free |
| **Batch-1 decode** | 500 tokens in 9.551 s = **52.4 tokens/s** (≈ 19.1 ms/token) |
| Bandwidth ceiling (896 GB/s ÷ 16.06 GB) | 55.8 tokens/s (≈ 17.9 ms/token) → **94% of the ceiling** |

*Prediction vs reality* (worked out before startup finished):

| | Predicted | Actual |
|---|---|---|
| Weights | ≈ 15.0 GiB | 14.96 GiB ✅ |
| KV cache | ≈ 96,000–104,000 tokens | 95,232 ✅ just below |
| Max concurrency | ≈ 12× | 11.62× ✅ |
| Batch-1 speed | ≤ 55.8 tokens/s, likely 45–52 | 52.4 ✅ |

The KV pool came out slightly below the range because vLLM's working memory (activations, CUDA graphs) is ≈ 2.1 GiB, not the 1.5 GiB guessed: 28.67 − 14.96 − 11.63 ≈ 2.1 GiB.

**What broke:**
- **No L40S available.** Secure Cloud L40S was "Low" or out of capacity everywhere; a queued deploy sat at "Waiting for availability" (an auto-deploy that could start billing unattended, so I cancelled it). Switched the main GPU to the RTX PRO 4500 (same FP8 support, similar bandwidth, 32 GB instead of 48).
- **First network volume was in a sold-out data center.** It was empty, so I recreated it in EU-RO-1 (where the RTX PRO 4500 is "High") and deleted the old one.
- **Deploy page didn't attach the volume** when deploying from the Pods page ("Nothing mounted at the template's path"). Fix: choose the network volume first; the GPU list then shows only that data center.
- **"Exposed ports cannot be same"**: port 8000 added twice, and 8888 listed under both HTTP and TCP.
- **tmux `Ctrl-b` printed `^B`**: the keys were pressed together. Press Ctrl-b, release, then `c`; or open a second web terminal.
- **The model answered the wrong "KV cache".** "Explain the KV cache in two sentences" got an answer about database key-value caches. An ambiguous prompt; an 8B model picks the common meaning.
- **A cropped screenshot misled me (Claude):** I read "28270 MiB" as "8270 MiB" because the left edge was cut off. The full `nvidia-smi` showed the expected ≈ 90%.

**What I learned:**
- **Decode really is memory-bound.** At batch 1 the GPU reaches 94% of the speed you'd get if it did nothing but read the 16 GB of weights each step.
- **My memory model works.** Weights + KV pool + ≈ 2 GiB working memory explains the startup numbers to within a few percent.
- **vLLM grabs its memory at startup.** ≈ 90% of the GPU is in use with zero requests; the KV pool is reserved up front, and `vllm:kv_cache_usage_perc` (0.0 at idle) shows how full it is.
- **`--max-model-len` is a per-request limit, not an expectation.** The "11.62×" is the worst case; shorter requests fit many more.
- **Things vLLM 0.35 decided by itself** (from `vllm:cache_config_info` on `/metrics`):
  - **block size 64**, not the 16 from the 2023 blog: chosen automatically for this GPU and attention backend. A request now wastes up to 63 slots (≈ 8 MiB) in its last block instead of 15.
  - **prefix caching is on by default** (`enable_prefix_caching="True"`), relevant for week 4.
  - **sampling defaults come from the model** (`temperature 0.6, top_p 0.9` from `generation_config.json`), so benchmarks should set them explicitly.
- **RunPod:** GPU availability changes by data center and hour; a network volume ties you to one data center, so pick one with several usable GPUs. RunPod's port-8000 URL is public, so `--api-key` is required.

**Open questions → test in lab:**
- [ ] Why did vLLM pick block size 64 here? Which attention backend did it choose (look for the backend line in the startup log)?
- [ ] Week 3: watch `vllm:kv_cache_usage_perc` on the dashboard while sending many requests.
- [ ] Week 5: batch-1 speed is 94% of the ceiling; how does tokens/s per user fall as concurrency grows?

---

## Wed · read · vLLM V1 architecture

- [ ] Done · date:

vLLM Office Hours 22, Intro to vLLM V1, covering the V1 scheduler, memory manager, model runner and API server. Read the V1 blog as the written version.

- video: [vLLM Office Hours 22: Intro to vLLM V1](https://www.youtube.com/watch?v=jmzIvQZCLZM) · vLLM official · Michael Goin, Red Hat
- text: [vLLM V1 architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html) · vLLM blog

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Thu · read · Inside vLLM, scheduler and block manager

- [ ] Done · date:

Read Inside vLLM: Anatomy of a High-Throughput Inference System, scheduler and block manager sections only.

- text: [Inside vLLM: Anatomy of a High-Throughput System](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html) · vLLM blog

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Fri · build · Follow the block table code path

- [ ] Done · date:

Follow the block table code path in the repo. Write three sentences on how a request's blocks get looked up. If you cannot, read it again rather than moving on.

- tool: [vllm-project/vllm](https://github.com/vllm-project/vllm) · GitHub

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

Re-read the V1 blog's scheduler section against the code you read on Friday, and note where the blog simplifies.

- text: [vLLM V1 architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html) · vLLM blog

**Notes:**

---

## Week 2 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
