# Week 7: Speculative decoding and KV eviction

**Focus.** Two knobs where the concept is widely known but the implementation detail is not.

**Deliverable.** A speculative decoding variant and a long-context eviction configuration, both benchmarked, including negative results.

- [ ] Deliverable done

---

## Mon · read, skim · Speculative decoding docs and benchmark post

- [ ] Done · date:

Read the docs for the method-selection table, then the vLLM benchmark post: up to 2.8x at QPS 1, but 1.4 to 1.8x slowdown at high QPS. The crossover is the finding, not the speedup.

- docs: [Speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/) · vLLM docs
- text: [How Speculative Decoding Boosts vLLM Performance](https://blog.vllm.ai/2024/10/17/spec-decode.html) · vLLM blog

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · read · GPU MODE Lecture 22, first half

- [ ] Done · date:

GPU MODE lecture 22, first half: proposers, scorers, verifiers and the draft model worker. Taught by the original author of vLLM's implementation, which is why it is worth the time despite a familiar topic.

- video: [Lecture 22: Hacker's Guide to Speculative Decoding in vLLM](https://www.youtube.com/watch?v=9wNAgpX6z_4) · GPU MODE · Cade Daniel, Anyscale
- paper: [EAGLE](https://arxiv.org/abs/2401.15077) · the draft-model method vLLM implements

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Wed · build · Benchmark speculative decoding at low and high QPS

- [ ] Done · date:

Enable speculative decoding and benchmark inter-token latency at both low and high QPS. Finding your own crossover point is the session.

- docs: [Speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/) · vLLM docs

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Thu · read · StreamingLLM

- [ ] Done · date:

Long context and KV eviction. StreamingLLM reports up to 22.2x speedup over sliding-window recomputation and stays stable past 4M tokens.

- paper: [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) · Guangxuan Xiao et al · ICLR 2024
- video: [StreamingLLM and DuoAttention](https://www.csail.mit.edu/event/scale-ml-guangxuan-xiao-streamingllm-and-duoattention-efficient-and-effective-long-sequence) · MIT CSAIL · Guangxuan Xiao

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Fri · build · Long-context eviction, measure memory and TTFT

- [ ] Done · date:

Configure a long-context workload and an eviction strategy, then measure the effect on memory and TTFT. Long context is where eviction stops being theoretical.



**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

Finish GPU MODE lecture 22, the vLLM integration and benchmarks half, then skim the speculators library.

- video: [GPU MODE Lecture 22, second half](https://www.youtube.com/watch?v=9wNAgpX6z_4) · Cade Daniel, Anyscale
- tool: [vllm-project/speculators](https://github.com/vllm-project/speculators) · GitHub

**Notes:**

---

## Week 7 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
