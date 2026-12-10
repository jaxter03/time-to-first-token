# Week 4: SGLang, RadixAttention and batching internals

**Focus.** The contrast that teaches the design space: fixed-block paging versus tree-structured prefix reuse.

**Deliverable.** An SGLang variant of the same service, and a first prefix-reuse comparison against vLLM.

- [ ] Deliverable done

---

## Mon · read · RadixAttention

- [ ] Done · date:

Read the RadixAttention post. It reports up to 5x higher throughput on prefix-heavy workloads with no noticeable overhead when there are no cache hits, which tells you which workloads it wins on.

- text: [RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/) · LMSYS

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · build · Deploy SGLang with the same model

- [ ] Done · date:

Deploy SGLang with the same model as week 2. Same hardware, same prompt, so the engine is the only variable left.

- docs: [SGLang documentation](https://docs.sglang.io) · SGLang

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Wed · read · SGLang talk and paper

- [ ] Done · date:

Watch the SGLang project lead explain RadixAttention, cache-aware routing and the zero-overhead scheduler. Pair with the NeurIPS paper.

- video: [Efficient LLM Inference with SGLang](https://www.youtube.com/watch?v=Ny4xxErgFgQ) · Lianmin Zheng · SGLang lead
- paper: [SGLang](https://arxiv.org/abs/2312.07104) · Zheng, Yin, Xie et al · NeurIPS 2024

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Thu · read, skim · Continuous batching and Orca

- [ ] Done · date:

Read the Anyscale continuous batching post, then the Orca paper it is built on. Focus on iteration-level scheduling and the heavy-tailed length assumption that makes the numbers real.

- text: [Continuous batching](https://www.anyscale.com/blog/continuous-batching-llm-inference) · Anyscale
- paper: [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · Yu et al · OSDI 2022

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Fri · read · Sarathi-Serve, chunked prefill

- [ ] Done · date:

Read Sarathi-Serve on chunked prefill and stall-free scheduling. This is why chunked prefill became the default in both engines.

- paper: [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · Agrawal et al · OSDI 2024
- paper: [SARATHI](https://arxiv.org/abs/2308.16369) · the original chunked prefill paper

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Buffer · optional

- [ ] Done · date:

Read the SGLang v0.4 scheduler post, then run a shared-system-prompt workload against both engines and watch the TTFT gap. This is your first real measurement.

- text: [SGLang v0.4 zero-overhead scheduler](https://lmsys.org/blog/2024-12-04-sglang-v0-4/) · LMSYS

**Notes:**

---

## Week 4 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
