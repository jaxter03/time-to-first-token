# Week 9: Unit economics and the router

**Focus.** Turn cost reading into code. This is where the roadmap stops being about latency and starts being about margin.

**Deliverable.** A router that picks a backend by cost, latency and quality, plus per-request token budgeting with cost on the dashboard.

- [ ] Deliverable done

---

## Mon · read · Inference economics from first principles

- [ ] Done · date:

LLM Inference Economics from First Principles: GPU-hour-to-token math, and why utilization rather than price per hour drives cost.

- text: [LLM Inference Economics from First Principles](https://www.tensoreconomics.com/p/llm-inference-economics-from-first) · Tensor Economics

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · build · Re-derive cost per million tokens on your own GPU

- [ ] Done · date:

Take the formula, hourly rate divided by peak tokens per second times seconds times utilization, and re-derive cost per million tokens for your own GPU using your week 5 throughput. Your numbers, not theirs.

- text: [Token Economics Across Traffic Profiles](https://www.digitalocean.com/community/tutorials/llm-inference-cost) · DigitalOcean · worked formula
- text: [LLM Engineer's Almanac](https://modal.com/llm-almanac/workloads) · Modal

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Wed · read · Character.AI inference posts

- [ ] Done · date:

Optimizing AI Inference at Character.AI. A 33x serving cost reduction via int8 on weights, activations and KV cache plus multi-query attention and cross-layer KV sharing. Every lever is one you studied in weeks 6 and 7.

- text: [Optimizing AI Inference at Character.AI](https://blog.character.ai/optimizing-ai-inference-at-character-ai-2/) · Character.AI engineering

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Thu · build · Build the router

- [ ] Done · date:

Build the router: a thin service that picks cheap-small or expensive-large under a cost, latency and quality policy, logging the chosen path and its cost to Prometheus.



**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Fri · build · Token budgeting middleware

- [ ] Done · date:

Add token-budgeting middleware that caps and accounts tokens per request. Put per-request cost on the dashboard next to latency. Cost and latency on one screen is the point of the week.



**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

Read the NVIDIA optimization survey as a consolidation pass over weeks 1 through 9.

- text: [Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) · NVIDIA

**Notes:**

---

## Week 9 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
