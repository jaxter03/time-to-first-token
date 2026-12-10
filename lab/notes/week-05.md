# Week 5: Load testing to 1000 concurrent

**Focus.** Build the reproducible harness and learn what makes a benchmark defensible before you have anything to defend.

**Deliverable.** A scripted concurrency sweep past 1000 concurrent requests with p50, p95 and p99 output, cross-checked by two independent tools.

- [ ] Deliverable done

---

## Mon · read · GuideLLM intro and install

- [ ] Done · date:

Read the GuideLLM introduction and install it. It sweeps from a synchronous baseline up to saturation rather than testing one arbitrary load level.

- text: [GuideLLM: Evaluate LLM deployments](https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference) · Red Hat Developer
- tool: [vllm-project/guidellm](https://github.com/vllm-project/guidellm) · GitHub

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · build · First GuideLLM sweep

- [ ] Done · date:

Run a GuideLLM sweep with fixed input and output token lengths. Fixed lengths determine KV cache size and therefore the entire result.

- tool: [GuideLLM](https://github.com/vllm-project/guidellm) · GitHub

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Wed · build · vllm bench serve cross-check

- [ ] Done · date:

Run vllm bench serve on the same workload as an independent cross-check. Two tools disagreeing is information, not a problem.

- docs: [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) · vLLM docs

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Thu · build · genai-perf concurrency sweep

- [ ] Done · date:

Run a genai-perf concurrency sweep at 1, 2, 4 up to 128 and find where throughput saturates while latency degrades. That knee is the only interesting point on the curve.

- tool: [genai-perf](https://github.com/triton-inference-server/perf_analyzer) · NVIDIA Triton
- text: [LLM Inference Benchmarking Guide](https://developer.nvidia.com/blog/llm-inference-benchmarking-guide-nvidia-genai-perf-and-nim/) · NVIDIA · Elias Bermudez

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Fri · build · Push past 1000 concurrent

- [ ] Done · date:

Rent an H100 for this session only. Push past 1000 concurrent, watching KV cache utilization and num_requests_waiting for preemption.

- text: [Practical strategies for vLLM performance tuning](https://developers.redhat.com/articles/2026/03/03/practical-strategies-vllm-performance-tuning) · Red Hat Developer

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

Write the methodology checklist into your benchmark repo as a file. It is the section further down this page.



**Notes:**

---

## Week 5 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
