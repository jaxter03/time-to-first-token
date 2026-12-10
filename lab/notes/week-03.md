# Week 3: Measurement infrastructure

**Focus.** Build the lens before the optimizations. Everything after this week is only legible because of this week.

**Deliverable.** A live Grafana dashboard showing TTFT, inter-token latency, throughput and queue depth on your own service.

- [ ] Deliverable done

---

## Mon · read · vLLM metrics design doc

- [ ] Done · date:

Read the vLLM metrics design doc. Learn what num_requests_running, num_requests_waiting and the latency histograms actually measure.

- docs: [vLLM V1 metrics design](https://docs.vllm.ai/en/latest/design/v1/metrics/) · vLLM docs

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · build · Stand up Prometheus and Grafana

- [ ] Done · date:

Stand up the Prometheus and Grafana Docker Compose stack against your running service.

- docs: [Prometheus and Grafana example](https://docs.vllm.ai/en/latest/examples/online_serving/prometheus_grafana/) · vLLM docs

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Wed · build · Import the dashboard, confirm live panels

- [ ] Done · date:

Import the dashboard JSON and confirm live panels move under a trickle of load. Fix the scrape config now, not in week 5 under 1000 concurrent requests.

- docs: [Same example, dashboard JSON](https://docs.vllm.ai/en/latest/examples/online_serving/prometheus_grafana/) · vLLM docs

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Thu · read · Map every metric to a panel

- [ ] Done · date:

Read the Databricks and NVIDIA pieces, then map every metric they define to a panel. Panels without a definition get deleted.

- text: [LLM Inference Performance Engineering](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) · Databricks
- text: [LLM Inference Benchmarking: Fundamental Concepts](https://developer.nvidia.com/blog/llm-inference-benchmarking-fundamental-concepts/) · NVIDIA Developer

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Fri · read · Modal benchmarking methodology

- [ ] Done · date:

Read the Modal benchmarking methodology: why you sweep request rate rather than pick one, and why the saturation point gets discarded.

- text: [How to Benchmark LLM Engines](https://modal.com/llm-almanac/how-to-benchmark) · Modal

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Buffer · optional

- [ ] Done · date:

Optional video. The production stack deep dive covers observability panels in a deployed setting.

- video: [vLLM Office Hours 21: Production Stack Deep Dive](https://www.youtube.com/watch?v=0ZVu0A4wWQg) · vLLM official

**Notes:**

---

## Week 3 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
