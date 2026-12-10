# Week 8: Disaggregated serving and Kubernetes

**Focus.** The prefill and decode asymmetry from week 1 becomes an architecture, then the operations layer that runs it.

**Deliverable.** Your service on Kubernetes with autoscaling driven by queue depth rather than CPU.

- [ ] Deliverable done

---

## Mon · read · DistServe talk and paper

- [ ] Done · date:

The DistServe talk from OSDI 2024, presented by the first author. Short enough for one session. It reports serving 7.4x more requests or holding 12.6x tighter SLOs.

- video: [OSDI 24: DistServe](https://www.youtube.com/watch?v=WwJvecXOeUA) · USENIX · Yinmin Zhong, Peking University
- paper: [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · USENIX OSDI 2024

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · read · Splitwise and vLLM disaggregated prefilling

- [ ] Done · date:

Splitwise, where an H100-for-prefill and power-capped-A100-for-decode split gave 1.4x throughput at 20 percent lower cost, then vLLM's disaggregated prefilling docs.

- paper: [Splitwise](https://arxiv.org/abs/2311.18677) · Patel et al · Microsoft · ISCA 2024
- docs: [Disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/) · vLLM docs

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Wed · read · Mooncake and SGLang PD disaggregation

- [ ] Done · date:

Mooncake, the KV-cache-centric design running in production at Kimi, then the SGLang PD-disaggregation docs. Compare how each engine splits the phases.

- paper: [Mooncake](https://arxiv.org/abs/2407.00079) · Qin et al · Moonshot AI · FAST 2025
- docs: [SGLang PD disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation) · SGLang docs

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Thu · build · Deploy with the production stack

- [ ] Done · date:

Deploy with the vLLM production stack Helm charts, on a managed cluster or kind for the control-plane parts.

- tool: [vllm-project/production-stack](https://github.com/vllm-project/production-stack) · GitHub

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Fri · build · Autoscale on queue depth, not CPU

- [ ] Done · date:

Scale on the num_requests_waiting custom metric instead of CPU. CPU-based autoscaling on a GPU service is the mistake this session prevents.

- text: [KServe autoscaling for vLLM with KEDA](https://developers.redhat.com/articles/2025/09/23/how-set-kserve-autoscaling-vllm-keda) · Red Hat Developer
- docs: [llm-d](https://llm-d.ai) · Kubernetes-native distributed inference

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

Place the rest of the ecosystem on the map without adopting any of it.

- text: [Disaggregated Inference at Scale with PyTorch and vLLM](https://pytorch.org/blog/disaggregated-inference-at-scale-with-pytorch-vllm/) · PyTorch Foundation
- tool: [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) · GitHub

**Notes:**

---

## Week 8 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
