# Week 2: vLLM: deploy it, then read its internals

**Focus.** Stand the service up, then go into the block manager and scheduler until the paging design is obvious from the code.

**Deliverable.** An OpenAI-compatible endpoint serving a 7-8B model, plus your own notes explaining PagedAttention and the V1 scheduler from source.

- [ ] Deliverable done

---

## Mon · read, skim · PagedAttention announcement and paper

- [ ] Done · date:

Read the PagedAttention announcement for the mechanism: prior systems waste 60 to 80 percent of KV memory on fragmentation and over-reservation, fixed-size blocks cut waste under 4 percent. Then skim the paper's block-table section.

- text: [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) · vLLM blog
- paper: [Efficient Memory Management for LLM Serving](https://arxiv.org/abs/2309.06180) · Kwon, Li, Zhuang, Sheng et al · SOSP 2023

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · build · Serve a 7-8B model behind vLLM

- [ ] Done · date:

Serve Llama-3.1-8B-Instruct or Qwen2.5-7B behind vLLM's OpenAI-compatible server. Save the launch command, you reuse it for ten weeks.

- docs: [Modal vLLM example](https://modal.com/docs/examples/vllm_inference) · Modal docs
- tool: [RunPod](https://www.runpod.io) · GPU rental

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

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
