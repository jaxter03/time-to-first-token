# Week 1: The mental model

**Focus.** Install the one model everything else hangs on. Roofline, arithmetic intensity, and why decode waits on memory while prefill waits on compute.

**Deliverable.** A hand-derived arithmetic intensity figure for the model you will serve, and the ability to say which phase is bandwidth-bound and why.

- [ ] Deliverable done

---

## Mon · read · Making Deep Learning Go Brrrr, first half

- [ ] Done · date:

Read Making Deep Learning Go Brrrr From First Principles, first half through the compute versus memory-bandwidth versus overhead regimes. The factory analogy is the model you keep for ten weeks.

- text: [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) · Horace He

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · read · Making Deep Learning Go Brrrr, second half

- [ ] Done · date:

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
