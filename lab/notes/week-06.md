# Week 6: Quantization tradeoffs

**Focus.** The first tuning knob, and the first week your harness earns its keep.

**Deliverable.** FP8 and INT4 or AWQ variants benchmarked against the FP16 baseline on both throughput and a quality proxy.

- [ ] Deliverable done

---

## Mon · read · MIT 6.5940 Lecture 5, first half

- [ ] Done · date:

MIT 6.5940 lecture 5, Quantization Part I, first half.

- video: [EfficientML.ai Lecture 5: Quantization Part I](https://www.youtube.com/watch?v=TSc_BibWRhM) · MIT HAN Lab · Prof. Song Han
- text: [MIT 6.5940 course page and slides](https://hanlab.mit.edu/courses/2024-fall-65940) · MIT HAN Lab

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Tue · read · Lecture 5 and 6, AWQ, GPTQ, SmoothQuant

- [ ] Done · date:

Finish lecture 5, start lecture 6 for AWQ, GPTQ and SmoothQuant depth. SmoothQuant and AWQ came out of this lab, so this is the authors teaching their own work.

- video: [EfficientML.ai Lectures 5 and 6](https://www.youtube.com/watch?v=TSc_BibWRhM) · MIT HAN Lab · Song Han

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Wed · read, skim · Quantization survey, map methods to engines

- [ ] Done · date:

Read the quantization section of Lilian Weng's survey, then write down which method each engine you run actually implements. That decides what you can ship.

- text: [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) · Lilian Weng
- docs: [Hugging Face quantization docs](https://huggingface.co/docs/transformers/main/en/quantization/overview) · practitioner reference

**In my words:**

**Where it sits on the roofline:**

**Surprised me / I'd push back on:**

**Open questions → test in lab:**

---

## Thu · build · Serve AWQ or GPTQ and FP8 variants

- [ ] Done · date:

Serve an AWQ or GPTQ checkpoint and an FP8 variant. Capture throughput and memory under the same sweep you used in week 5.

- docs: [vLLM quantization](https://docs.vllm.ai/en/latest/features/quantization/) · vLLM docs

**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Fri · build · Quality proxy across FP16, FP8, INT4

- [ ] Done · date:

Run a fixed eval set or perplexity proxy across FP16, FP8 and INT4. This table is the deliverable, not the speedup number.



**What I ran:** (command or script path)

**Numbers:** (link to results/…)

**What broke:**

**What I learned:**

---

## Buffer · optional

- [ ] Done · date:

Watch Tim Dettmers, author of LLM.int8() and QLoRA, on outlier features and 4-bit NormalFloat, then the LLM Compressor session for the checkpoint workflow.

- video: [QLoRA: Efficient Finetuning of Quantized LLMs](https://www.youtube.com/watch?v=fQirE9N5q_Y) · Applied ML Days · Tim Dettmers
- video: [vLLM Office Hours 31: LLM Compressor](https://www.youtube.com/watch?v=WVenRmF4dPY) · vLLM official

**Notes:**

---

## Week 6 retro

**What I can now explain that I couldn't on Monday:**

**Carry forward to next week:**
