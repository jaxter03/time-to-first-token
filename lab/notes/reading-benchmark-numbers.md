# Reading benchmark numbers: vLLM vs SGLang on one GPU

Weeks 4–5. Load tests run on 2026-12-17 and 2026-12-18.
Reuse this file whenever a benchmark table feels like a wall of numbers.

**The short version.** On one RTX PRO 4500 serving Llama-3.1-8B, with 546-token
prompts and 256-token answers:

- Both engines handle about **6 requests per second** with the first token in
  about 0.15 s. At **7 per second** a queue starts growing and never stops.
- Below that limit the two engines are **practically the same**.
- When overloaded, **SGLang finishes about 10% more work**, because vLLM fills
  memory too eagerly and has to redo some requests.
- Every number in the tables can be **predicted from a few physical facts**:
  memory speed, model size, KV cache size and prompt-processing speed.

---

## 1. The picture to keep in your head

The GPU is a **bus**. Each trip is one decode step, and **everyone on board gets one token per trip**.

| Bus word | Real thing | Our numbers |
|---|---|---|
| a trip | one decode step | 19 ms nearly empty, about 55 ms busy |
| a passenger | a request being answered | 1 to 120 at a time |
| waiting at the stop | queueing before work starts | 0 normally, many seconds when overloaded |
| getting on | **prefill**: reading the whole prompt in one go | about 67 ms for 546 tokens |
| riding | **decode**: one token per trip, 256 trips | |
| the bus's top speed | the most tokens per second it can deliver | about 1,500–1,600 tokens/s |

**Every number in the tables answers one of three questions:**

1. **How long until my answer starts?** TTFT
2. **How fast does it come once it starts?** ITL (and TPOT)
3. **How much does the whole server deliver?** requests/s, tokens/s, concurrency

A busy bus is **slower for each passenger** but **carries far more in total**.
Both are true at once. Most confusion comes from mixing these two views.

---

## 2. The setup, and why each choice

The goal: change **one thing at a time**, so every difference has one cause.

### The servers

| | vLLM | SGLang | Why |
|---|---|---|---|
| Version | 0.35.0 | 1.0.0 | pinned, so a rerun gives the same engine |
| Model | Llama-3.1-8B-Instruct, bf16 | same | same as week 2 |
| GPU | RTX PRO 4500 Blackwell, 32 GB | same | same pod type |
| Memory setting | `--gpu-memory-utilization 0.90` | `--mem-fraction-static 0.85` | each engine's own way to size the KV cache |
| KV cache | **95,232 tokens** | **92,704 tokens** | within 3%, so the comparison is fair |
| Max context | 8,192 tokens | 8,192 tokens | same limit |
| Prefix cache | on | on (radix tree, per token) | defaults |
| Scheduling | first come, first served | first come, first served | defaults |

The two memory settings mean different things (vLLM's covers everything; SGLang's
covers only weights and KV cache), which is why 0.90 and 0.85 give similar results.

### The workload

| Setting | Value | Why |
|---|---|---|
| Prompt | 512 random tokens **+ 34 from the chat template = 546** | every request costs the same |
| Answer | exactly **256** tokens (end-of-text ignored) | every request rides the same number of trips |
| KV memory per request at the end | 546 + 256 = **802 tokens** | lets us predict how many fit |
| Streaming | on | needed to measure TTFT and ITL |
| Random prompts | yes | prefix cache hit rate was **0%** in every run, so no caching tricks |

**Why fixed lengths matter.** If answers varied from 10 to 2,000 tokens, a slow
result could mean "slow server" or "unlucky with long answers". Fixed lengths remove
the luck. The cost: real traffic isn't fixed, so this is a **clean lab measurement,
not a forecast for production**.

### The tests

| Test | Tool | What it does | What it answers |
|---|---|---|---|
| Sweep | GuideLLM 0.9.0 | 1 at a time, then 512 at once, then 8 steady rates in between, 60 s each | the overall shape |
| Fixed rates | GuideLLM | steady 2, 4, 6, 7 and 8 requests/s, 2 minutes each, both engines | where the limit is |
| Cross-check | `vllm bench serve` | 4 requests/s, **random** arrival times | do two tools agree? |
| Shared prompt | small script | same 5,260-token system prompt, then new ones | how much prefix caching saves |

In a sweep, the 8 steady rates are spaced evenly between the first two results.
SGLang's went from 0.2 to 6.0 in steps of 0.725, which is where odd numbers like
0.92 and 5.28 come from. vLLM's own sweep chose 0.74 to 4.48.

---

## 3. What each number means

| Name in the table | Meaning | Bus picture | Unit |
|---|---|---|---|
| **TTFT** | time from sending the request to the first token | waiting at the stop + boarding | ms |
| **TTFOT** | time to first *output* token; equals TTFT unless the model "thinks" first | | ms |
| **ITL** | time between tokens (in GuideLLM: each request's average gap) | how long one trip takes | ms |
| **TPOT** | request time ÷ output tokens; slightly above ITL because it includes the wait | | ms |
| **Request latency** | from sending to the last token | waiting + the whole ride | s |
| **Concurrency** | requests in progress at once, **including those still queued** | people on board + at the stop | requests |
| **Requests per sec** | requests *completed* per second | people dropped off per second | req/s |
| **Output tokens per sec** | tokens produced per second by the whole server | | tokens/s |
| **Input tokens per sec** | prompt tokens read per second | | tokens/s |

### Median, p95, mean, and the ± sign

- **Median (p50):** the middle request. Use it for "typical".
- **p95 / p99:** 95% / 99% of requests were better than this. Use it for "the bad but normal case".
- **Mean:** the average. **One very slow request can drag it up.** In the first
  3-request check, TTFTs of 35, 36.5 and 146 ms gave a mean of 72.5 but a median of 36.5.
- **72.5 ± 158.0:** the mean with its uncertainty. A ± bigger than the value means
  "too few samples to trust this mean".
- **\*** next to a value: too few requests to estimate that uncertainty.

---

## 4. Where the numbers come from: the physics

Most numbers in the tables follow from four facts about the hardware and the model.

### 4.1 One passenger: the 19 ms floor

To make **one** token, the GPU must read **all the weights** from memory:

```
weights: 8 billion parameters × 2 bytes (bf16) ≈ 15 GiB ≈ 16.1 GB
memory speed: about 896 GB/s (the figure we assumed in week 2; check the spec sheet)

fastest possible trip = 16.1 GB ÷ 896 GB/s ≈ 18 ms  →  at most about 55.6 tokens/s
measured:               19 ms                        →  52 tokens/s (94% of the limit)
```

Both engines hit the same floor (19.0 and 19.2 ms). With one user, **memory speed sets
the limit, not the engine**. That's why week 4's one-user test was a tie.

### 4.2 Each passenger's luggage: the KV cache

Every token a request has seen leaves its keys and values in GPU memory:

```
per token = 2 (key and value) × 32 layers × 8 KV heads × 128 numbers × 2 bytes
          = 131,072 bytes = 128 KiB

per request at the end = 802 tokens × 128 KiB ≈ 100 MiB
```

Checked against SGLang's log: 92,704 tokens × 64 KiB of keys = **5.66 GiB**, exactly
the "K size" it printed.

**How many passengers fit:** 92,704 ÷ 802 ≈ **115**. SGLang's log showed a peak of
**120** running at once. The prediction holds.

### 4.3 Getting on is fast: prefill is compute work

From the shared-prompt test, reading a 5,262-token prompt took about **645 ms**:

```
prefill speed ≈ 5,262 tokens ÷ 0.645 s ≈ 8,160 tokens per second
a 546-token prompt ≈ 546 ÷ 8,160 ≈ 67 ms
```

That matches the one-at-a-time TTFT (74–81 ms, the rest is network and scheduling).
Two different tests agree, which is a good sign.

**Why prefill is about 150× faster per token than decode (8,160 vs 52 tokens/s):**
prefill reads the weights **once** and uses them for all 5,262 tokens together.
Decode reads them once **per token**. Prefill is limited by arithmetic, decode by memory.

### 4.4 Why batching works

The work per weight read is the key ratio (**arithmetic intensity**):

```
each token needs about 2 operations per parameter, and each parameter is 2 bytes
batch of B passengers: B tokens per weight read  →  about B operations per byte
```

With 1 passenger, the GPU does about 1 operation per byte read and its arithmetic
units mostly sit idle. With 50 passengers, it does about 50 per byte, using the same
weight read 50 times. That's why total output can grow **26×** while each trip gets
only about 3× slower.

---

## 5. How the numbers connect

```
arrival rate ──► requests on board ──► trip time (ITL) ──► tokens per second
  (you choose)     (Little's law)       (more riders,        (riders ÷ trip time)
                         ▲               slower trip)
                         │                     │
                         └── request latency ◄─┘
                             = TTFT + 255 × ITL
```

There's a **loop**: more people on board → slower trips → each person rides longer →
even more people on board. Below the limit the loop settles. Above it, it doesn't (section 7).

### The four rules

| # | Rule | Formula |
|---|---|---|
| 1 | Total time = waiting + riding | latency ≈ TTFT + (output tokens − 1) × ITL |
| 2 | Little's law | on board ≈ arrival rate × latency |
| 3 | Bus delivery | tokens/s ≈ on board ÷ ITL |
| 4 | Keeping up | if the server keeps up, tokens/s = arrival rate × 256 |

Little's law only holds once the system is **steady**, not while it fills up or empties.

### One row, four ways: SGLang at 4 requests/s

| Step | Arithmetic | Prediction | Measured |
|---|---|---|---|
| Rule 1 | 0.111 s + 255 × 0.0335 s | **8.7 s** | 8.7 s |
| Rule 2 | 4 × 8.7 s | **35** on board | 33 |
| Rule 3 | 35 ÷ 0.0335 s | **about 1,040** tokens/s | 988 |
| Rule 4 | 4 × 256 | **1,024** tokens/s | 988 |

All within about 5%: the four numbers are **one fact seen four ways**. The small gap is
the start and end of the run, when the server is filling up or emptying. **If a
benchmark breaks these rules badly, distrust the benchmark.**

---

## 6. The story: from one user to overload (SGLang sweep)

### Chapter 1: one passenger

19 ms per trip, 52 tokens/s (section 4.1). Fast, but the bus is nearly empty: the
whole 15 GiB weight read produces one token.

### Chapter 2: filling the bus

![Total vs per-user speed](img/week-05/tue/03-tradeoff-total-vs-per-user.png)

| Load | On board (mean) | Total output | Each user sees | TTFT p50 | ITL p50 |
|---|---|---|---|---|---|
| 1 at a time | 1 | 52 tokens/s | 53 tokens/s | 81 ms | 19.0 ms |
| 0.92 req/s | 5 | 228 | 47 | 111 ms | 21.5 ms |
| 2.38 req/s | 15 | 576 | 39 | 113 ms | 25.7 ms |
| 3.83 req/s | 29 | 913 | 31 | 115 ms | 32.1 ms |
| 4.55 req/s | 40 | 1,073 | 27 | 119 ms | 37.3 ms |
| 5.28 req/s | 60 | 1,206 | 20 | 124 ms | 50.2 ms |
| 6.00 req/s | 77 | 1,332 | 17 | 124 ms | 58.2 ms |

**This is the central trade-off of serving.** From 1 to 77 passengers, total output
grew **26×** while each user's speed fell about **3×**.

### Chapter 3: why trips get slower

![ITL vs concurrency](img/week-05/tue/04-itl-vs-concurrency.png)

Two costs add up, and both can be estimated:

1. **More luggage to read.** Every trip reads every passenger's KV cache as well as the
   weights. On average a passenger has about 674 tokens of context (546 prompt + half
   of 256). At 77 passengers that's 77 × 674 × 128 KiB ≈ **6.3 GiB** on top of 15 GiB
   of weights, so a pure decode trip takes about 1.42 × 19 ms ≈ **27 ms**.
2. **Boarding takes GPU time.** Every new request needs about 67 ms of prefill.
   At 6 arrivals per second, that's 6 × 67 ms ≈ **0.4 s of every second**. Decoding gets
   only the remaining 60%, so tokens come further apart:

```
ITL ≈ pure decode trip ÷ (1 − share of time spent on prefill)
```

Checked against all six fixed-rate runs:

| Run | On board | Pure trip | Prefill share | Predicted ITL | Measured |
|---|---|---|---|---|---|
| vLLM, 2 req/s | 12 | 20.2 ms | 13% | 23.4 ms | 23.6 ms |
| SGLang, 2 req/s | 12 | 20.3 ms | 13% | 23.4 ms | 24.4 ms |
| vLLM, 4 req/s | 30 | 22.1 ms | 27% | 30.2 ms | 29.8 ms |
| SGLang, 4 req/s | 33 | 22.5 ms | 27% | 30.7 ms | 33.5 ms |
| vLLM, 6 req/s | 74 | 26.7 ms | 40% | 44.7 ms | 52.0 ms |
| SGLang, 6 req/s | 80 | 27.3 ms | 40% | 45.6 ms | 55.7 ms |

The model is within 1–10% up to 4 req/s, and **15–20% low at 6 req/s**. At large
batches, things it ignores start to matter: attention arithmetic growing with context,
and scheduling overhead. So the rise in ITL is mostly **memory traffic plus prefill
work**, and the engine's design is a smaller effect.

**A correction to an earlier guess:** I said SGLang's higher ITL came from not mixing
prefill into decode steps. The arithmetic shows **both engines spend the same GPU time
on prefill**. Mixing only changes how the delay is spread: a few long pauses
(SGLang's default) or many small ones (vLLM). The averages barely differ.

### Chapter 4: waiting at the stop

![TTFT by stage](img/week-05/tue/05-ttft-by-stage.png)

Up to 6 req/s, TTFT stays at **110–124 ms**: there's always room, so you board almost
at once. It's a bit above the 81 ms one-at-a-time value, probably because you arrive
while a trip is under way and wait for it to finish.

### Chapter 5: overload (512 at once)

GuideLLM keeps 512 requests in flight. The bus holds at most 120, and about **89 on
average** (Rule 3: 1,808 tokens/s × 0.049 s), so **hundreds wait at the stop**.

| | 6.00 req/s | 512 at once |
|---|---|---|
| TTFT p50 | 124 ms | **19.7 s** |
| TTFT p95 | 143 ms | **38.0 s** |
| ITL p50 | 58 ms | 49 ms |
| Total output | 1,332 tokens/s | **1,808 tokens/s** |

The server produced its **most** tokens when users had the **worst** experience.
The trips were fine; the queue was the problem. **Never judge a server by throughput alone.**

---

## 7. The knee: where the server stops keeping up

### Fixed rates on both engines

![TTFT knee](img/week-05/tue/07-ttft-knee-both-engines.png)

| Sent/s | Engine | Started/s | Output tokens/s | TTFT p50 | TTFT p95 | ITL p50 |
|---|---|---|---|---|---|---|
| 2 | vLLM | 2.00 | 500 | 109 ms | 118 ms | 23.6 ms |
| 2 | SGLang | 2.00 | 499 | 106 ms | 116 ms | 24.4 ms |
| 4 | vLLM | 4.00 | 992 | 118 ms | 128 ms | 29.8 ms |
| 4 | SGLang | 4.00 | 988 | 111 ms | 122 ms | 33.5 ms |
| 6 | vLLM | 6.00 | 1,450 | 149 ms | 165 ms | 52.0 ms |
| 6 | SGLang | 6.00 | 1,445 | 122 ms | 137 ms | 55.7 ms |
| 7 | vLLM | **6.32** | 1,458 | **3.0 s** | 9.0 s | 85.8 ms |
| 7 | SGLang | **6.77** | **1,609** | **1.2 s** | 2.9 s | 69.5 ms |
| 8 | vLLM | 6.07 | 1,499 | 5.5 s | 17.0 s | 86.4 ms |
| 8 | SGLang | 6.85 | **1,619** | 5.9 s | 14.1 s | 69.5 ms |

"Started/s" is input tokens/s ÷ 546: how fast the engine really took in new work.

### Why there's a knee

The bus has a top speed of about 1,500–1,600 tokens/s, and each request needs 256 tokens:

```
most requests per second ≈ top tokens/s ÷ tokens per request
                         ≈ 1,600 ÷ 256 ≈ 6.3
```

- **Below the limit**, the loop from section 5 settles. TTFT stays around 0.1 s.
- **Above it**, more people arrive each second than the server can start.
  The queue grows **every second**, without end.

### Past the knee, TTFT depends on how long you test

![Queue growth](img/week-05/tue/08-queue-growth-over-time.png)

Median TTFT for requests sent in each 30 s slice of the 2-minute runs:

| | 0–30 s | 30–60 s | 60–90 s | 90–120 s |
|---|---|---|---|---|
| both engines, 6 req/s | 0.12–0.15 s | 0.12–0.15 s | 0.13–0.15 s | 0.13–0.15 s |
| SGLang, 7 req/s | 0.12 s | 0.93 s | 2.16 s | 3.42 s |
| vLLM, 7 req/s | 0.16 s | 3.09 s | 7.50 s | 11.82 s |

The wait grows by a steady amount each second:

```
extra wait per second ≈ (arriving − starting) ÷ starting
vLLM:   (7 − 6.32) ÷ 6.32 ≈ 0.11 s per second     measured ≈ 0.13
SGLang: (7 − 6.77) ÷ 6.77 ≈ 0.03 s per second     measured ≈ 0.04
```

**So a single TTFT number past the knee is meaningless**: run for 10 minutes instead of
2 and it would be 5× bigger. Past the knee, report **the rate at which TTFT starts
growing**, not the TTFT itself.

---

## 8. vLLM vs SGLang

### Normal load: the same server

![ITL SGLang vs vLLM](img/week-05/tue/06-itl-sglang-vs-vllm.png)

Up to 6 req/s, output is identical (it must be: Rule 4), TTFT is within about 30 ms,
and vLLM's ITL is **3–11% lower** at every fixed rate (23.6 vs 24.4, 29.8 vs 33.5,
52.0 vs 55.7 ms). Section 6's model explains most of both engines' ITL with the same
arithmetic; the remaining gap is the engines' own efficiency, which this test can't split further.

### Overload: two different boarding policies

From the 512-at-once stage and the servers' logs:

| | SGLang | vLLM |
|---|---|---|
| Total output | **1,808 tokens/s** | 1,487 tokens/s |
| TTFT p50 | 19.7 s | **9.1 s** |
| ITL p50 | **49 ms** | 78 ms |
| Most requests running at once | 120 | about 150 |
| KV cache use at peak | 98% | 99.5% |
| Requests thrown off and redone | **0** | **108** (preemptions) |

- **SGLang lets you board only if there's room for your whole trip.** It reserves space
  for all 256 answer tokens, so it stopped at 120 (section 4.2 predicted about 115).
  Nobody was thrown off; every trip was useful work.
- **vLLM lets you board as soon as your prompt fits.** It took about 150, more than
  the ~118 that fit for full trips. As answers grew, memory ran out (99.5%), so it
  **threw passengers off** and made them redo their prompt later. That's wasted work:
  **18% less output** and slower trips.
- **But vLLM started people sooner**, so its median TTFT was half of SGLang's.

vLLM's log during that stage:
`Running: 148 reqs, Waiting: 364 reqs, ... Preemptions: 11, GPU KV cache usage: 99.5%`

The fixed-rate runs show the same pattern: at 7 req/s SGLang still started 6.77
requests per second and vLLM only 6.32, so vLLM's queue grew about 3–4× faster.

**Verdict:** **SGLang finishes more work when overloaded; vLLM starts people sooner.**
A well-run service stays below the knee, where the difference disappears.

---

## 9. Shared-prompt test (week 4's deliverable)

One request at a time. A system prompt of about 5,260 tokens, asking for 1 token, so
the time is almost all prefill.

| | vLLM | SGLang |
|---|---|---|
| New system prompt each time | 645 ms | 649–705 ms |
| Same system prompt, new question | **30 ms** | **28–30 ms** |
| Speed-up from the cache | about 21× | about 23× |

**A tie.** Both reuse the cached prompt and only process the new question. 645 ms is
the full prefill (section 4.3); 30 ms is the short question plus overhead.

The RadixAttention blog's "up to 5× throughput" claim couldn't show up here: with one
request at a time, nothing competes for the cache. Any SGLang advantage would need many
users, several different shared prompts, and a cache too small to hold them all.

---

## 10. Two tools, one server: GuideLLM vs `vllm bench serve`

Same vLLM server, same workload, 4 requests/s.

| | GuideLLM | `vllm bench serve` |
|---|---|---|
| How requests arrive | evenly spaced | **random** (Poisson), same average |
| Output tokens/s | 992 | 981 |
| TTFT median | 118 ms | 133 ms |
| TTFT tail | p95 128 ms | **p99 329 ms** |
| "ITL" median | 29.8 ms | **24.2 ms** |
| "ITL" tail | p95 29.8 ms | **p99 99 ms** |
| TPOT median | | 31.7 ms |

**Throughput agrees**, so both tools measure correctly. The latency differences come
from two choices:

1. **Random arrivals bunch up.** Sometimes several requests land together and the last
   one waits, which creates a tail that evenly spaced arrivals never do. Real users
   arrive randomly, so this view is closer to production.
2. **"ITL" means different things.**
   - **GuideLLM:** each request's *average* gap, then the median of those averages.
   - **`vllm bench`:** *every* gap from every request, pooled together.

   The pooled view shows what averaging hides: most tokens come every 24 ms, but some
   take about 100 ms, when a prefill lands in the same step (section 6, chapter 3).
   `vllm bench`'s TPOT (31.7 ms) is the per-request average and matches GuideLLM's
   "ITL" (29.8 ms).

**Same name, different number.** Always check a tool's definitions and traffic pattern
before comparing.

---

## 11. So what can this server do?

For 546-token prompts and 256-token answers. The targets are common choices for chat,
not a standard. ITL under 50 ms means at least 20 tokens/s per user, faster than people read.

| Target | vLLM | SGLang |
|---|---|---|
| TTFT p95 under 200 ms | **6 req/s** | **6 req/s** |
| TTFT p95 under 200 ms **and** ITL under 50 ms | about 5 req/s | about 5 req/s |
| Most it can finish, ignoring latency | about 6.1–6.3 req/s | about 6.8 req/s |

For any user-facing target, **the engines are interchangeable here**. Other workloads
(longer prompts, varied lengths, many shared prompts) could change that, and are worth
testing before choosing.

---

## 12. Traps found along the way

1. **"Requests per sec" undercounts under load.** Requests still running when a
   stage ends aren't counted. At 6.00 req/s the sweep showed 4.4. Use input tokens/s ÷
   prompt length (3,276 ÷ 546 = 6.0) to see the real arrival rate.
2. **The sweep didn't find the limit.** It sets its top rate from the 512-at-once
   stage, but that stage overstates what the server can sustain: it suggested about
   7.1 req/s (1,808 ÷ 256), while the fixed rates showed 6.3–6.8. A likely reason,
   not measured: with a long queue, the engine can batch many prompts into one
   efficient prefill step. **Always confirm a sweep's top end with fixed rates.**
3. **Past the knee, TTFT depends on run length** (section 7). Don't report it as one number.
4. **One slow request moves the mean.** Use the median for typical, p95/p99 for bad.
5. **The prompt was 546 tokens, not 512.** The chat template adds 34. Always check the
   token counts the server reports.
6. **Repeating a test on the same server can hit the prefix cache**, because GuideLLM
   sends the same prompts each time by default. Check the prefix cache hit rate (0% here).
7. **Two tools can define the same metric differently** (section 10).

---

## 13. Still open

- [ ] SGLang with `--enable-mixed-chunk`, to see how mixing changes ITL spikes (p99) rather than the average
- [ ] Shared-prompt test with many users and many different prompts, where RadixAttention could pull ahead
- [ ] Random (Poisson) arrivals on both engines, to see the tail at each rate
- [ ] Varied prompt and answer lengths, closer to real traffic
- [ ] Check the 896 GB/s memory-speed figure on NVIDIA's spec sheet

---

## 14. Test yourself

1. At 4.55 req/s, ITL is 37 ms. How many tokens per second does one user see?
2. At 3.10 req/s, request latency is 7.4 s. About how many requests are in progress?
3. Why can't one user get more than about 55 tokens/s on this GPU, whatever the engine?
4. Why did total output go **up** in the 512 stage while users waited 20 s?
5. A server does 1,600 tokens/s at most. Answers are 400 tokens. Roughly where is the knee?
6. Past the knee, one report says TTFT is 2 s and another says 10 s for the same rate. How can both be right?
7. A benchmark says "Server X does 2,000 tokens/s." What two things do you ask first?

<details>
<summary>Answers</summary>

1. 1 ÷ 0.037 ≈ **27 tokens/s**.
2. 3.10 × 7.4 ≈ **23** (Little's law; the table says 23).
3. Every token needs one full read of about 16 GB of weights, and memory delivers about
   896 GB/s: at best about 18 ms per token, or 55 tokens/s.
4. The bus was always full, so every trip carried the most passengers. The waiting
   happened at the stop, which tokens/s doesn't measure.
5. 1,600 ÷ 400 = **4 requests per second**.
6. Past the knee the queue grows every second, so TTFT depends on how long the test ran.
7. **At what TTFT and ITL?** and **with what prompt and answer lengths?** Tokens/s without
   latency hides queues; without lengths it can't be compared.

</details>

---

## 15. Thursday: predictions written before the concurrency sweep (vLLM)

Written on 2026-12-18, before running anything. A fixed number of users stays in
flight; when one finishes, the next starts.

| Users at once | Predicted output tokens/s | Why |
|---|---|---|
| 1 | about 52 | memory speed limit (section 4.1) |
| about 64 | about 1,300+, growth slowing: **the knee** | more KV to read and more prefill work (section 6) |
| 128 | about 1,450–1,500 | KV memory full at about 118 requests; queue starts; possible preemptions, so output may even dip |

### Results (AIPerf 0.15.0, vLLM 0.35.0, 2 minutes per step)

AIPerf replaced genai-perf, which NVIDIA is phasing out. Same workload as Tuesday:
547-token prompts (512 + chat template), exactly 256-token answers, every prompt made
unique (`--cache-bust first-turn-prefix`). vLLM's own counters confirmed **0 prefix cache
hits** across all 2,740 requests, and **0 errors**.

![Concurrency sweep](img/week-05/tue/09-concurrency-sweep-vllm.png)

| Users | Requests/s | Output tokens/s | Each user sees | TTFT p50 | TTFT p99 | ITL p50 | Slowest 1% of token gaps |
|---|---|---|---|---|---|---|---|
| 1 | 0.20 | **52** | 52 tokens/s | 76 ms | 90 ms | 19.1 ms | 21 ms |
| 2 | 0.39 | 100 | 51 | 134 ms | 140 ms | 19.6 ms | 23 ms |
| 4 | 0.75 | 192 | 50 | 213 ms | 293 ms | 20.1 ms | 25 ms |
| 8 | 1.40 | 359 | 48 | 335 ms | 513 ms | 21.0 ms | 26 ms |
| 16 | 2.49 | 636 | 44 | 570 ms | 989 ms | 23.0 ms | 104 ms |
| 32 | 4.07 | 1,043 | 35 | 598 ms | 1.7 s | 28.4 ms | 202 ms |
| 64 | 5.83 | **1,493** | 25 | 711 ms | 3.8 s | 40.1 ms | 239 ms |
| 128 | 6.78 | **1,736** | 15 | **1.8 s** | **8.0 s** | 66.4 ms | 263 ms |

"Slowest 1% of token gaps" is AIPerf's inter-chunk latency p99: every gap between tokens,
pooled, like `vllm bench`'s ITL in section 10.

From vLLM's own metrics during the 128 step: on average **114 requests running and 7
waiting** (peak 128 running, 53 waiting), KV cache **83% full on average, 100% at peak**,
and **89 preemptions**. All 89 happened in this step.

### Predictions vs results

| | Predicted | Measured | |
|---|---|---|---|
| 1 user | about 52 tokens/s | **52** | ✓ |
| The knee | about 64 users | **between 32 and 64** | ✓ |
| 64 users | about 1,300+ tokens/s | **1,493** | higher |
| 128 users | about 1,450–1,500 | **1,736** | about 16% higher |
| Preemptions at 128 | possible | **89, all at 128** | ✓ |
| Output dips at 128 | possibly | **no, still rose 16%** | ✗ |

### What it says

**1. The knee is around 32–64 users.** Each doubling of users gives:

| From → to | Extra output | What users pay |
|---|---|---|
| 16 → 32 | **+64%** | ITL 23 → 28 ms |
| 32 → 64 | **+43%** | ITL 28 → 40 ms, TTFT p99 1.7 → 3.8 s |
| 64 → 128 | **+16%** | ITL 40 → 66 ms, TTFT p50 0.7 → 1.8 s, p99 3.8 → 8.0 s, 89 preemptions |

Past 64 users, a little extra output costs users a lot. That's the knee.

**2. The two tests agree.** At 64 users the server finished 5.83 requests per second,
just under the 6–7 req/s limit Tuesday found. **Little's law ties them together:**
64 users ÷ 11.0 s per request ≈ 5.8 requests/s.

**3. Why the maximum was higher than predicted (1,736 vs about 1,500).** My prediction
used Tuesday's overload results, where vLLM had about 150 requests running, ran out of
memory and redid 108 of them. Here, at most 128 can ever be in flight, so vLLM ran about
114 on average with only a small queue: **less overload, less wasted work**. The
prediction mixed up "the server at its best" with "the server overloaded". Likely, not proven.

**4. TTFT is high even at low load, and that's an artifact of this kind of test.**
At 8 users, TTFT was 335 ms (p99 513 ms), vs about 110 ms on Tuesday. All users start
together, and with identical lengths they **finish together and send their next request
together**. Their prompts are then processed as one batch:

```
8 prompts × 547 tokens ≈ 4,400 tokens ÷ about 8,160 tokens/s ≈ 0.54 s
```

That matches the 513 ms p99: the last one in each batch waits for all 8. Real users
don't move in lockstep, so **a closed-loop test with fixed lengths overstates TTFT**.
Varied lengths, or a random arrival rate (Tuesday), avoid it.

**5. Long pauses appear from 16 users onwards.** Most token gaps stay near the median,
but the slowest 1% jump from about 25 ms (8 users) to 100–260 ms (16+ users), when a
batch of new prompts is processed in the same step. The averages hide this; pooled gaps show it.

### Fixed rate vs fixed users

| | Fixed rate (Tuesday) | Fixed users (Thursday) |
|---|---|---|
| Who sets the pace | the clock | the server: a new request only when one finishes |
| Past the limit | the queue grows without end | the queue can never exceed the number of users |
| TTFT artifacts | none from synchronisation | lockstep batches inflate TTFT |
| Answers | "how many requests per second can I accept?" | "how many users at once can I serve well?" |
| Our answer | about 6 req/s | about 32–64 users |

---

## 16. Friday: past 1,000 users on a bigger GPU

**The task:** push one server past 1,000 users at once, and watch the KV cache, the
waiting queue and preemptions. On the RTX PRO 4500, memory ran out at about 118
requests. A bigger card should hold several hundred, so we push until it runs out again.

### Which GPU, and why not an H100

There was no H100 in EU-RO-1, the only region where the network volume (with the
model) can attach.

![GPUs available in EU-RO-1](img/week-05/fri/01-runpod-available-gpus.png)

| | RTX PRO 6000 | A100 PCIe | B200 |
|---|---|---|---|
| Price | $2.69/hr | $2.09/hr | $8.99/hr |
| GPU memory | 96 GB | 80 GB | 180 GB |
| Memory speed (spec sheets, to verify) | about 1.8 TB/s | about 1.9 TB/s | about 8 TB/s |
| vLLM's default cap on running requests | 1,024 | **256** | 1,024 |

**Chosen: the RTX PRO 6000.** It has the most memory of the affordable cards, and it's
the same Blackwell family as the RTX PRO 4500, so the same vLLM install and CUDA setup work.

**The A100 trap, found in vLLM's code.** vLLM 0.35 picks a default for
`max_num_seqs`, the most requests it will run at once, from the GPU
(`vllm/engine/arg_utils.py`, around line 3049):

```
memory ≥ 70 GiB and "a100" not in the GPU name  →  1,024
everything else (including our RTX PRO 4500)     →    256
```

So an A100 would quietly stop at 256 running requests, and a "1,000 users" test would
mostly measure a queue. It's fixable with `--max-num-seqs`, but you'd have to know.
**Lesson: when a server stops scaling, check its limits before blaming the GPU.**

### The pod

| | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell, 97,887 MiB (about 95.6 GiB), 600 W limit |
| Driver / CUDA | 595.112.07 / 13.2 (same as the RTX PRO 4500 pods) |
| CPUs for the pod | about 27 (cgroup limit), enough for AIPerf's 1,000+ connections |
| Software | vLLM 0.35.0 (launch script unchanged: 90% memory, 8,192 context), AIPerf 0.15.0 |

### The test

The same as Thursday, so the two GPUs compare directly: AIPerf, 547-token prompts,
exactly 256-token answers, every prompt unique, 2 minutes per step, at
**1, 128, 256, 512, 1,024 and 1,536 users**. vLLM's own metrics (KV cache use, running,
waiting, preemptions) are recorded for every step.

### Predictions, written before the sweep

Use the same steps as section 4, with this card's numbers:

```
1. One user:      16.1 GB of weights ÷ memory speed  →  time per token  →  tokens/s
2. KV cache:      0.90 × 95.6 GiB − 15 GiB weights − about 4 GiB working memory
                  →  ÷ 128 KiB per token  →  tokens
3. Whole requests that fit:   KV tokens ÷ 802
4. Most output:   where does it level off, and why?
```

| Question | Your prediction | Measured |
|---|---|---|
| Tokens/s for one user | 16.1 / 1.8 TB/s | **90.5** (11.1 ms per token) |
| KV cache size (tokens) |(0.90 * 95.6GB + 15 - 4 gb) / 128 KB (Sie of one token)   | **553,472** (from vLLM's log) |
| Whole requests that fit at once |total size of KV Cache / 802 (Size of seq in token (limit)) | **about 690** (553,472 ÷ 802) |
| Users at which preemptions start | | **between 512 and 1,024** |
| Most output tokens/s | | **4,834** (at 256 users) |
| What happens at 1,024 and 1,536 users | | **1,000 preemptions, output falls 19%** |

**Checking the predictions:**

- **One user:** 16.1 GB ÷ 1.8 TB/s = 8.9 ms per token, so **at most about 112 tokens/s**.
  Measured 90.5, which is **81% of the limit** (the RTX PRO 4500 reached 94%). In other
  words, the card really moves about 1.46 TB/s when reading the weights for one user.
- **KV cache:** the weights must be **subtracted**, not added:
  0.90 × 95.6 − 15 − 4 ≈ 67 GiB, and 67 GiB ÷ 128 KiB ≈ **549,000 tokens**. vLLM's log
  said 553,472 (its working memory was 1.8 GiB, less than the 4 we guessed).
  **Within 1%.**
- **Whole requests:** 553,472 ÷ 802 ≈ **690**. Correct method.

Predictions for the last three rows were skipped to save pod time. My own estimate,
written before the results, used the formula below with N ≈ 690: **about 5,900 tokens/s**.

**What to watch for:** vLLM will start up to 1,024 requests, probably more than fit in
memory once their answers grow. When memory runs out, it has to preempt (push some back
and redo them later), as in Tuesday's overload but at a much bigger scale.

### Measured before the sweep

| | RTX PRO 4500 | RTX PRO 6000 | Ratio |
|---|---|---|---|
| One user | 52 tokens/s | 90.5 tokens/s | 1.7× |
| KV cache | 95,232 tokens | 553,472 tokens | 5.8× |
| Whole requests that fit (÷ 802) | about 118 | about 690 | 5.8× |
| Prompt processing (one 5,650-token prompt) | 8,160 tokens/s | 22,600 tokens/s | 2.8× |
| Running-request cap (`max_num_seqs`) | 256 | 1,024 | |
| Most prompt tokens per step (`max_num_batched_tokens`) | 2,048 | 8,192 | |

### Results (AIPerf 0.15.0, 2 minutes per step, 17 minutes in all)

![Two GPUs, same test](img/week-05/fri/02-two-gpus-concurrency.png)

| Users | Requests/s | Output tokens/s | Each user sees | TTFT p50 | TTFT p99 | ITL p50 | Running (avg / max) | Waiting (avg / max) | KV used (avg / max) | Preemptions |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.35 | 89 | 90 tokens/s | 29 ms | 36 ms | 11.1 ms | 1 / 1 | 0 / 0 | 0% | 0 |
| 128 | 15.75 | 4,032 | 36 | 0.94 s | 2.6 s | 27.7 ms | 113 / 128 | 1 / 68 | 14% / 19% | 0 |
| 256 | 18.88 | **4,834** | 21 | 1.05 s | 5.5 s | 48.1 ms | 227 / 256 | 4 / 201 | 29% / 38% | 0 |
| 512 | 18.80 | 4,813 | 10 | 1.3 s | 11.9 s | 103 ms | 455 / 512 | 21 / 451 | 58% / 76% | 0 |
| 1,024 | 15.24 | 3,901 | 6 | **13.9 s** | 54 s | 176 ms | 657 / **905** | 274 / 924 | 82% / **100%** | **501** |
| 1,536 | 15.80 | 4,045 | 6 | **55 s** | 71 s | 181 ms | 666 / 905 | 678 / 1,400 | 84% / 100% | **499** |

All 12,360 requests succeeded, 0 errors, 0 prefix cache hits.

### What it says

**1. The knee is about 256 users, and memory is *not* what causes it.** From 256 to 512
users, output stayed flat (4,834 → 4,813) while the KV cache was only 58% full. So
something other than memory ran out first. That's the big difference from the RTX PRO
4500, where memory ran out at about 118 requests.

**2. What ran out: arithmetic.** Count every token the GPU handled, prompt and answer:

```
256 users: 18.88 requests/s × 803 tokens ≈ 15,160 tokens/s
512 users: 18.80 requests/s × 803 tokens ≈ 15,090 tokens/s   (the same)
pure prompt processing, measured alone:     22,600 tokens/s
```

Every token, prompt or answer, needs about the same arithmetic (2 operations per weight,
section 4.4). With hundreds of passengers on board, a decode step is no longer just
"read the weights once". It's hundreds of tokens' worth of multiplications, plus reading
every passenger's luggage. The GPU's arithmetic units are now the bottleneck, and adding
users can't raise output. Reaching about two-thirds of the prompt-only speed is
reasonable for decode, which is less efficient (small chunks, attention over the KV cache).

**Why my 5,900 prediction was 22% too high:** the formula in this guide only counts
memory reads (weights + luggage). That was right for the RTX PRO 4500, where memory filled
up first. On a card with 5.8× more memory but only 2.8× more arithmetic, the
arithmetic limit arrives first. **Every model in this guide has a "valid while" condition.**

**3. Past 512 users, memory runs out and output *falls*.** vLLM started up to 905
requests (not 1,024: at 905 the KV cache was 100% full). As answers grew, it had to push
1,000 requests back and redo their prompts later. Redoing prompts costs arithmetic,
which was already the bottleneck, so output **fell 19%** (4,834 → 3,901). The same thing
happened at 1,536 users. Extra users just wait in the queue: TTFT goes from 1.3 s to 14 s
to 55 s.

**4. Long token pauses are set by one vLLM setting.** The slowest 1% of token gaps:

| | Biggest prompt chunk per step | ÷ prompt speed | Measured slowest 1% |
|---|---|---|---|
| RTX PRO 4500 | 2,048 tokens | ≈ 250 ms | 239–263 ms |
| RTX PRO 6000 | 8,192 tokens | ≈ 360 ms | 315–496 ms |

When a step is filled with new prompts (up to `max_num_batched_tokens`), every user
already on board waits for it. vLLM picks a 4× bigger limit on big cards, so the bigger
GPU has **longer** worst-case pauses even though it's faster. Lowering the limit would
shorten the pauses but lower total output: one more trade-off to tune.

**5. One user is faster, but not as much faster as memory speed suggests.** 90.5 tokens/s
is 81% of the spec-sheet limit, vs 94% on the RTX PRO 4500. Per-step overheads
(scheduling, kernel launches) are a fixed few ms. They matter more when a step is
shorter (11 ms vs 19 ms).

### The two GPUs, side by side

| | RTX PRO 4500 | RTX PRO 6000 | |
|---|---|---|---|
| Price | $0.72/hr | $2.69/hr | 3.7× |
| Most output | 1,736 tokens/s | 4,834 tokens/s | 2.8× |
| Output tokens per dollar | about 8.7 million | about 6.5 million | 0.75× |
| What runs out first | KV memory (about 118 requests) | arithmetic (about 256 users) | |
| Good number of users | 32–64 | about 128–256 | |

Output per dollar: 1,736 × 3,600 ÷ 0.72 ≈ 8.7 million tokens per dollar on the RTX PRO
4500; 4,834 × 3,600 ÷ 2.69 ≈ 6.5 million on the RTX PRO 6000. **The smaller card is about
25% cheaper per token**, while the bigger one serves about 4× more users per server and
gives each user faster tokens. Which is "better" depends on whether you're paying per
token or per user waiting.

---

**Files.** Results: `lab/results/week-05/` (not in git; also on the pod's network volume
in `/workspace/results/`). Charts and screenshots: `img/week-05/tue/` and `img/week-05/fri/`.
