# Lab

My working copy of the roadmap: notes, build logs, scripts and results. Everything personal lives under `lab/`, and the roadmap files at the repo root stay untouched so upstream fixes merge cleanly (`git pull upstream main`).

**Setup:** Llama-3.1-8B-Instruct on RunPod (L40S, 48 GB). H100 only for week 5 Friday and week 8.

## Layout

| Path | What goes there |
|---|---|
| `notes/week-NN.md` | One file per week. Reading notes, build log, and the checkboxes that track progress |
| `serve/` | Launch scripts, one per variant (`vllm-fp16.sh`, `vllm-fp8.sh`, `sglang.sh`, …) |
| `observability/` | docker-compose, Prometheus config, Grafana dashboards |
| `bench/` | Sweep configs and scripts |
| `results/YYYY-MM-DD-<variant>/` | Raw benchmark output plus `env.txt` (engine version, GPU, model revision) |
| `worksheets/` | Arithmetic intensity, KV budget, cost model |
| `router/` | Week 9 |

Folders other than `notes/` get created when the first file needs them.

## Rules

- If someone could ask "how did you get that number?", the answer goes in the repo: the exact command in `serve/` or `bench/`, the raw output in `results/`, linked from the week's notes.
- Write "In my words" before rereading the source.
- Tick `Done · date:` when a session is finished. `grep -c "\[x\] Done" lab/notes/*.md` is the progress count (out of 60: 50 sessions plus 10 optional buffer days).
- One commit per session, e.g. `w01 mon: brrr first half`. The commit history is the record.
