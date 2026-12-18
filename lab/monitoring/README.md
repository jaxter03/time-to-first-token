# Monitoring: Prometheus + Grafana

Runs on the Mac and collects vLLM's `/metrics` from the RunPod pod over its public port-8000 URL. The dashboards and history stay on the Mac when the pod is stopped or replaced.

Based on vLLM's `examples/observability/prometheus_grafana` (v0.35.0). `grafana/dashboards/vllm.json` is vLLM's dashboard, unchanged (Apache-2.0).

## Start

1. Start Docker Desktop.
2. Put the pod's URL in a targets file:
   ```bash
   cd lab/monitoring
   cp prometheus/targets.example.yaml prometheus/targets.yaml
   # edit prometheus/targets.yaml: <your-pod-id>-8000.proxy.runpod.net
   ```
3. Start both:
   ```bash
   docker compose up -d
   ```
4. Check Prometheus is collecting: http://localhost:9091/targets should show the pod as **UP**.
5. Open Grafana: http://localhost:3001 → Dashboards → **vLLM**. Send a few requests to the pod to see the panels move.

## New pod

Edit the line in `prometheus/targets.yaml`. Prometheus picks it up within 30 s, no restart needed.

## Stop

```bash
docker compose down        # stops; the data is kept
docker compose down -v     # stops and deletes all collected data
```

## Notes

- `/metrics` does **not** need the vLLM API key: the key only guards `/v1`, `/v2`, `/inference` and `/cohere` (`vllm/entrypoints/serve/middleware/authenticate.py`). Anyone with the pod URL can read the metrics, so `targets.yaml` is gitignored.
- Values are measured inside vLLM, so internet delay doesn't change them; it only affects when Prometheus collects them.
- If the Mac sleeps, collection stops and the graphs show a gap.
- Ports are bound to `127.0.0.1`, so they're not reachable from other machines. Grafana skips the login for the same reason.
