# Ambient Miner Benchmark

Measures the three **capacity declaration values** required by the Ambient miner agreement (Section 2.2):

| Value | Description |
|-------|-------------|
| **Max concurrent generations per node** | Highest concurrency where performance targets are still met |
| **Sustainable tokens/sec estimate** | Total system throughput (tokens/sec) at your operating concurrency |
| **Typical TTFT P50 / P95** | Time-to-first-token latency percentiles |

### Performance targets (must be met at your configured concurrency)

| Metric | Target |
|--------|--------|
| TTFT P95 | &le; 4.0 seconds |
| Throughput per generation | &ge; 20 tokens/sec/request |

### Reference baseline (concurrency 64)

| TTFT P50 | TTFT P95 | Throughput |
|----------|----------|------------|
| 2.370 s | ~3.522 s | ~22 tok/sec/req |

---

## Quick start

```bash
pip install httpx
python benchmark.py --url http://your-server
```

A full run takes roughly **5-10 minutes** (2 min warmup/sustained test + up to 6 min max-concurrency search).

### Quick smoke test

```bash
python benchmark.py --url http://your-server --duration 60 --skip-max-concurrency
```

---

## What it does

The benchmark runs in four phases:

1. **Connectivity check** - verifies the endpoint is reachable and auto-detects the model name.
2. **Warmup** - sends a small batch of requests (15 s) to warm up the serving stack.
3. **Sustained load test** - maintains `--concurrency` (default 64) back-to-back streaming requests for `--duration` seconds (default 120). Measures TTFT and per-request throughput.
4. **Max concurrency search** *(optional)* - ramps concurrency upward (1.5x steps) to find the highest level where both TTFT P95 and throughput targets are still met.

All requests use **streaming** (`stream: true`) via the OpenAI-compatible `/v1/chat/completions` endpoint to measure time-to-first-token accurately.

### Compatibility

Works with any serving stack that exposes an OpenAI-compatible API (vLLM, TGI, Triton, custom proxies, etc.). The `--ignore-eos` flag is vLLM-specific; use `--no-ignore-eos` for other stacks.

For reasoning models that stream `reasoning_content` or `reasoning` before visible `content`, the benchmark treats those deltas as generated tokens for TTFT and throughput measurement.

---

## Output

### Terminal

```
==============================================================
   AMBIENT MINER BENCHMARK REPORT
==============================================================
   Endpoint : http://your-server
   Model    : your-model-name

   Capacity Declaration Values
   --------------------------------------------
   Max concurrent generations per node : 128
   Sustainable tokens/sec estimate     : 2,816
   Typical TTFT P50 / P95              : 1.234s / 3.456s

   Target Compliance (at concurrency 64)
   --------------------------------------------
   TTFT P95 <= 4.0s         : 3.456s   PASS
   Throughput >= 20 tok/s/req : 22.0      PASS

   ...
==============================================================
```

### JSON (`benchmark_report.json`)

The report is also saved as structured JSON for easy sharing. The `capacity_declaration` section maps directly to the fields in the miner agreement.

---

## Command-line options

| Flag | Default | Description |
|------|---------|-------------|
| `--url` | *(required)* | Your server's base URL |
| `--concurrency` | `64` | Target concurrency level |
| `--duration` | `120` | Sustained test duration (seconds) |
| `--max-tokens` | `256` | Max output tokens per request |
| `--timeout` | `120` | Per-request timeout (seconds) |
| `--model` | auto-detect | Model name (required if server hosts multiple models) |
| `--ignore-eos` | on | Force generation to max-tokens (vLLM only; use `--no-ignore-eos` for other stacks) |
| `--no-ignore-eos` | | Let model stop at natural EOS |
| `--skip-max-concurrency` | off | Skip the ramp-up phase |
| `--output` | `benchmark_report.json` | Output file path |

---

## Interpreting results

**TTFT P50 / P95**: Time from sending the request to receiving the first streamed token. For models that separate reasoning and visible output, TTFT includes the first reasoning token. P50 is the median, P95 means 95% of requests received their first token within this time. The target is P95 &le; 4.0s.

**Throughput (tok/s/req)**: Tokens generated per second for each individual request, measured from first token to last token (excludes TTFT). The target is &ge; 20 tok/s/req.

**System tok/s**: Total throughput across all concurrent requests. This is the number to report as "Sustainable tokens/sec estimate".

**Max concurrent generations**: The highest concurrency level where both TTFT and throughput targets are met. If the ramp-up was skipped, the value shown is the tested concurrency (a lower bound).

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Connection refused | Check that your server is running and the URL is correct |
| All requests fail | Check server logs; try a single curl request to the endpoint |
| Many "failed" requests on reasoning models | Upgrade to the latest benchmark version so streamed `reasoning_content` is counted correctly |
| TTFT too high | May indicate GPU memory pressure or high prompt-processing load |
| Throughput too low | Check GPU utilization; ensure no other workloads share the GPU |
| Errors at high concurrency | Expected - the benchmark is finding your node's limit |
