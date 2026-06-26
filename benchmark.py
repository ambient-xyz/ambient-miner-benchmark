#!/usr/bin/env python3
"""
Ambient Miner Benchmark Tool

Measures the three capacity-declaration values required by the Ambient miner
agreement (Section 2.2):

  1. Max concurrent generations per node
  2. Sustainable tokens/sec estimate
  3. Typical TTFT P50 / P95 estimate

Performance targets (at configured concurrency, default 64):
  - TTFT P95:                    <= 4.0 seconds
  - Throughput per generation:   >= 20 tokens/sec/request

Reference baseline (concurrency 64):
  TTFT P50 = 2.370s  |  TTFT P95 ~ 3.522s  |  throughput ~ 22 tok/sec/req

Usage:
  pip install httpx
  python benchmark.py --url http://your-server:8000
"""

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:
    import httpx
except ImportError:
    print("Error: httpx is required.  Install with:  pip install httpx")
    sys.exit(1)


# ── Ambient performance targets ─────────────────────────────────────────────

TTFT_P95_TARGET = 4.0       # seconds
TPS_PER_REQUEST_TARGET = 20.0  # tokens/sec/request


# ── Built-in prompts (varied lengths for realistic benchmarking) ─────────────

PROMPTS = [
    # Short
    "What is the capital of France?",
    "Explain what a hash table is and when you would use one.",
    "Write a Python function that checks whether a string is a palindrome.",
    "What causes thunder and lightning?",
    "Translate 'good morning, how are you?' into Japanese, Korean, and Mandarin.",
    "What is the difference between TCP and UDP?",
    "Explain recursion with a simple example a beginner could follow.",
    "What are the main benefits of using Git for version control?",

    # Medium
    "Explain the differences between supervised, unsupervised, and reinforcement "
    "learning. Provide a concrete real-world example for each type and discuss "
    "when you would prefer one approach over another.",

    "Write a detailed comparison of REST and GraphQL APIs. Cover their strengths, "
    "weaknesses, and ideal use cases. Include short code examples showing how a "
    "client would fetch a list of users with each approach.",

    "Describe the process of photosynthesis in detail, including the light-dependent "
    "and light-independent reactions. Explain why this process is essential for life "
    "on Earth and what would happen if it stopped.",

    "Explain how a blockchain works from a technical perspective. Cover consensus "
    "mechanisms, cryptographic hashing, and smart contracts. What are the main "
    "trade-offs between proof-of-work and proof-of-stake?",

    "Describe the architecture of a modern web application including frontend, "
    "backend, database, caching layer, and CDN. Trace a single user request from "
    "the browser all the way to the database and back.",

    "Write a guide on setting up a CI/CD pipeline for a Python project. Include "
    "steps for linting, unit testing, integration testing, building Docker images, "
    "and deploying to a staging environment.",

    "Explain the CAP theorem in distributed systems. Give concrete examples of "
    "systems that prioritize different pairs of Consistency, Availability, and "
    "Partition Tolerance, and explain the practical implications.",

    "Compare relational databases like PostgreSQL with document databases like "
    "MongoDB. When would you choose one over the other? Discuss schema design, "
    "query flexibility, scaling, and transactional guarantees.",

    # Long
    "I'm building a real-time multiplayer game supporting up to 100 players per "
    "session with physics-based interactions. Players need to see each other's "
    "movements with minimal latency. I'm considering three networking approaches: "
    "peer-to-peer with a relay server, dedicated game servers with client-side "
    "prediction, or a hybrid approach. Analyze each in detail considering latency, "
    "scalability, cheat prevention, server costs, and implementation complexity. "
    "Recommend the best approach and outline the key components needed.",

    "I have a FastAPI application serving ML model predictions at about 100 "
    "requests per second on a single server. We need to scale to 10,000 req/s. "
    "Model inference takes about 50ms per request on GPU. Describe a complete "
    "scaling strategy including load balancing, horizontal scaling, caching, async "
    "processing, inference batching, and monitoring. Cover both application and "
    "infrastructure layers and identify the key architectural decisions.",

    "Explain the history of operating systems from early batch processing in the "
    "1950s through time-sharing, the development of Unix, the rise of personal "
    "computing with DOS and Windows, the open-source movement with Linux, and "
    "modern mobile operating systems. For each era describe the key innovations, "
    "the problems they solved, and how they influenced what came next. What are "
    "the emerging trends in OS design today?",

    "I'm designing a distributed database that must handle both OLTP and OLAP "
    "workloads efficiently across multiple data centers with automatic failover. "
    "Users need strong consistency for transactions but accept eventual consistency "
    "for analytics. Write a technical design covering the storage engine, query "
    "processing, distributed consensus, replication strategy, and how to handle "
    "the tension between transactional and analytical requirements.",

    "Write a comprehensive tutorial on building a production-ready REST API for "
    "a library management system. Cover database schema design, RESTful endpoint "
    "design, JWT authentication with refresh tokens, role-based access control, "
    "rate limiting, input validation, error handling, structured logging, and "
    "automated testing. Include code snippets and explain the reasoning behind "
    "each design decision.",

    "Analyze the trade-offs between microservices and monolithic architectures "
    "for an e-commerce startup with 8 developers (growing to 25 over two years) "
    "that needs to launch an MVP in 3 months. The platform needs user accounts, "
    "product catalog, shopping cart, orders, payments, inventory, and shipping. "
    "Consider development velocity, operational complexity, team organization, "
    "data consistency, and the ability to evolve the architecture over time.",
]


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class RequestMetrics:
    """Metrics collected from a single streaming request."""
    ttft: Optional[float] = None           # time-to-first-token (seconds)
    generation_time: Optional[float] = None  # first-token to last-token (seconds)
    total_time: Optional[float] = None     # end-to-end request time (seconds)
    output_tokens: int = 0                 # tokens generated
    tps: Optional[float] = None            # tokens/sec for this request
    error: Optional[str] = None


@dataclass
class PhaseResult:
    """Aggregate results from a load-test phase."""
    concurrency: int = 0
    duration_cfg: float = 0        # configured duration
    duration_actual: float = 0     # actual wall-clock duration
    total_requests: int = 0
    successful: int = 0
    failed: int = 0
    ttft_p50: Optional[float] = None
    ttft_p95: Optional[float] = None
    tps_median: Optional[float] = None    # per-request tokens/sec (median)
    tps_mean: Optional[float] = None      # per-request tokens/sec (mean)
    tps_system: Optional[float] = None    # total system tokens/sec
    error_rate: float = 0.0


# ── Streaming request ────────────────────────────────────────────────────────

STREAM_TOKEN_FIELDS = ("content", "reasoning_content", "reasoning")


def extract_stream_text(delta: Dict) -> str:
    """Return the streamed text fragment from a completion delta."""
    for field_name in STREAM_TOKEN_FIELDS:
        value = delta.get(field_name)
        if isinstance(value, str) and value:
            return value
    return ""


async def streaming_request(
    client: httpx.AsyncClient,
    model: Optional[str],
    prompt: str,
    max_tokens: int,
    timeout: float,
    extra_body: Optional[dict] = None,
) -> RequestMetrics:
    """Send a single streaming chat completion request and measure latency.

    Returns :class:`RequestMetrics` with TTFT, throughput, and token counts
    populated, or an ``error`` attribute set on failure.
    """
    m = RequestMetrics()

    payload: Dict = {
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": max_tokens,
        "temperature": 0.6,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model:
        payload["model"] = model
    if extra_body:
        payload.update(extra_body)

    t_start = time.monotonic()
    first_token_t: Optional[float] = None
    last_token_t: Optional[float] = None
    chunk_count = 0
    usage_tokens: Optional[int] = None

    try:
        async with client.stream(
            "POST", "/v1/chat/completions", json=payload, timeout=timeout,
        ) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # Capture usage if present
                usage = evt.get("usage")
                if usage and "completion_tokens" in usage:
                    usage_tokens = usage["completion_tokens"]

                choices = evt.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                if extract_stream_text(delta):
                    now = time.monotonic()
                    if first_token_t is None:
                        first_token_t = now
                    last_token_t = now
                    chunk_count += 1

    except Exception as e:
        m.error = str(e)
        m.total_time = time.monotonic() - t_start
        return m

    t_end = time.monotonic()
    m.total_time = t_end - t_start

    if first_token_t is not None:
        m.ttft = first_token_t - t_start

    m.output_tokens = usage_tokens if usage_tokens is not None else chunk_count

    # Throughput = output tokens / generation time (first token → last token)
    if (first_token_t and last_token_t
            and last_token_t > first_token_t and m.output_tokens > 1):
        m.generation_time = last_token_t - first_token_t
        m.tps = (m.output_tokens - 1) / m.generation_time
    elif m.output_tokens and m.total_time and m.total_time > 0:
        m.tps = m.output_tokens / m.total_time

    return m


# ── Sustained load test ──────────────────────────────────────────────────────

async def run_load_test(
    url: str,
    model: Optional[str],
    concurrency: int,
    duration: float,
    max_tokens: int,
    timeout: float,
    extra_body: Optional[dict] = None,
    show_progress: bool = True,
) -> PhaseResult:
    """Run a sustained load test at fixed concurrency for *duration* seconds.

    Spawns *concurrency* back-to-back streaming workers and collects
    per-request metrics until the duration elapses.  Returns a
    :class:`PhaseResult` with aggregated TTFT, throughput, and error counts.
    """
    results: List[RequestMetrics] = []
    stop = asyncio.Event()
    completed = 0
    errors = 0

    client = httpx.AsyncClient(
        base_url=url,
        limits=httpx.Limits(
            max_connections=concurrency * 2,
            max_keepalive_connections=concurrency * 2,
        ),
    )

    async def worker() -> None:
        nonlocal completed, errors
        while not stop.is_set():
            prompt = random.choice(PROMPTS)
            r = await streaming_request(
                client, model, prompt, max_tokens, timeout, extra_body,
            )
            results.append(r)
            if r.error:
                errors += 1
            else:
                completed += 1

    async def progress_printer() -> None:
        t0 = time.monotonic()
        while not stop.is_set():
            elapsed = time.monotonic() - t0
            print(
                f"\r  [{elapsed:5.0f}s / {duration:.0f}s]  "
                f"completed={completed}  errors={errors}",
                end="", flush=True,
            )
            await asyncio.sleep(1)
        print()  # newline after progress

    t_start = time.monotonic()
    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    progress_task = (
        asyncio.create_task(progress_printer()) if show_progress else None
    )

    await asyncio.sleep(duration)
    stop.set()

    # Wait for in-flight requests to finish
    done, pending = await asyncio.wait(workers, timeout=timeout + 10)
    for t in pending:
        t.cancel()
    if progress_task:
        progress_task.cancel()

    t_end = time.monotonic()
    await client.aclose()

    # ── Compute aggregate stats ──
    ok = [r for r in results if r.error is None and r.ttft is not None]
    phase = PhaseResult(
        concurrency=concurrency,
        duration_cfg=duration,
        duration_actual=t_end - t_start,
        total_requests=len(results),
        successful=len(ok),
        failed=len(results) - len(ok),
        error_rate=((len(results) - len(ok)) / len(results) * 100)
        if results else 0,
    )

    if ok:
        ttfts = sorted(r.ttft for r in ok)
        phase.ttft_p50 = ttfts[int(len(ttfts) * 0.50)]
        phase.ttft_p95 = ttfts[min(int(len(ttfts) * 0.95), len(ttfts) - 1)]

        tps_vals = [r.tps for r in ok if r.tps is not None and r.tps > 0]
        if tps_vals:
            phase.tps_median = statistics.median(tps_vals)
            phase.tps_mean = statistics.mean(tps_vals)

        total_tokens = sum(r.output_tokens for r in ok)
        phase.tps_system = total_tokens / phase.duration_actual

    return phase


# ── Max-concurrency discovery ────────────────────────────────────────────────

async def find_max_concurrency(
    url: str,
    model: Optional[str],
    base_concurrency: int,
    max_tokens: int,
    timeout: float,
    extra_body: Optional[dict] = None,
) -> int:
    """
    Ramp concurrency upward from *base_concurrency* until performance targets
    are no longer met.  Returns the highest passing concurrency.
    """
    max_passing = base_concurrency

    # Build test levels: ~1.5x steps up to 512
    levels: List[int] = []
    c = base_concurrency
    while True:
        c = int(math.ceil(c * 1.5))
        if c > 512:
            break
        levels.append(c)

    for level in levels:
        print(f"\n  Testing concurrency={level} (60 s) ...")
        phase = await run_load_test(
            url, model, level, duration=60, max_tokens=max_tokens,
            timeout=timeout, extra_body=extra_body, show_progress=True,
        )

        if phase.successful < 10:
            print(f"    Too few successful requests ({phase.successful}). Stopping.")
            break

        pass_ttft = (phase.ttft_p95 is not None
                     and phase.ttft_p95 <= TTFT_P95_TARGET)
        pass_tps = (phase.tps_median is not None
                    and phase.tps_median >= TPS_PER_REQUEST_TARGET)

        ttft_str = f"{phase.ttft_p95:.3f}s" if phase.ttft_p95 else "N/A"
        tps_str = f"{phase.tps_median:.1f}" if phase.tps_median else "N/A"
        ok = "PASS" if pass_ttft else "FAIL"
        ok2 = "PASS" if pass_tps else "FAIL"
        print(f"    TTFT P95: {ttft_str} [{ok}]  |  "
              f"Throughput: {tps_str} tok/s/req [{ok2}]")

        if pass_ttft and pass_tps:
            max_passing = level
        else:
            break

    return max_passing


# ── Report ───────────────────────────────────────────────────────────────────

def print_report(
    main: PhaseResult,
    max_concurrency: int,
    model: str,
    url: str,
    concurrency: int,
    max_conc_tested: bool,
) -> None:
    """Print human-readable benchmark report to terminal."""
    sep = "=" * 62

    print(f"\n{sep}")
    print("   AMBIENT MINER BENCHMARK REPORT")
    print(sep)
    print(f"   Endpoint : {url}")
    print(f"   Model    : {model}")
    print()

    # Capacity declaration values
    print("   Capacity Declaration Values")
    print("   " + "-" * 44)

    if max_conc_tested:
        print(f"   Max concurrent generations per node : {max_concurrency}")
    else:
        print(f"   Max concurrent generations per node : >= {max_concurrency}")
        print(f"     (only tested at {concurrency}; use full run to find max)")

    sys_tps = main.tps_system or 0
    print(f"   Sustainable tokens/sec estimate     : {sys_tps:,.0f}")

    if main.ttft_p50 is not None and main.ttft_p95 is not None:
        print(f"   Typical TTFT P50 / P95              : "
              f"{main.ttft_p50:.3f}s / {main.ttft_p95:.3f}s")
    else:
        print("   Typical TTFT P50 / P95              : N/A (no successful requests)")

    # Target compliance
    print()
    print(f"   Target Compliance (at concurrency {concurrency})")
    print("   " + "-" * 44)

    if main.ttft_p95 is not None:
        ttft_ok = main.ttft_p95 <= TTFT_P95_TARGET
        print(f"   TTFT P95 <= {TTFT_P95_TARGET}s         : "
              f"{main.ttft_p95:.3f}s   {'PASS' if ttft_ok else 'FAIL'}")
    else:
        print(f"   TTFT P95 <= {TTFT_P95_TARGET}s         : N/A")

    if main.tps_median is not None:
        tps_ok = main.tps_median >= TPS_PER_REQUEST_TARGET
        print(f"   Throughput >= {TPS_PER_REQUEST_TARGET:.0f} tok/s/req : "
              f"{main.tps_median:.1f}      {'PASS' if tps_ok else 'FAIL'}")
    else:
        print(f"   Throughput >= {TPS_PER_REQUEST_TARGET:.0f} tok/s/req : N/A")

    # Detailed stats
    print()
    print("   Detailed Stats")
    print("   " + "-" * 44)
    print(f"   Total requests sent       : {main.total_requests}")
    print(f"   Successful                : {main.successful}")
    print(f"   Failed                    : {main.failed}")
    print(f"   Error rate                : {main.error_rate:.1f}%")
    if main.tps_median:
        print(f"   Per-request tok/s (median) : {main.tps_median:.1f}")
    if main.tps_mean:
        print(f"   Per-request tok/s (mean)   : {main.tps_mean:.1f}")
    if main.tps_system:
        print(f"   System tok/s (measured)    : {main.tps_system:,.0f}")

    print(sep)


def save_report(
    main: PhaseResult,
    max_concurrency: int,
    model: str,
    url: str,
    args: argparse.Namespace,
    max_conc_tested: bool,
    output_file: str,
) -> None:
    """Save structured JSON report."""
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "endpoint": url,
        "model": model,
        "config": {
            "concurrency": args.concurrency,
            "duration_seconds": args.duration,
            "max_tokens": args.max_tokens,
            "ignore_eos": args.ignore_eos,
        },
        "capacity_declaration": {
            "max_concurrent_generations": max_concurrency,
            "max_concurrency_fully_tested": max_conc_tested,
            "sustainable_tokens_per_sec": round(main.tps_system, 1)
            if main.tps_system else None,
            "ttft_p50_seconds": round(main.ttft_p50, 3)
            if main.ttft_p50 is not None else None,
            "ttft_p95_seconds": round(main.ttft_p95, 3)
            if main.ttft_p95 is not None else None,
        },
        "target_compliance": {
            "ttft_p95_target": TTFT_P95_TARGET,
            "ttft_p95_actual": round(main.ttft_p95, 3)
            if main.ttft_p95 is not None else None,
            "ttft_p95_pass": (main.ttft_p95 <= TTFT_P95_TARGET)
            if main.ttft_p95 is not None else False,
            "throughput_target": TPS_PER_REQUEST_TARGET,
            "throughput_actual": round(main.tps_median, 1)
            if main.tps_median is not None else None,
            "throughput_pass": (main.tps_median >= TPS_PER_REQUEST_TARGET)
            if main.tps_median is not None else False,
        },
        "detailed_stats": {
            "total_requests": main.total_requests,
            "successful_requests": main.successful,
            "failed_requests": main.failed,
            "error_rate_pct": round(main.error_rate, 2),
            "per_request_tps_median": round(main.tps_median, 1)
            if main.tps_median else None,
            "per_request_tps_mean": round(main.tps_mean, 1)
            if main.tps_mean else None,
            "system_tps": round(main.tps_system, 1)
            if main.tps_system else None,
            "test_duration_actual_seconds": round(main.duration_actual, 1),
        },
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


# ── Main ─────────────────────────────────────────────────────────────────────

async def run_benchmark(args: argparse.Namespace) -> None:
    """Execute the full benchmark pipeline: connectivity, warmup, load test, and max-concurrency search."""
    url = args.url.rstrip("/")
    extra_body: Dict = {}
    if args.ignore_eos:
        extra_body["ignore_eos"] = True

    sep = "=" * 62
    print(sep)
    print("   AMBIENT MINER BENCHMARK")
    print(sep)
    print(f"   Endpoint       : {url}")
    print(f"   Concurrency    : {args.concurrency}")
    print(f"   Duration       : {args.duration}s")
    print(f"   Max tokens     : {args.max_tokens}")
    print(f"   Ignore EOS     : {args.ignore_eos}")
    print()

    # ── Step 1: Connectivity & model detection ──
    print("[1/4] Checking connectivity ...")
    model = args.model
    client = httpx.AsyncClient(base_url=url, timeout=30)
    try:
        # Try /v1/models first
        if not model:
            try:
                r = await client.get("/v1/models")
                r.raise_for_status()
                models = r.json().get("data", [])
                if models:
                    model = models[0]["id"]
            except Exception:
                pass

        # Verify with a real request
        test_payload: Dict = {
            "messages": [{"role": "user", "content": "Hi"}],
            "max_completion_tokens": 4,
            "temperature": 0,
        }
        if model:
            test_payload["model"] = model
        r = await client.post("/v1/chat/completions", json=test_payload)
        r.raise_for_status()
        resp_model = r.json().get("model", model or "unknown")
        if not model:
            model = resp_model
        print(f"  Connected. Model: {model}")
    except Exception as e:
        print(f"  FAILED: {e}")
        print("  Check your --url and ensure the server is running.")
        return
    finally:
        await client.aclose()

    # ── Step 2: Warmup ──
    warmup_concurrency = min(8, args.concurrency)
    print(f"\n[2/4] Warming up ({warmup_concurrency} workers, 15 s) ...")
    warmup = await run_load_test(
        url, model, warmup_concurrency, duration=15,
        max_tokens=args.max_tokens, timeout=args.timeout,
        extra_body=extra_body, show_progress=False,
    )
    print(f"  Done. {warmup.successful} successful requests.")

    # ── Step 3: Sustained load test ──
    print(f"\n[3/4] Sustained load test "
          f"(concurrency={args.concurrency}, duration={args.duration}s)")
    main_result = await run_load_test(
        url, model, args.concurrency, duration=args.duration,
        max_tokens=args.max_tokens, timeout=args.timeout,
        extra_body=extra_body, show_progress=True,
    )

    if main_result.successful == 0:
        print("  No successful requests. Cannot generate report.")
        print("  Check server health and try again with a lower --concurrency.")
        return

    print(f"  {main_result.successful} successful, "
          f"{main_result.failed} failed.")

    # ── Step 4: Max concurrency discovery ──
    max_concurrency = args.concurrency
    max_conc_tested = False

    if args.skip_max_concurrency:
        print(f"\n[4/4] Max concurrency search: skipped (--skip-max-concurrency)")
    else:
        targets_met = (
            main_result.ttft_p95 is not None
            and main_result.ttft_p95 <= TTFT_P95_TARGET
            and main_result.tps_median is not None
            and main_result.tps_median >= TPS_PER_REQUEST_TARGET
        )
        if not targets_met:
            print(f"\n[4/4] Targets not met at concurrency={args.concurrency}. "
                  f"Skipping ramp-up.")
            max_conc_tested = True  # we know the limit is at or below base
        else:
            print(f"\n[4/4] Finding max concurrency (ramping up from "
                  f"{args.concurrency}) ...")
            max_concurrency = await find_max_concurrency(
                url, model, args.concurrency, args.max_tokens,
                args.timeout, extra_body,
            )
            max_conc_tested = True
            print(f"\n  Max concurrency meeting targets: {max_concurrency}")

    # ── Report ──
    print_report(
        main_result, max_concurrency, model, url,
        args.concurrency, max_conc_tested,
    )
    save_report(
        main_result, max_concurrency, model, url, args,
        max_conc_tested, args.output,
    )
    print(f"\n   Results saved to {args.output}")
    print()


def main() -> None:
    """Parse CLI arguments and launch the benchmark."""
    parser = argparse.ArgumentParser(
        description="Ambient Miner Benchmark Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard run (concurrency 64, 120 s sustained test + max-concurrency search)
  python benchmark.py --url http://localhost:8000

  # Quick test with shorter duration, skip max-concurrency search
  python benchmark.py --url http://localhost:8000 --duration 60 --skip-max-concurrency

  # Test at higher concurrency
  python benchmark.py --url http://localhost:8000 --concurrency 96
        """,
    )
    parser.add_argument(
        "--url", required=True,
        help="Server URL (e.g. http://localhost:8000)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=64,
        help="Target concurrency level (default: 64)",
    )
    parser.add_argument(
        "--duration", type=int, default=120,
        help="Sustained load test duration in seconds (default: 120)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=256,
        help="Max output tokens per request (default: 256)",
    )
    parser.add_argument(
        "--timeout", type=float, default=120,
        help="Per-request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model name (auto-detected if not specified)",
    )
    parser.add_argument(
        "--ignore-eos", action="store_true", default=True,
        help="Force generation to max-tokens (vLLM only; use --no-ignore-eos for other stacks). Default: on",
    )
    parser.add_argument(
        "--no-ignore-eos", action="store_false", dest="ignore_eos",
        help="Let the model stop at natural end-of-sequence",
    )
    parser.add_argument(
        "--skip-max-concurrency", action="store_true",
        help="Skip the max-concurrency ramp-up phase",
    )
    parser.add_argument(
        "--output", default="benchmark_report.json",
        help="Output JSON file (default: benchmark_report.json)",
    )
    args = parser.parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
