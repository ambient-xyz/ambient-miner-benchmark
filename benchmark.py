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
import random
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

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
    # True when `output_tokens` was inferred from the number of streamed chunks because the server
    # never sent a usable `usage.completion_tokens`. One SSE chunk is not necessarily one token, so
    # any throughput figure derived from an inferred count is an approximation and must be reported
    # as such rather than silently mixed in with measured counts.
    tokens_inferred: bool = False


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
    # Number of successful requests whose token count was inferred from SSE chunk counts rather
    # than read from `usage.completion_tokens`. Non-zero means the throughput numbers below are
    # partly approximate; the report surfaces this instead of presenting them as measured.
    inferred_token_counts: int = 0


# ── Streaming request ────────────────────────────────────────────────────────

STREAM_TOKEN_FIELDS = ("content", "reasoning_content", "reasoning")

# Upper bound on the length of a single SSE line the client is willing to buffer.
#
# `aiter_lines` accumulates until it sees a newline, so a server that never emits one (whether
# through a bug or deliberately) makes the client grow a single string without limit until the
# process is killed. 1 MiB is far above any legitimate chat-completion chunk.
MAX_SSE_LINE_BYTES = 1 * 1024 * 1024


def extract_stream_text(delta: Any) -> str:
    """Return the streamed text fragment from a completion delta.

    `delta` is untrusted server output: it may be missing, explicitly ``null``, or a non-object
    JSON value. Anything that is not a mapping yields no text rather than raising.
    """
    if not isinstance(delta, dict):
        return ""
    for field_name in STREAM_TOKEN_FIELDS:
        value = delta.get(field_name)
        if isinstance(value, str) and value:
            return value
    return ""


def extract_completion_tokens(usage: Any) -> Optional[int]:
    """Return ``usage.completion_tokens`` when it is a usable non-negative integer count.

    The value is server-supplied and was previously assigned unchecked, so a string or ``null``
    propagated into the arithmetic below and raised a ``TypeError`` *outside* the request's
    ``try`` block — which crashed the worker task, permanently reducing the achieved concurrency
    while the run still reported the configured value. Reject anything that is not an integer
    (``bool`` included, since it is an ``int`` subclass in Python) and fall back to the chunk count.
    """
    if not isinstance(usage, dict):
        return None
    value = usage.get("completion_tokens")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


async def streaming_request(
    client: httpx.AsyncClient,
    model: Optional[str],
    prompt: str,
    max_tokens: int,
    timeout: float,
    extra_body: Optional[dict] = None,
) -> RequestMetrics:
    """Send a single streaming chat-completion request, measure TTFT + throughput."""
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

    # `time.perf_counter` rather than `time.monotonic`: both are monotonic, but on Windows
    # `time.monotonic` is backed by GetTickCount64 and advances in ~15.6 ms steps. This tool reports
    # time-to-first-token in milliseconds and derives tokens/sec from inter-token deltas, so a 15.6 ms
    # quantum is larger than the quantity being measured — fast responses recorded `total_time == 0.0`
    # and produced no throughput figure at all. `perf_counter` uses the high-resolution counter
    # (sub-microsecond) and is the documented choice for measuring short intervals.
    t_start = time.perf_counter()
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
                # Guard against a server that streams without ever terminating a line.
                if len(raw_line) > MAX_SSE_LINE_BYTES:
                    raise ValueError(
                        f"SSE line exceeded {MAX_SSE_LINE_BYTES} bytes; aborting request"
                    )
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
                # A well-formed JSON document that is not an object (a bare list, number or
                # string) has no `.get`; treat it as an unusable event rather than an error.
                if not isinstance(evt, dict):
                    continue

                # Capture usage if present and usable.
                tokens = extract_completion_tokens(evt.get("usage"))
                if tokens is not None:
                    usage_tokens = tokens

                choices = evt.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                first_choice = choices[0]
                if not isinstance(first_choice, dict):
                    continue
                if extract_stream_text(first_choice.get("delta")):
                    now = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now
                    last_token_t = now
                    chunk_count += 1

    except Exception as e:
        m.error = str(e)
        m.total_time = time.perf_counter() - t_start
        return m

    t_end = time.perf_counter()
    m.total_time = t_end - t_start

    if first_token_t is not None:
        m.ttft = first_token_t - t_start

    if usage_tokens is not None:
        m.output_tokens = usage_tokens
    else:
        m.output_tokens = chunk_count
        m.tokens_inferred = True

    # Throughput = output tokens / generation time (first token → last token)
    if (first_token_t and last_token_t
            and last_token_t > first_token_t and m.output_tokens > 1):
        m.generation_time = last_token_t - first_token_t
        m.tps = (m.output_tokens - 1) / m.generation_time
    elif m.output_tokens > 0 and m.total_time is not None and m.total_time > 0:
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
    """
    Maintain *concurrency* back-to-back streaming workers for *duration* seconds.
    Returns aggregate metrics.
    """
    # `asyncio.wait` raises `ValueError: Set of Tasks/Futures is empty.` when handed an empty set,
    # so a non-positive concurrency used to crash the run several minutes in rather than at the
    # point the argument was supplied. Reject it up front with a message naming the argument.
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency}")
    if duration <= 0:
        raise ValueError(f"duration must be greater than zero, got {duration}")

    results: List[RequestMetrics] = []
    stop = asyncio.Event()
    completed = 0
    errors = 0

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal completed, errors
        while not stop.is_set():
            prompt = random.choice(PROMPTS)
            try:
                r = await streaming_request(
                    client, model, prompt, max_tokens, timeout, extra_body,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # A worker that raises stops looping, which silently lowers the real concurrency
                # below the configured value for the rest of the phase while the report still
                # claims the configured number. Record the failure and keep the slot working.
                results.append(RequestMetrics(error=f"worker error: {exc}"))
                errors += 1
                continue
            results.append(r)
            if r.error:
                errors += 1
            else:
                completed += 1

    async def progress_printer() -> None:
        t0 = time.perf_counter()
        while not stop.is_set():
            elapsed = time.perf_counter() - t0
            print(
                f"\r  [{elapsed:5.0f}s / {duration:.0f}s]  "
                f"completed={completed}  errors={errors}",
                end="", flush=True,
            )
            await asyncio.sleep(1)
        print()  # newline after progress

    t_start = time.perf_counter()
    # `async with` guarantees the connection pool is closed even if the phase is cancelled or
    # raises. The previous explicit `aclose()` at the end of the function was skipped on any early
    # exit, leaking sockets and file descriptors across the three phases of a run.
    async with httpx.AsyncClient(
        base_url=url,
        limits=httpx.Limits(
            max_connections=concurrency * 2,
            max_keepalive_connections=concurrency * 2,
        ),
    ) as client:
        workers = [
            asyncio.create_task(worker(client)) for _ in range(concurrency)
        ]
        progress_task = (
            asyncio.create_task(progress_printer()) if show_progress else None
        )

        try:
            await asyncio.sleep(duration)
        finally:
            stop.set()

        # Wait for in-flight requests to finish.
        _done, pending = await asyncio.wait(workers, timeout=timeout + 10)
        for t in pending:
            t.cancel()
        if progress_task:
            progress_task.cancel()
        # Await the cancelled tasks before the client is closed. Without this the tasks were left
        # to be finalized later, which produced "Task was destroyed but it is pending" warnings and
        # let a worker touch the connection pool after `aclose()`. `return_exceptions=True` keeps a
        # cancellation or a late failure from masking the phase result.
        cleanup = [*pending]
        if progress_task:
            cleanup.append(progress_task)
        if cleanup:
            await asyncio.gather(*cleanup, return_exceptions=True)
        if show_progress:
            # The progress printer may have been cancelled mid-line; terminate that line so the
            # next section does not start on top of it.
            print()

        t_end = time.perf_counter()

    # ── Compute aggregate stats ──
    ok = [r for r in results if r.error is None and r.ttft is not None]
    phase = PhaseResult(
        concurrency=concurrency,
        duration_cfg=duration,
        duration_actual=t_end - t_start,
        total_requests=len(results),
        successful=len(ok),
        failed=len(results) - len(ok),
        inferred_token_counts=sum(1 for r in ok if r.tokens_inferred),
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
    # `int(math.ceil(c * 1.5))` never grows for `c <= 0`, so the level-building loop below spun
    # forever appending the same value. Reject the input instead of hanging.
    if base_concurrency < 1:
        raise ValueError(
            f"base_concurrency must be at least 1, got {base_concurrency}"
        )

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

        # `if phase.ttft_p95` would render a genuine 0.0 s measurement as "N/A"; compare to None.
        ttft_str = f"{phase.ttft_p95:.3f}s" if phase.ttft_p95 is not None else "N/A"
        tps_str = f"{phase.tps_median:.1f}" if phase.tps_median is not None else "N/A"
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
    # `if main.tps_median:` hid a legitimate 0.0 result; `is not None` distinguishes
    # "measured zero" from "not measured".
    if main.tps_median is not None:
        print(f"   Per-request tok/s (median) : {main.tps_median:.1f}")
    if main.tps_mean is not None:
        print(f"   Per-request tok/s (mean)   : {main.tps_mean:.1f}")
    if main.tps_system is not None:
        print(f"   System tok/s (measured)    : {main.tps_system:,.0f}")
    if main.inferred_token_counts:
        # Throughput derived from SSE chunk counts is an approximation: one chunk is not
        # necessarily one token. Say so rather than presenting it as a measured figure.
        print(f"   Token counts inferred      : "
              f"{main.inferred_token_counts}/{main.successful} requests "
              f"(server sent no usable usage.completion_tokens; "
              f"throughput above is approximate)")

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
            # `if main.tps_system` would serialize a measured 0.0 as `null`, which reads as
            # "not measured" to whoever consumes the report. Compare against None throughout.
            "sustainable_tokens_per_sec": round(main.tps_system, 1)
            if main.tps_system is not None else None,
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
            if main.tps_median is not None else None,
            "per_request_tps_mean": round(main.tps_mean, 1)
            if main.tps_mean is not None else None,
            "system_tps": round(main.tps_system, 1)
            if main.tps_system is not None else None,
            "test_duration_actual_seconds": round(main.duration_actual, 1),
            # Consumers of this report need to know whether the throughput figures were read from
            # the server's usage accounting or inferred from SSE chunk counts.
            "requests_with_inferred_token_counts": main.inferred_token_counts,
            "token_counts_fully_measured": main.inferred_token_counts == 0,
        },
    }
    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)


# ── Main ─────────────────────────────────────────────────────────────────────

async def run_benchmark(args: argparse.Namespace) -> None:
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
    # `async with` closes the probe client on every path, including cancellation. The previous
    # code called `aclose()` twice on the failure path (once in `except`, once in `finally`).
    async with httpx.AsyncClient(base_url=url, timeout=30) as client:
        try:
            # Try /v1/models first
            if not model:
                try:
                    r = await client.get("/v1/models")
                    r.raise_for_status()
                    models = r.json().get("data", [])
                    if isinstance(models, list) and models:
                        first = models[0]
                        if isinstance(first, dict) and isinstance(first.get("id"), str):
                            model = first["id"]
                except Exception as exc:
                    # `except Exception: pass` hid the reason model auto-detection failed, so an
                    # authentication or routing problem surfaced later as a confusing error
                    # against a nameless model. Report it and continue, since the probe request
                    # below can still discover the model name.
                    print(f"  Model auto-detection via /v1/models failed: {exc}")
                    print("  Continuing; the model name will be read from the probe response.")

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
            body = r.json()
            resp_model = (
                body.get("model", model or "unknown")
                if isinstance(body, dict)
                else (model or "unknown")
            )
            if not model:
                model = resp_model
            print(f"  Connected. Model: {model}")
        except Exception as e:
            print(f"  FAILED: {e}")
            print("  Check your --url and ensure the server is running.")
            return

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
    # Validate here rather than letting a non-positive value reach `asyncio.wait([])` (which raises
    # "Set of Tasks/Futures is empty.") or the ramp-up loop (which never terminates). `parser.error`
    # exits with status 2 and prints usage, which is the right behaviour for a bad argument.
    if args.concurrency < 1:
        parser.error(f"--concurrency must be at least 1 (got {args.concurrency})")
    if args.duration < 1:
        parser.error(f"--duration must be at least 1 second (got {args.duration})")
    if args.max_tokens < 1:
        parser.error(f"--max-tokens must be at least 1 (got {args.max_tokens})")
    if args.timeout <= 0:
        parser.error(f"--timeout must be greater than zero (got {args.timeout})")
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
