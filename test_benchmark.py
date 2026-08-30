import argparse
import json
import os
import tempfile
import unittest

import benchmark


class _FakeStreamResponse:
    def __init__(self, lines: list[str], status_code: int = 200) -> None:
        self._lines = lines
        self.status_code = status_code

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeClient:
    def __init__(self, response: _FakeStreamResponse) -> None:
        self._response = response

    def stream(self, *args, **kwargs):
        return self._response


class StreamingRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_reasoning_content_counts_as_stream_activity(self) -> None:
        lines = [
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": None,
                            }
                        }
                    ],
                    "usage": None,
                }
            ),
            "data: "
            + json.dumps(
                {
                    "choices": [{"delta": {"reasoning_content": "1"}}],
                    "usage": None,
                }
            ),
            "data: "
            + json.dumps(
                {
                    "choices": [{"delta": {"reasoning_content": " + 1"}}],
                    "usage": None,
                }
            ),
            "data: "
            + json.dumps(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 32,
                        "total_tokens": 37,
                    },
                }
            ),
            "data: [DONE]",
        ]

        result = await benchmark.streaming_request(
            client=_FakeClient(_FakeStreamResponse(lines)),
            model="zai-org/GLM-5-FP8",
            prompt="What is 1+1?",
            max_tokens=32,
            timeout=10,
        )

        self.assertIsNone(result.error)
        self.assertIsNotNone(result.ttft)
        self.assertEqual(result.output_tokens, 32)
        self.assertGreater(result.tps or 0, 0)
        # The count came from `usage.completion_tokens`, so it must not be flagged as inferred.
        self.assertFalse(result.tokens_inferred)


def _sse(payload: object) -> str:
    """Render one SSE `data:` line carrying `payload` as JSON."""
    return "data: " + json.dumps(payload)


class MalformedStreamTests(unittest.IsolatedAsyncioTestCase):
    """A malformed event must never raise out of `streaming_request`.

    Every payload below crashed the caller before this change. Because `worker()` had no exception
    handling, the crash killed the worker task outright: the run continued at a silently lower
    concurrency than it reported, and still declared a capacity figure at the configured level.
    These are the exact shapes an OpenAI-compatible server can legitimately emit (explicit JSON
    nulls) or emit under a bug (wrong types).
    """

    async def _run(self, lines: list[str]) -> benchmark.RequestMetrics:
        return await benchmark.streaming_request(
            client=_FakeClient(_FakeStreamResponse(lines)),
            model="zai-org/GLM-5-FP8",
            prompt="What is 1+1?",
            max_tokens=32,
            timeout=10,
        )

    async def test_malformed_events_are_skipped_without_error(self) -> None:
        cases: dict[str, object] = {
            "delta is an explicit JSON null": {"choices": [{"delta": None}]},
            "delta is a string": {"choices": [{"delta": "text"}]},
            "choices[0] is a list": {"choices": [[]]},
            "choices[0] is a string": {"choices": ["nope"]},
            "choices is an object": {"choices": {"0": {"delta": {"content": "x"}}}},
            "choices is an explicit null": {"choices": None},
            "usage is an integer": {"choices": [], "usage": 7},
            "usage is a string": {"choices": [], "usage": "none"},
            "completion_tokens is a string": {
                "choices": [],
                "usage": {"completion_tokens": "32"},
            },
            "completion_tokens is a float": {
                "choices": [],
                "usage": {"completion_tokens": 32.5},
            },
            "completion_tokens is negative": {
                "choices": [],
                "usage": {"completion_tokens": -1},
            },
            "completion_tokens is a bool": {
                "choices": [],
                "usage": {"completion_tokens": True},
            },
            "event is a bare list": [1, 2, 3],
            "event is a bare string": "surprise",
            "event is a bare number": 12,
        }

        for description, payload in cases.items():
            with self.subTest(case=description):
                lines = [
                    _sse({"choices": [{"delta": {"content": "hi"}}]}),
                    _sse(payload),
                    "data: [DONE]",
                ]
                result = await self._run(lines)

                self.assertIsNone(
                    result.error,
                    f"{description} must not fail the request: {result.error}",
                )
                # The one well-formed content chunk still has to be counted.
                self.assertIsNotNone(result.ttft)
                self.assertEqual(result.output_tokens, 1)

    async def test_missing_usage_marks_token_count_as_inferred(self) -> None:
        lines = [
            _sse({"choices": [{"delta": {"content": "a"}}]}),
            _sse({"choices": [{"delta": {"content": "b"}}]}),
            "data: [DONE]",
        ]

        result = await self._run(lines)

        self.assertIsNone(result.error)
        self.assertEqual(result.output_tokens, 2)
        # Chunk counts are not token counts; the flag is what keeps the report honest.
        self.assertTrue(result.tokens_inferred)

    async def test_non_data_and_blank_lines_are_ignored(self) -> None:
        lines = [
            "",
            ": keep-alive comment",
            "event: message",
            _sse({"choices": [{"delta": {"content": "a"}}]}),
            "data: {not json",
            "data: [DONE]",
        ]

        result = await self._run(lines)

        self.assertIsNone(result.error)
        self.assertEqual(result.output_tokens, 1)

    async def test_oversized_line_is_reported_as_a_request_error(self) -> None:
        # A server that never terminates a line would otherwise make the client buffer without
        # bound. The request fails; the process stays alive.
        lines = ["data: " + "x" * (benchmark.MAX_SSE_LINE_BYTES + 1)]

        result = await self._run(lines)

        self.assertIsNotNone(result.error)
        self.assertIn("SSE line exceeded", result.error or "")

    async def test_http_error_is_captured_not_raised(self) -> None:
        result = await benchmark.streaming_request(
            client=_FakeClient(_FakeStreamResponse([], status_code=503)),
            model="zai-org/GLM-5-FP8",
            prompt="What is 1+1?",
            max_tokens=32,
            timeout=10,
        )

        self.assertIsNotNone(result.error)
        self.assertEqual(result.output_tokens, 0)


class ExtractionHelperTests(unittest.TestCase):
    def test_extract_stream_text_rejects_non_mappings(self) -> None:
        for value in (None, "text", 5, [], [{"content": "x"}], True):
            with self.subTest(value=value):
                self.assertEqual(benchmark.extract_stream_text(value), "")

    def test_extract_stream_text_prefers_first_populated_field(self) -> None:
        self.assertEqual(
            benchmark.extract_stream_text(
                {"content": "", "reasoning_content": "r", "reasoning": "x"}
            ),
            "r",
        )
        self.assertEqual(
            benchmark.extract_stream_text({"content": "c", "reasoning_content": "r"}),
            "c",
        )

    def test_extract_completion_tokens_accepts_only_integer_counts(self) -> None:
        self.assertEqual(
            benchmark.extract_completion_tokens({"completion_tokens": 0}), 0
        )
        self.assertEqual(
            benchmark.extract_completion_tokens({"completion_tokens": 32}), 32
        )
        for usage in (
            None,
            7,
            "none",
            [],
            {},
            {"completion_tokens": None},
            {"completion_tokens": "32"},
            {"completion_tokens": 32.5},
            {"completion_tokens": -1},
            {"completion_tokens": True},
        ):
            with self.subTest(usage=usage):
                self.assertIsNone(benchmark.extract_completion_tokens(usage))


class ArgumentValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_positive_concurrency_is_rejected(self) -> None:
        # `asyncio.wait` raises on an empty task set, so this used to surface as an opaque
        # ValueError from deep inside the phase instead of naming the bad argument.
        for concurrency in (0, -1):
            with self.subTest(concurrency=concurrency):
                with self.assertRaises(ValueError):
                    await benchmark.run_load_test(
                        url="http://localhost:8000",
                        model=None,
                        concurrency=concurrency,
                        duration=1,
                        max_tokens=8,
                        timeout=1,
                    )

    async def test_non_positive_duration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            await benchmark.run_load_test(
                url="http://localhost:8000",
                model=None,
                concurrency=1,
                duration=0,
                max_tokens=8,
                timeout=1,
            )

    async def test_non_positive_base_concurrency_is_rejected(self) -> None:
        # The ramp-up level builder looped forever for these values.
        for base in (0, -5):
            with self.subTest(base_concurrency=base):
                with self.assertRaises(ValueError):
                    await benchmark.find_max_concurrency(
                        url="http://localhost:8000",
                        model=None,
                        base_concurrency=base,
                        max_tokens=8,
                        timeout=1,
                    )


class ReportTests(unittest.TestCase):
    def test_measured_zero_is_not_serialized_as_missing(self) -> None:
        # A measured 0.0 and "never measured" are different facts; the falsy checks that used to
        # guard these fields collapsed both into JSON null.
        phase = benchmark.PhaseResult(
            concurrency=1,
            duration_cfg=1,
            duration_actual=1,
            total_requests=1,
            successful=1,
            failed=0,
            ttft_p50=0.0,
            ttft_p95=0.0,
            tps_median=0.0,
            tps_mean=0.0,
            tps_system=0.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "report.json")
            args = argparse.Namespace(
                concurrency=1,
                duration=1,
                max_tokens=8,
                ignore_eos=False,
            )
            benchmark.save_report(
                phase, 1, "test-model", "http://localhost:8000", args, True, out
            )
            with open(out, encoding="utf-8") as handle:
                report = json.load(handle)

        self.assertEqual(
            report["capacity_declaration"]["sustainable_tokens_per_sec"], 0.0
        )
        self.assertEqual(report["detailed_stats"]["per_request_tps_median"], 0.0)
        self.assertEqual(report["detailed_stats"]["per_request_tps_mean"], 0.0)
        self.assertEqual(report["detailed_stats"]["system_tps"], 0.0)
        self.assertTrue(report["detailed_stats"]["token_counts_fully_measured"])

    def test_inferred_token_counts_are_disclosed(self) -> None:
        phase = benchmark.PhaseResult(
            concurrency=1,
            duration_cfg=1,
            duration_actual=1,
            total_requests=4,
            successful=4,
            failed=0,
            tps_median=21.0,
            tps_system=84.0,
            inferred_token_counts=3,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "report.json")
            args = argparse.Namespace(
                concurrency=1,
                duration=1,
                max_tokens=8,
                ignore_eos=False,
            )
            benchmark.save_report(
                phase, 1, "test-model", "http://localhost:8000", args, True, out
            )
            with open(out, encoding="utf-8") as handle:
                report = json.load(handle)

        self.assertEqual(
            report["detailed_stats"]["requests_with_inferred_token_counts"], 3
        )
        self.assertFalse(report["detailed_stats"]["token_counts_fully_measured"])


if __name__ == "__main__":
    unittest.main()
