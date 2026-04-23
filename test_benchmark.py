import json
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


if __name__ == "__main__":
    unittest.main()
