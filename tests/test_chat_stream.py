import importlib
import json
import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _load_chat_module():
    os.environ.setdefault("OPENAI_API_KEY", "test-key")
    chat_module = importlib.import_module("routes.chat")
    return importlib.reload(chat_module)


def _build_test_client(chat_module):
    app = FastAPI()
    app.include_router(chat_module.router)
    return TestClient(app)


def _parse_sse_events(raw_text: str) -> list[dict]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue

        event_name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])

        events.append({"event": event_name, "data": data})

    return events


def _make_chunk(content: str):
    return type(
        "Chunk",
        (),
        {
            "choices": [
                type(
                    "Choice",
                    (),
                    {
                        "delta": type("Delta", (), {"content": content})()
                    },
                )()
            ]
        },
    )()


class ChatStreamTests(unittest.TestCase):
    def setUp(self):
        self.original_base_url = os.environ.get("BOOKSNAP_API_BASE_URL")
        self.chat_module = _load_chat_module()
        self.chat_module.user_histories.clear()
        self.client = _build_test_client(self.chat_module)

    def tearDown(self):
        if self.original_base_url is None:
            os.environ.pop("BOOKSNAP_API_BASE_URL", None)
        else:
            os.environ["BOOKSNAP_API_BASE_URL"] = self.original_base_url

    def test_booksnap_base_url_comes_from_env(self):
        os.environ["BOOKSNAP_API_BASE_URL"] = "http://example.com/"
        self.assertEqual(
            self.chat_module._get_booksnap_api_base_url(),
            "http://example.com",
        )

    def test_chat_stream_success_emits_chunk_and_done_events(self):
        book_cards = [{"title": "Book A", "bookId": 1, "bookImageUrl": "img"}]
        stream_chunks = [_make_chunk("Hel"), _make_chunk("lo")]

        with patch.object(
            self.chat_module,
            "_prepare_chat_context",
            return_value=([{"role": "user", "content": "recommend"}], book_cards),
        ), patch.object(
            self.chat_module.client.chat.completions,
            "create",
            return_value=iter(stream_chunks),
        ) as mocked_create:
            response = self.client.post(
                "/chat/stream",
                json={
                    "user_id": "user-1",
                    "user_name": "tester",
                    "message": "recommend",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])

        events = _parse_sse_events(response.text)
        self.assertEqual(
            events,
            [
                {"event": "chunk", "data": {"content": "Hel"}},
                {"event": "chunk", "data": {"content": "lo"}},
                {
                    "event": "done",
                    "data": {
                        "message": "Hello",
                        "books": book_cards,
                    },
                },
            ],
        )

        mocked_create.assert_called_once_with(
            model="gpt-4o",
            messages=[{"role": "user", "content": "recommend"}],
            stream=True,
        )
        self.assertEqual(
            self.chat_module.user_histories["user-1"][-1],
            {"role": "assistant", "content": "Hello"},
        )

    def test_chat_stream_error_emits_error_and_done_events(self):
        with patch.object(
            self.chat_module,
            "_prepare_chat_context",
            side_effect=ValueError("test error"),
        ):
            response = self.client.post(
                "/chat/stream",
                json={
                    "user_id": "user-2",
                    "user_name": "tester",
                    "message": "error case",
                },
            )

        self.assertEqual(response.status_code, 200)
        events = _parse_sse_events(response.text)
        self.assertEqual(
            events,
            [
                {"event": "error", "data": {"message": "test error", "books": []}},
                {"event": "done", "data": {"message": "test error", "books": []}},
            ],
        )

    def test_chat_stream_empty_context_emits_error_and_done_events(self):
        with patch.object(
            self.chat_module,
            "_prepare_chat_context",
            return_value=([], []),
        ):
            response = self.client.post(
                "/chat/stream",
                json={
                    "user_id": "user-3",
                    "user_name": "tester",
                    "message": "empty case",
                },
            )

        self.assertEqual(response.status_code, 200)
        events = _parse_sse_events(response.text)
        self.assertEqual(events[0]["event"], "error")
        self.assertEqual(events[1]["event"], "done")
        self.assertEqual(events[0]["data"], events[1]["data"])


if __name__ == "__main__":
    unittest.main()
