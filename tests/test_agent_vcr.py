"""
Unit tests for AgentVCR.

Covers:
- Request hashing determinism and sensitivity
- Cassette storage read/write safety
- Context manager patch lifecycle
- RECORD / REPLAY / AUTO mode logic
- Edge cases (streaming, invalid mode, missing cassette)
- Object rehydration (ChatCompletion type fidelity)
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from openai.types.chat.chat_completion import ChatCompletion
from openai.resources.chat.completions import Completions

from agent_vcr import AgentVCR, VCRRecordNotFoundError
from agent_vcr.agent_vcr import _generate_request_hash, _CassetteStorage


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_cassette_path():
    """Yield a temporary file path for cassettes, cleaned up after the test."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.remove(path)


@pytest.fixture
def fake_chat_completion_dict() -> Dict[str, Any]:
    """Return a realistic ChatCompletion serialized dict for testing."""
    return {
        "id": "chatcmpl-test-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-4o-0613",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! How can I help you today?",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21},
    }


@pytest.fixture
def fake_chat_completion(fake_chat_completion_dict: Dict[str, Any]) -> ChatCompletion:
    """Return a real ChatCompletion Pydantic model instance."""
    return ChatCompletion.model_validate(fake_chat_completion_dict)


# ---------------------------------------------------------------------------
# Task 2: Hashing Utility Tests
# ---------------------------------------------------------------------------

class TestGenerateRequestHash:
    """Tests for _generate_request_hash determinism and sensitivity."""

    def test_identical_payloads_yield_same_hash(self):
        """Two identical kwargs must produce the exact same hash."""
        kwargs = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
        h1 = _generate_request_hash(kwargs)
        h2 = _generate_request_hash(kwargs)
        assert h1 == h2

    def test_dict_key_order_does_not_affect_hash(self):
        """Swapping dict key order must not change the hash."""
        kwargs_a = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.7,
        }
        kwargs_b = {
            "temperature": 0.7,
            "messages": [{"role": "user", "content": "hello"}],
            "model": "gpt-4o",
        }
        h1 = _generate_request_hash(kwargs_a)
        h2 = _generate_request_hash(kwargs_b)
        assert h1 == h2

    def test_max_tokens_is_ignored(self):
        """max_tokens must not be part of the hash."""
        kwargs_a = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
        kwargs_b = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 100,
        }
        h1 = _generate_request_hash(kwargs_a)
        h2 = _generate_request_hash(kwargs_b)
        assert h1 == h2

    def test_different_messages_yield_different_hashes(self):
        """Different message content must produce different hashes."""
        kwargs_a = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
        kwargs_b = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "goodbye"}],
        }
        h1 = _generate_request_hash(kwargs_a)
        h2 = _generate_request_hash(kwargs_b)
        assert h1 != h2

    def test_different_tools_yield_different_hashes(self):
        """Different tools must produce different hashes."""
        kwargs_a = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        }
        kwargs_b = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "get_stock"}}],
        }
        h1 = _generate_request_hash(kwargs_a)
        h2 = _generate_request_hash(kwargs_b)
        assert h1 != h2

    def test_temperature_affects_hash(self):
        """Different temperature values must produce different hashes."""
        kwargs_a = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.5,
        }
        kwargs_b = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.9,
        }
        h1 = _generate_request_hash(kwargs_a)
        h2 = _generate_request_hash(kwargs_b)
        assert h1 != h2

    def test_tools_included_when_present(self):
        """Tools must be part of the hash when provided."""
        kwargs_without = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
        kwargs_with = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "foo"}}],
        }
        h1 = _generate_request_hash(kwargs_without)
        h2 = _generate_request_hash(kwargs_with)
        assert h1 != h2


# ---------------------------------------------------------------------------
# Task 3: Storage Engine Tests
# ---------------------------------------------------------------------------

class TestCassetteStorage:
    """Tests for _CassetteStorage read/write safety."""

    def test_read_missing_file_returns_empty_dict(self, temp_cassette_path: str):
        """Loading a non-existent cassette must return an empty dict."""
        # Use a path that does not exist
        storage = _CassetteStorage(temp_cassette_path + ".does_not_exist")
        data = storage._load()
        assert data == {}

    def test_read_empty_file_returns_empty_dict(self, temp_cassette_path: str):
        """Loading an empty file must return an empty dict."""
        Path(temp_cassette_path).write_text("", encoding="utf-8")
        storage = _CassetteStorage(temp_cassette_path)
        data = storage._load()
        assert data == {}

    def test_read_whitespace_only_file_returns_empty_dict(self, temp_cassette_path: str):
        """Loading a whitespace-only file must return an empty dict."""
        Path(temp_cassette_path).write_text("   \n\n  ", encoding="utf-8")
        storage = _CassetteStorage(temp_cassette_path)
        data = storage._load()
        assert data == {}

    def test_write_and_read_roundtrip(self, temp_cassette_path: str):
        """Storing and then retrieving an entry must preserve data."""
        storage = _CassetteStorage(temp_cassette_path)
        storage.set("hash123", {"model": "gpt-4"}, {"id": "resp1"})

        # Reload from disk via a new instance to verify persistence
        storage2 = _CassetteStorage(temp_cassette_path)
        entry = storage2.get("hash123")
        assert entry is not None
        assert entry["request"]["model"] == "gpt-4"
        assert entry["response"]["id"] == "resp1"

    def test_overwrite_existing_entry(self, temp_cassette_path: str):
        """Writing the same hash twice must keep the latest value."""
        storage = _CassetteStorage(temp_cassette_path)
        storage.set("hash123", {"model": "gpt-4"}, {"id": "resp1"})
        storage.set("hash123", {"model": "gpt-3.5"}, {"id": "resp2"})

        entry = storage.get("hash123")
        assert entry["request"]["model"] == "gpt-3.5"
        assert entry["response"]["id"] == "resp2"

    def test_cassette_json_structure(self, temp_cassette_path: str):
        """The saved JSON must follow the expected top-level schema."""
        storage = _CassetteStorage(temp_cassette_path)
        storage.set("abc", {"model": "gpt-4"}, {"id": "r1"})

        raw = json.loads(Path(temp_cassette_path).read_text(encoding="utf-8"))
        assert "abc" in raw
        assert set(raw["abc"].keys()) == {"request", "response"}


# ---------------------------------------------------------------------------
# Task 4 & 5: Context Manager & Mode Logic Tests
# ---------------------------------------------------------------------------

class TestAgentVCRModes:
    """Tests for AgentVCR context manager and mode behavior."""

    def test_record_mode_calls_api_and_saves(self, temp_cassette_path: str, fake_chat_completion: ChatCompletion):
        """RECORD mode must call the real API and persist the response."""
        with patch.object(Completions, "create", return_value=fake_chat_completion) as mock_create:
            with AgentVCR(mode="record", cassette_path=temp_cassette_path):
                # Simulate a call as the OpenAI client would make it
                result = Completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": "hello"}],
                )

        mock_create.assert_called_once()
        assert isinstance(result, ChatCompletion)
        assert result.id == "chatcmpl-test-123"

        # Verify cassette was written
        storage = _CassetteStorage(temp_cassette_path)
        # There should be exactly one entry
        data = storage._load()
        assert len(data) == 1
        entry = list(data.values())[0]
        assert entry["response"]["id"] == "chatcmpl-test-123"

    def test_replay_mode_returns_cached_response(self, temp_cassette_path: str, fake_chat_completion_dict: Dict[str, Any]):
        """REPLAY mode must return a rehydrated ChatCompletion without calling the API."""
        request_params = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
        request_hash = _generate_request_hash(request_params)

        # Pre-seed the cassette
        storage = _CassetteStorage(temp_cassette_path)
        storage.set(request_hash, request_params, fake_chat_completion_dict)

        with patch.object(Completions, "create") as mock_create:
            with AgentVCR(mode="replay", cassette_path=temp_cassette_path):
                result = Completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": "hello"}],
                )

        mock_create.assert_not_called()
        assert isinstance(result, ChatCompletion)
        assert result.id == "chatcmpl-test-123"
        assert result.choices[0].message.content == "Hello! How can I help you today?"

    def test_replay_mode_raises_when_missing(self, temp_cassette_path: str):
        """REPLAY mode must raise VCRRecordNotFoundError for unknown requests."""
        with patch.object(Completions, "create") as mock_create:
            with AgentVCR(mode="replay", cassette_path=temp_cassette_path):
                with pytest.raises(VCRRecordNotFoundError):
                    Completions.create(
                        model="gpt-4o",
                        messages=[{"role": "user", "content": "unknown request"}],
                    )
        mock_create.assert_not_called()

    def test_auto_mode_replays_when_available(self, temp_cassette_path: str, fake_chat_completion_dict: Dict[str, Any]):
        """AUTO mode must replay if the cassette exists."""
        request_params = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "cached"}],
        }
        request_hash = _generate_request_hash(request_params)

        storage = _CassetteStorage(temp_cassette_path)
        storage.set(request_hash, request_params, fake_chat_completion_dict)

        with patch.object(Completions, "create") as mock_create:
            with AgentVCR(mode="auto", cassette_path=temp_cassette_path):
                result = Completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": "cached"}],
                )

        mock_create.assert_not_called()
        assert isinstance(result, ChatCompletion)

    def test_auto_mode_records_when_missing(self, temp_cassette_path: str, fake_chat_completion: ChatCompletion):
        """AUTO mode must fall back to recording if the cassette is missing."""
        with patch.object(Completions, "create", return_value=fake_chat_completion) as mock_create:
            with AgentVCR(mode="auto", cassette_path=temp_cassette_path):
                result = Completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": "new request"}],
                )

        mock_create.assert_called_once()
        assert isinstance(result, ChatCompletion)

        # Verify it was saved
        storage = _CassetteStorage(temp_cassette_path)
        data = storage._load()
        assert len(data) == 1

    def test_patch_cleaned_up_on_exit(self, temp_cassette_path: str):
        """The monkey patch must be removed when exiting the context."""
        original = Completions.create

        with AgentVCR(mode="replay", cassette_path=temp_cassette_path):
            assert Completions.create is not original

        assert Completions.create is original

    def test_patch_cleaned_up_on_exception(self, temp_cassette_path: str):
        """The monkey patch must be removed even if an exception occurs."""
        original = Completions.create

        with pytest.raises(RuntimeError):
            with AgentVCR(mode="replay", cassette_path=temp_cassette_path):
                assert Completions.create is not original
                raise RuntimeError("boom")

        assert Completions.create is original


# ---------------------------------------------------------------------------
# Task 6: Edge Cases & Validation Tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Tests for edge cases and validation."""

    def test_streaming_raises_not_implemented(self, temp_cassette_path: str):
        """Passing stream=True must raise NotImplementedError."""
        with patch.object(Completions, "create"):
            with AgentVCR(mode="replay", cassette_path=temp_cassette_path):
                with pytest.raises(NotImplementedError, match="Streaming is not supported"):
                    Completions.create(
                        model="gpt-4o",
                        messages=[{"role": "user", "content": "hello"}],
                        stream=True,
                    )

    def test_stream_false_is_accepted(self, temp_cassette_path: str, fake_chat_completion_dict: Dict[str, Any]):
        """stream=False must be accepted and not stored."""
        request_params = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
        request_hash = _generate_request_hash(request_params)

        storage = _CassetteStorage(temp_cassette_path)
        storage.set(request_hash, request_params, fake_chat_completion_dict)

        with patch.object(Completions, "create") as mock_create:
            with AgentVCR(mode="replay", cassette_path=temp_cassette_path):
                result = Completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": "hello"}],
                    stream=False,
                )

        mock_create.assert_not_called()
        assert isinstance(result, ChatCompletion)

    def test_invalid_mode_raises_value_error(self):
        """An unsupported mode string must raise ValueError on initialization."""
        with pytest.raises(ValueError, match="Invalid mode"):
            AgentVCR(mode="invalid", cassette_path="/tmp/foo.json")

    def test_mode_case_insensitive(self, temp_cassette_path: str):
        """Mode strings should be case-insensitive."""
        # Upper-case RECORD should work
        vcr = AgentVCR(mode="RECORD", cassette_path=temp_cassette_path)
        assert vcr.mode == "record"

    def test_nested_contexts_do_not_corrupt_original(self, temp_cassette_path: str, fake_chat_completion: ChatCompletion):
        """Nested AgentVCR contexts must each restore the correct original method."""
        original = Completions.create

        with patch.object(Completions, "create", return_value=fake_chat_completion):
            with AgentVCR(mode="record", cassette_path=temp_cassette_path + "_outer"):
                outer_intercepted = Completions.create
                with AgentVCR(mode="record", cassette_path=temp_cassette_path + "_inner"):
                    inner_intercepted = Completions.create
                # After inner exits, we should be back to outer's interceptor
                assert Completions.create is outer_intercepted
            # After outer exits, we should be back to the patched original (the fake)
            assert Completions.create is not original
            assert Completions.create is not outer_intercepted

        # After all patches are done, we must be back to the true original
        assert Completions.create is original

    def test_rehydrated_response_has_correct_types(self, temp_cassette_path: str, fake_chat_completion_dict: Dict[str, Any]):
        """A replayed response must be a real ChatCompletion with proper nested types."""
        request_params = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
        request_hash = _generate_request_hash(request_params)

        storage = _CassetteStorage(temp_cassette_path)
        storage.set(request_hash, request_params, fake_chat_completion_dict)

        with patch.object(Completions, "create"):
            with AgentVCR(mode="replay", cassette_path=temp_cassette_path):
                result = Completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": "hello"}],
                )

        assert isinstance(result, ChatCompletion)
        assert result.object == "chat.completion"
        assert result.choices[0].message.role == "assistant"
        assert result.usage.total_tokens == 21

    def test_cassette_directory_created_automatically(self, temp_cassette_path: str, fake_chat_completion: ChatCompletion):
        """AgentVCR must create parent directories for the cassette if needed."""
        nested_path = os.path.join(temp_cassette_path + "_dir", "sub", "cassette.json")
        try:
            with patch.object(Completions, "create", return_value=fake_chat_completion):
                with AgentVCR(mode="record", cassette_path=nested_path):
                    Completions.create(
                        model="gpt-4o",
                        messages=[{"role": "user", "content": "hello"}],
                    )
            assert os.path.exists(nested_path)
        finally:
            if os.path.exists(nested_path):
                os.remove(nested_path)
            parent = os.path.dirname(nested_path)
            if os.path.exists(parent):
                import shutil
                shutil.rmtree(parent)
