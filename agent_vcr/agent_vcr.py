"""
AgentVCR Core Implementation

This module provides the AgentVCR context manager for intercepting OpenAI
chat completion API calls to enable record-and-replay functionality.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from unittest.mock import patch

from openai.types.chat.chat_completion import ChatCompletion


class VCRRecordNotFoundError(Exception):
    """Raised when a replay request cannot find a matching recorded cassette entry."""

    pass


def _generate_request_hash(kwargs: Dict[str, Any]) -> str:
    """
    Generate a deterministic SHA-256 hash of the request parameters.

    The hash includes semantic parameters that affect the LLM response:
    - model
    - messages (exact content and roles)
    - tools / functions (if any)
    - temperature, top_p (if provided)

    The hash intentionally ignores:
    - max_tokens (doesn't affect prompt semantics)
    - Non-deterministic metadata

    Args:
        kwargs: The keyword arguments passed to the OpenAI chat.completions.create call.

    Returns:
        A hexadecimal SHA-256 hash string.
    """
    # Extract only the parameters that affect the semantic meaning of the request
    hash_params = {}

    # Core parameters that define the request
    for key in ["model", "messages", "tools", "tool_choice", "functions", "function_call"]:
        if key in kwargs:
            hash_params[key] = kwargs[key]

    # Generation parameters that affect output distribution
    for key in ["temperature", "top_p", "presence_penalty", "frequency_penalty", "seed"]:
        if key in kwargs:
            hash_params[key] = kwargs[key]

    # Serialize deterministically: sort keys, no extra whitespace, ensure ASCII
    serialized = json.dumps(hash_params, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    # Compute SHA-256 hash
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class _CassetteStorage:
    """
    Handles reading and writing cassette JSON files safely.

    A cassette file is a JSON object where each key is a request hash
    and each value is an object containing 'request' and 'response'.
    """

    def __init__(self, cassette_path: str):
        """
        Initialize the storage engine with a path to the cassette file.

        Args:
            cassette_path: Path to the JSON cassette file.
        """
        self.cassette_path = Path(cassette_path)
        self._data: Optional[Dict[str, Any]] = None

    def _load(self) -> Dict[str, Any]:
        """
        Load the cassette data from disk.

        Handles:
        - Missing file (returns empty dict)
        - Empty file (returns empty dict)
        - Invalid JSON (raises json.JSONDecodeError)

        Returns:
            A dictionary of recorded cassette entries.
        """
        if self._data is not None:
            return self._data

        if not self.cassette_path.exists():
            self._data = {}
            return self._data

        content = self.cassette_path.read_text(encoding="utf-8").strip()
        if not content:
            self._data = {}
            return self._data

        self._data = json.loads(content)
        return self._data

    def _save(self, data: Dict[str, Any]) -> None:
        """
        Save the cassette data to disk atomically.

        Writes to a temporary file first, then renames to avoid
        corrupting the cassette if the process crashes mid-write.

        Args:
            data: The cassette dictionary to persist.
        """
        # Ensure parent directory exists
        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)

        # Write to temp file then rename for atomicity
        temp_path = self.cassette_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        temp_path.replace(self.cassette_path)

    def get(self, request_hash: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a cassette entry by request hash.

        Args:
            request_hash: The SHA-256 hash of the request parameters.

        Returns:
            The cassette entry dict with 'request' and 'response', or None.
        """
        data = self._load()
        return data.get(request_hash)

    def set(self, request_hash: str, request: Dict[str, Any], response: Dict[str, Any]) -> None:
        """
        Store a new cassette entry and persist to disk.

        Args:
            request_hash: The SHA-256 hash of the request parameters.
            request: The original request parameters dict.
            response: The serialized response dict from the API.
        """
        data = self._load()
        data[request_hash] = {"request": request, "response": response}
        self._save(data)
        # Update in-memory cache
        self._data = data


class AgentVCR:
    """
    Context manager that intercepts OpenAI chat completion calls for record/replay.

    Usage:
        with AgentVCR(mode="auto", cassette_path="./cassettes/agent.json"):
            response = client.chat.completions.create(...)
    """

    def __init__(self, mode: str, cassette_path: str):
        """
        Initialize AgentVCR.

        Args:
            mode: One of "record", "replay", or "auto".
            cassette_path: Path to the JSON cassette file.

        Raises:
            ValueError: If mode is not one of the supported values.
        """
        mode_lower = mode.lower()
        if mode_lower not in ("record", "replay", "auto"):
            raise ValueError(f"Invalid mode '{mode}'. Must be one of: record, replay, auto.")

        self.mode = mode_lower
        self.cassette_path = cassette_path
        self._storage = _CassetteStorage(cassette_path)
        self._original_create: Optional[Callable[..., Any]] = None
        self._patch = None

    def _intercept_create(self, original_create: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """
        The interceptor method that replaces Completions.create inside the context.

        Args:
            original_create: The real Completions.create method.
            *args: Positional arguments passed to create.
            **kwargs: Keyword arguments passed to create.

        Returns:
            A ChatCompletion object (either real or replayed).

        Raises:
            NotImplementedError: If stream=True is requested.
            VCRRecordNotFoundError: In replay mode if no matching cassette is found.
        """
        # Streaming is not supported in MVP
        if kwargs.get("stream") is True:
            raise NotImplementedError("Streaming is not supported in AgentVCR MVP")

        # Normalize request parameters for storage (remove stream=False if present)
        request_params = dict(kwargs)
        if request_params.get("stream") is False:
            del request_params["stream"]

        request_hash = _generate_request_hash(request_params)

        if self.mode == "record":
            return self._handle_record(original_create, request_hash, request_params, *args, **kwargs)

        if self.mode == "replay":
            return self._handle_replay(request_hash)

        # mode == "auto"
        try:
            return self._handle_replay(request_hash)
        except VCRRecordNotFoundError:
            return self._handle_record(original_create, request_hash, request_params, *args, **kwargs)

    def _handle_record(
        self,
        original_create: Callable[..., Any],
        request_hash: str,
        request_params: Dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> ChatCompletion:
        """
        Call the real API, serialize the response, and save to cassette.

        Args:
            original_create: The real Completions.create method.
            request_hash: The hash of the request parameters.
            request_params: The normalized request parameters for storage.
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            The real ChatCompletion response from the API.
        """
        # Call the real API
        response = original_create(*args, **kwargs)

        # Serialize the Pydantic model to a dict
        response_dict = response.model_dump()

        # Persist to cassette
        self._storage.set(request_hash, request_params, response_dict)

        return response

    def _handle_replay(self, request_hash: str) -> ChatCompletion:
        """
        Look up the request hash in the cassette and return the rehydrated response.

        Args:
            request_hash: The hash of the request parameters.

        Returns:
            A ChatCompletion object reconstructed from the cached JSON.

        Raises:
            VCRRecordNotFoundError: If no matching cassette entry exists.
        """
        entry = self._storage.get(request_hash)
        if entry is None:
            raise VCRRecordNotFoundError(
                f"No cassette record found for request hash {request_hash}. "
                f"Run with mode='record' or mode='auto' to capture this request."
            )

        response_dict = entry["response"]

        # Rehydrate the dict back into a proper ChatCompletion Pydantic model
        return ChatCompletion.model_validate(response_dict)

    def __enter__(self) -> "AgentVCR":
        """
        Enter the context manager and activate the monkey patch.

        Patches openai.resources.chat.completions.Completions.create so that
        all calls within this context are intercepted.
        """
        from openai.resources.chat.completions import Completions

        self._original_create = Completions.create

        # Define the replacement function that captures `self` (the AgentVCR instance)
        # and the original create method
        def _patched_create(*args: Any, **kwargs: Any) -> Any:
            return self._intercept_create(self._original_create, *args, **kwargs)

        # Apply the patch
        self._patch = patch.object(Completions, "create", _patched_create)
        self._patch.start()

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Exit the context manager and restore the original method.

        The patch is always stopped, even if an exception occurred inside the context.
        """
        if self._patch is not None:
            self._patch.stop()
            self._patch = None
        self._original_create = None
