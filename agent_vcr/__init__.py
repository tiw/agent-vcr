"""
AgentVCR - Record & Replay middleware for LLM API calls.

Provides a context manager that intercepts OpenAI chat completion calls,
allowing developers to record real responses and replay them instantly
in subsequent runs.
"""

from .agent_vcr import AgentVCR, VCRRecordNotFoundError

__all__ = ["AgentVCR", "VCRRecordNotFoundError"]
