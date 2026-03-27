"""
Custom Tracing Decorators for LLM Applications

Provides a unified tracing interface that works with:
1. LangSmith (when LANGCHAIN_TRACING_V2=true and API key is set)
2. Local JSON file logging (fallback for environments without LangSmith)

Usage:
    from trace_decorator import traceable, TraceManager

    manager = TraceManager()

    @traceable(manager, name="classify_note", run_type="chain")
    def classify_note(note: str) -> dict:
        # Your LLM logic here
        return {"category": "Emergency", "confidence": 0.95}
"""

import functools
import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generator, Optional


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class RunRecord:
    """A single run (step) in a trace."""

    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str = ""
    parent_run_id: Optional[str] = None
    name: str = ""
    run_type: str = "chain"  # chain, llm, tool, retriever, prompt, parser
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    start_time: str = ""
    end_time: str = ""
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    token_usage: Optional[dict[str, int]] = None
    children: list["RunRecord"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary, handling nested children."""
        data = asdict(self)
        data["children"] = [child.to_dict() for child in self.children]
        return data


@dataclass
class Trace:
    """A complete trace representing one end-to-end execution."""

    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    project: str = "default"
    root_run: Optional[RunRecord] = None
    start_time: str = ""
    end_time: str = ""
    total_duration_ms: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.root_run:
            data["root_run"] = self.root_run.to_dict()
        return data


# ---------------------------------------------------------------------------
# Trace backends
# ---------------------------------------------------------------------------

class TraceBackend:
    """Base class for trace storage backends."""

    def save_trace(self, trace: Trace) -> None:
        raise NotImplementedError

    def save_feedback(self, run_id: str, feedback: dict[str, Any]) -> None:
        raise NotImplementedError


class LocalJsonBackend(TraceBackend):
    """Stores traces as JSON files on the local filesystem."""

    def __init__(self, output_dir: str = "./traces") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_trace(self, trace: Trace) -> None:
        """Save a trace as a JSON file."""
        filepath = self.output_dir / f"trace_{trace.trace_id[:8]}_{_timestamp_slug()}.json"
        with open(filepath, "w") as f:
            json.dump(trace.to_dict(), f, indent=2, default=str)
        print(f"[LocalTrace] Saved trace to {filepath}")

    def save_feedback(self, run_id: str, feedback: dict[str, Any]) -> None:
        """Save feedback linked to a run."""
        filepath = self.output_dir / f"feedback_{run_id[:8]}_{_timestamp_slug()}.json"
        with open(filepath, "w") as f:
            json.dump({"run_id": run_id, "feedback": feedback}, f, indent=2)
        print(f"[LocalTrace] Saved feedback to {filepath}")


class LangSmithBackend(TraceBackend):
    """
    Sends traces to LangSmith.

    In production, this would use the langsmith SDK. Here we provide the
    integration pattern -- actual calls are stubbed since we cannot assume
    the user has a LangSmith account.
    """

    def __init__(self, api_key: Optional[str] = None, project: str = "default") -> None:
        self.api_key = api_key or os.environ.get("LANGCHAIN_API_KEY", "")
        self.project = project
        self._available = bool(self.api_key)
        if self._available:
            print(f"[LangSmith] Connected to project: {self.project}")
        else:
            print("[LangSmith] No API key found. Traces will not be sent.")

    def save_trace(self, trace: Trace) -> None:
        """Send trace to LangSmith API."""
        if not self._available:
            print("[LangSmith] Skipping -- no API key configured")
            return
        # In production:
        # from langsmith import Client
        # client = Client(api_key=self.api_key)
        # client.create_run(...)
        print(f"[LangSmith] Would send trace {trace.trace_id} to project {self.project}")

    def save_feedback(self, run_id: str, feedback: dict[str, Any]) -> None:
        """Send feedback to LangSmith API."""
        if not self._available:
            return
        # In production:
        # client.create_feedback(run_id=run_id, key=..., score=..., comment=...)
        print(f"[LangSmith] Would send feedback for run {run_id}")


# ---------------------------------------------------------------------------
# Trace manager
# ---------------------------------------------------------------------------

class TraceManager:
    """
    Central manager for creating and tracking traces.

    Automatically selects the backend based on environment:
    - If LANGCHAIN_TRACING_V2=true and API key is set: LangSmith
    - Otherwise: local JSON logging

    Manages the trace context stack for nested runs.
    """

    def __init__(
        self,
        backend: Optional[TraceBackend] = None,
        project: str = "default",
    ) -> None:
        if backend:
            self.backend = backend
        elif os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true":
            self.backend = LangSmithBackend(project=project)
        else:
            output_dir = os.environ.get("TRACE_OUTPUT_DIR", "./traces")
            self.backend = LocalJsonBackend(output_dir=output_dir)

        self.project = project
        self._active_trace: Optional[Trace] = None
        self._run_stack: list[RunRecord] = []

    @contextmanager
    def trace(
        self,
        name: str = "trace",
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Generator[Trace, None, None]:
        """Context manager for creating a trace."""
        trace = Trace(
            project=self.project,
            start_time=_now_iso(),
            tags=tags or [],
            metadata=metadata or {},
        )
        self._active_trace = trace
        try:
            yield trace
        finally:
            trace.end_time = _now_iso()
            if trace.root_run:
                trace.total_duration_ms = trace.root_run.duration_ms
                trace.total_tokens = _count_tokens(trace.root_run)
            self.backend.save_trace(trace)
            self._active_trace = None
            self._run_stack.clear()

    @contextmanager
    def run(
        self,
        name: str,
        run_type: str = "chain",
        inputs: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Generator[RunRecord, None, None]:
        """Context manager for creating a run within the active trace."""
        if not self._active_trace:
            raise RuntimeError("Cannot create a run outside of a trace context")

        run_record = RunRecord(
            trace_id=self._active_trace.trace_id,
            parent_run_id=self._run_stack[-1].run_id if self._run_stack else None,
            name=name,
            run_type=run_type,
            inputs=inputs or {},
            metadata=metadata or {},
            start_time=_now_iso(),
        )

        # Attach to parent or trace root
        if self._run_stack:
            self._run_stack[-1].children.append(run_record)
        else:
            self._active_trace.root_run = run_record

        self._run_stack.append(run_record)
        start = time.perf_counter()

        try:
            yield run_record
        except Exception as e:
            run_record.error = str(e)
            raise
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            run_record.end_time = _now_iso()
            run_record.duration_ms = round(elapsed, 2)
            self._run_stack.pop()

    def add_feedback(self, run_id: str, key: str, score: Optional[float] = None,
                     value: Optional[str] = None, comment: Optional[str] = None) -> None:
        """Attach feedback to a specific run."""
        feedback = {
            "key": key,
            "score": score,
            "value": value,
            "comment": comment,
            "timestamp": _now_iso(),
        }
        self.backend.save_feedback(run_id, feedback)


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------

def traceable(
    manager: TraceManager,
    name: Optional[str] = None,
    run_type: str = "chain",
    metadata: Optional[dict[str, Any]] = None,
) -> Callable:
    """
    Decorator that wraps a function in a traced run.

    If no active trace exists, creates a new trace as well.
    If a trace is active, adds a child run.

    Usage:
        @traceable(manager, name="classify_note", run_type="chain")
        def classify_note(note: str) -> dict:
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            run_name = name or func.__name__

            # Capture inputs (first positional arg + all kwargs)
            inputs: dict[str, Any] = {}
            if args:
                inputs["arg_0"] = str(args[0])[:500]  # Truncate for safety
            inputs.update({k: str(v)[:500] for k, v in kwargs.items()})

            # If no trace is active, create one
            if manager._active_trace is None:
                with manager.trace(name=run_name, metadata=metadata):
                    with manager.run(run_name, run_type=run_type, inputs=inputs, metadata=metadata) as run:
                        result = func(*args, **kwargs)
                        run.outputs = {"result": str(result)[:1000]}
                        return result
            else:
                with manager.run(run_name, run_type=run_type, inputs=inputs, metadata=metadata) as run:
                    result = func(*args, **kwargs)
                    run.outputs = {"result": str(result)[:1000]}
                    return result

        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    """Current time in ISO format with timezone."""
    return datetime.now(timezone.utc).isoformat()


def _timestamp_slug() -> str:
    """Short timestamp for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _count_tokens(run: RunRecord) -> int:
    """Recursively count total tokens in a run tree."""
    total = 0
    if run.token_usage:
        total += run.token_usage.get("total_tokens", 0)
    for child in run.children:
        total += _count_tokens(child)
    return total


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    """Demonstrate the tracing system with local JSON backend."""
    manager = TraceManager(
        backend=LocalJsonBackend(output_dir="/tmp/kavosh_traces"),
        project="kavosh-clinical-ai",
    )

    # Example: Trace a multi-step clinical note processing pipeline
    with manager.trace(name="process_clinical_note", tags=["demo", "clinical"]) as trace:

        # Step 1: Classify
        with manager.run("classify_note", run_type="chain", inputs={"note": "Patient with chest pain..."}) as classify_run:

            with manager.run("format_prompt", run_type="prompt", inputs={"template": "classify_v2"}) as prompt_run:
                prompt_run.outputs = {"formatted": "You are a clinical classifier..."}
                time.sleep(0.005)

            with manager.run("gpt-4o", run_type="llm", inputs={"prompt": "You are a clinical classifier..."}) as llm_run:
                llm_run.outputs = {"response": '{"category": "Emergency", "confidence": 0.95}'}
                llm_run.token_usage = {"input_tokens": 150, "output_tokens": 45, "total_tokens": 195}
                time.sleep(0.1)  # Simulate LLM latency

            with manager.run("parse_json", run_type="parser") as parser_run:
                parser_run.outputs = {"parsed": {"category": "Emergency", "confidence": 0.95}}
                time.sleep(0.002)

            classify_run.outputs = {"category": "Emergency", "confidence": 0.95}

        # Step 2: Summarize
        with manager.run("summarize_note", run_type="chain", inputs={"note": "Patient with chest pain..."}) as summarize_run:

            with manager.run("retrieve_context", run_type="retriever", inputs={"query": "chest pain emergency"}) as retriever_run:
                retriever_run.outputs = {"documents": ["doc1", "doc2", "doc3"]}
                time.sleep(0.05)

            with manager.run("format_prompt", run_type="prompt") as prompt_run:
                prompt_run.outputs = {"formatted": "Summarize the following clinical note..."}
                time.sleep(0.003)

            with manager.run("gpt-4o", run_type="llm") as llm_run:
                llm_run.outputs = {"response": "Patient presents with acute chest pain..."}
                llm_run.token_usage = {"input_tokens": 320, "output_tokens": 85, "total_tokens": 405}
                time.sleep(0.15)

            summarize_run.outputs = {"summary": "Patient presents with acute chest pain..."}

    # Add feedback
    if trace.root_run:
        manager.add_feedback(
            run_id=trace.root_run.run_id,
            key="quality",
            score=0.92,
            comment="Accurate classification and summary",
        )

    print(f"\nTrace ID: {trace.trace_id}")
    print(f"Total duration: {trace.total_duration_ms:.1f}ms")
    print(f"Total tokens: {trace.total_tokens}")


if __name__ == "__main__":
    main()
