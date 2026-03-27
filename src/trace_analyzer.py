"""
Trace Analyzer for LLM Application Traces

Analyzes trace data (from LangSmith or local JSON) to identify:
1. Slow steps: Latency outliers in the pipeline
2. Error patterns: Common failure modes and their frequency
3. Token usage anomalies: Unexpectedly large inputs/outputs
4. Cost hotspots: Most expensive steps by token consumption

Works with both LangSmith trace format and the local JSON format
produced by trace_decorator.py.
"""

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Data models for analysis results
# ---------------------------------------------------------------------------

@dataclass
class StepLatencyProfile:
    """Latency statistics for a single step across multiple traces."""

    step_name: str
    run_type: str
    count: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def p50(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_vals = sorted(self.latencies_ms)
        idx = int(len(sorted_vals) * 0.50)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @property
    def p95(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_vals = sorted(self.latencies_ms)
        idx = int(len(sorted_vals) * 0.95)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @property
    def p99(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_vals = sorted(self.latencies_ms)
        idx = int(len(sorted_vals) * 0.99)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @property
    def mean(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def std_dev(self) -> float:
        return statistics.stdev(self.latencies_ms) if len(self.latencies_ms) > 1 else 0.0


@dataclass
class ErrorPattern:
    """A recurring error pattern found in traces."""

    error_message: str
    step_name: str
    run_type: str
    count: int = 0
    trace_ids: list[str] = field(default_factory=list)
    first_seen: str = ""
    last_seen: str = ""


@dataclass
class TokenAnomaly:
    """An anomalous token usage pattern."""

    trace_id: str
    step_name: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    z_score: float  # How many standard deviations from the mean
    explanation: str = ""


@dataclass
class CostHotspot:
    """A step that disproportionately contributes to cost."""

    step_name: str
    run_type: str
    total_tokens: int
    avg_tokens_per_call: float
    call_count: int
    estimated_cost_usd: float
    percentage_of_total: float


@dataclass
class AnalysisReport:
    """Complete analysis report for a set of traces."""

    trace_count: int
    total_runs_analyzed: int
    latency_profiles: list[StepLatencyProfile]
    slow_steps: list[dict[str, Any]]  # Steps where p95 > 2x median
    error_patterns: list[ErrorPattern]
    token_anomalies: list[TokenAnomaly]
    cost_hotspots: list[CostHotspot]
    summary: str = ""


# ---------------------------------------------------------------------------
# Trace parser
# ---------------------------------------------------------------------------

def parse_trace_file(filepath: str) -> dict[str, Any]:
    """Parse a trace JSON file into a dictionary."""
    with open(filepath, "r") as f:
        return json.load(f)


def flatten_runs(run: dict[str, Any], trace_id: str = "") -> list[dict[str, Any]]:
    """Recursively flatten a run tree into a flat list of runs."""
    flat: list[dict[str, Any]] = []
    run_copy = {k: v for k, v in run.items() if k != "children"}
    run_copy["trace_id"] = trace_id
    flat.append(run_copy)
    for child in run.get("children", []):
        flat.extend(flatten_runs(child, trace_id))
    return flat


# ---------------------------------------------------------------------------
# Analyzers
# ---------------------------------------------------------------------------

class TraceAnalyzer:
    """
    Analyzes a collection of traces to find performance issues,
    error patterns, and cost optimization opportunities.
    """

    # Approximate pricing per 1K tokens (USD)
    PRICING: dict[str, dict[str, float]] = {
        "gpt-4o": {"input": 0.0025, "output": 0.01},
        "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
        "gpt-4": {"input": 0.03, "output": 0.06},
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
    }

    def __init__(self, traces: Optional[list[dict[str, Any]]] = None) -> None:
        self.traces: list[dict[str, Any]] = traces or []
        self._all_runs: list[dict[str, Any]] = []

    def load_traces_from_dir(self, trace_dir: str) -> int:
        """Load all trace JSON files from a directory."""
        trace_path = Path(trace_dir)
        if not trace_path.exists():
            print(f"Directory not found: {trace_dir}")
            return 0

        count = 0
        for filepath in sorted(trace_path.glob("trace_*.json")):
            try:
                trace = parse_trace_file(str(filepath))
                self.traces.append(trace)
                count += 1
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Skipping invalid trace file {filepath}: {e}")

        print(f"Loaded {count} traces from {trace_dir}")
        return count

    def load_traces(self, traces: list[dict[str, Any]]) -> None:
        """Load traces from a list of dictionaries."""
        self.traces.extend(traces)

    def _flatten_all_runs(self) -> list[dict[str, Any]]:
        """Flatten all traces into a single list of runs."""
        if self._all_runs:
            return self._all_runs

        for trace in self.traces:
            trace_id = trace.get("trace_id", "unknown")
            root_run = trace.get("root_run")
            if root_run:
                self._all_runs.extend(flatten_runs(root_run, trace_id))

        return self._all_runs

    def analyze_latency(self) -> list[StepLatencyProfile]:
        """Analyze latency across all steps, grouped by step name."""
        all_runs = self._flatten_all_runs()
        profiles: dict[str, StepLatencyProfile] = {}

        for run in all_runs:
            name = run.get("name", "unknown")
            run_type = run.get("run_type", "unknown")
            duration = run.get("duration_ms", 0.0)

            key = f"{name}:{run_type}"
            if key not in profiles:
                profiles[key] = StepLatencyProfile(
                    step_name=name,
                    run_type=run_type,
                )
            profiles[key].count += 1
            profiles[key].latencies_ms.append(duration)

        return sorted(profiles.values(), key=lambda p: p.p95, reverse=True)

    def find_slow_steps(
        self,
        latency_profiles: list[StepLatencyProfile],
        threshold_multiplier: float = 2.0,
    ) -> list[dict[str, Any]]:
        """Find steps where p95 latency is significantly above median."""
        if not latency_profiles:
            return []

        all_p50s = [p.p50 for p in latency_profiles if p.p50 > 0]
        median_p50 = statistics.median(all_p50s) if all_p50s else 0

        slow_steps = []
        for profile in latency_profiles:
            if profile.p95 > median_p50 * threshold_multiplier and profile.count >= 2:
                slow_steps.append({
                    "step_name": profile.step_name,
                    "run_type": profile.run_type,
                    "p50_ms": round(profile.p50, 1),
                    "p95_ms": round(profile.p95, 1),
                    "p99_ms": round(profile.p99, 1),
                    "count": profile.count,
                    "severity": "high" if profile.p95 > median_p50 * 5 else "medium",
                })

        return slow_steps

    def analyze_errors(self) -> list[ErrorPattern]:
        """Identify recurring error patterns across traces."""
        all_runs = self._flatten_all_runs()
        error_map: dict[str, ErrorPattern] = {}

        for run in all_runs:
            error = run.get("error")
            if not error:
                continue

            # Normalize error message (remove specific IDs, timestamps)
            normalized = error[:200]  # Truncate for grouping
            key = f"{run.get('name', 'unknown')}:{normalized}"

            if key not in error_map:
                error_map[key] = ErrorPattern(
                    error_message=normalized,
                    step_name=run.get("name", "unknown"),
                    run_type=run.get("run_type", "unknown"),
                    first_seen=run.get("start_time", ""),
                )

            pattern = error_map[key]
            pattern.count += 1
            pattern.last_seen = run.get("start_time", "")
            trace_id = run.get("trace_id", "unknown")
            if trace_id not in pattern.trace_ids:
                pattern.trace_ids.append(trace_id)

        return sorted(error_map.values(), key=lambda e: e.count, reverse=True)

    def analyze_token_usage(self) -> list[TokenAnomaly]:
        """Find anomalous token usage patterns."""
        all_runs = self._flatten_all_runs()

        # Collect token counts per step
        step_tokens: dict[str, list[dict[str, Any]]] = {}
        for run in all_runs:
            token_usage = run.get("token_usage")
            if not token_usage:
                continue

            name = run.get("name", "unknown")
            if name not in step_tokens:
                step_tokens[name] = []
            step_tokens[name].append({
                "trace_id": run.get("trace_id", "unknown"),
                "input_tokens": token_usage.get("input_tokens", 0),
                "output_tokens": token_usage.get("output_tokens", 0),
                "total_tokens": token_usage.get("total_tokens", 0),
            })

        anomalies = []
        for step_name, token_list in step_tokens.items():
            totals = [t["total_tokens"] for t in token_list]
            if len(totals) < 3:
                continue

            mean = statistics.mean(totals)
            std = statistics.stdev(totals)
            if std == 0:
                continue

            for entry in token_list:
                z_score = (entry["total_tokens"] - mean) / std
                if abs(z_score) > 2.0:
                    explanation = (
                        f"Token count ({entry['total_tokens']}) is {z_score:.1f} "
                        f"standard deviations from mean ({mean:.0f}) for step '{step_name}'"
                    )
                    anomalies.append(TokenAnomaly(
                        trace_id=entry["trace_id"],
                        step_name=step_name,
                        input_tokens=entry["input_tokens"],
                        output_tokens=entry["output_tokens"],
                        total_tokens=entry["total_tokens"],
                        z_score=round(z_score, 2),
                        explanation=explanation,
                    ))

        return sorted(anomalies, key=lambda a: abs(a.z_score), reverse=True)

    def analyze_cost_hotspots(self, model_name: str = "gpt-4o") -> list[CostHotspot]:
        """Identify steps that contribute most to cost."""
        all_runs = self._flatten_all_runs()
        pricing = self.PRICING.get(model_name, {"input": 0.0025, "output": 0.01})

        step_costs: dict[str, dict[str, Any]] = {}
        total_cost = 0.0

        for run in all_runs:
            token_usage = run.get("token_usage")
            if not token_usage:
                continue

            name = run.get("name", "unknown")
            input_tokens = token_usage.get("input_tokens", 0)
            output_tokens = token_usage.get("output_tokens", 0)
            total_tokens = token_usage.get("total_tokens", 0)

            cost = (input_tokens / 1000 * pricing["input"]) + \
                   (output_tokens / 1000 * pricing["output"])

            if name not in step_costs:
                step_costs[name] = {
                    "run_type": run.get("run_type", "unknown"),
                    "total_tokens": 0,
                    "total_cost": 0.0,
                    "call_count": 0,
                }

            step_costs[name]["total_tokens"] += total_tokens
            step_costs[name]["total_cost"] += cost
            step_costs[name]["call_count"] += 1
            total_cost += cost

        hotspots = []
        for name, data in step_costs.items():
            hotspots.append(CostHotspot(
                step_name=name,
                run_type=data["run_type"],
                total_tokens=data["total_tokens"],
                avg_tokens_per_call=data["total_tokens"] / data["call_count"],
                call_count=data["call_count"],
                estimated_cost_usd=round(data["total_cost"], 6),
                percentage_of_total=round(
                    (data["total_cost"] / total_cost * 100) if total_cost > 0 else 0, 1
                ),
            ))

        return sorted(hotspots, key=lambda h: h.estimated_cost_usd, reverse=True)

    def generate_report(self) -> AnalysisReport:
        """Generate a complete analysis report."""
        all_runs = self._flatten_all_runs()
        latency_profiles = self.analyze_latency()
        slow_steps = self.find_slow_steps(latency_profiles)
        error_patterns = self.analyze_errors()
        token_anomalies = self.analyze_token_usage()
        cost_hotspots = self.analyze_cost_hotspots()

        report = AnalysisReport(
            trace_count=len(self.traces),
            total_runs_analyzed=len(all_runs),
            latency_profiles=latency_profiles,
            slow_steps=slow_steps,
            error_patterns=error_patterns,
            token_anomalies=token_anomalies,
            cost_hotspots=cost_hotspots,
        )

        # Generate summary
        summary_lines = [
            f"Analyzed {report.trace_count} traces ({report.total_runs_analyzed} total runs)",
            f"Found {len(slow_steps)} slow steps, {len(error_patterns)} error patterns, "
            f"{len(token_anomalies)} token anomalies",
        ]
        if slow_steps:
            worst = slow_steps[0]
            summary_lines.append(
                f"Slowest step: {worst['step_name']} (p95: {worst['p95_ms']}ms)"
            )
        if error_patterns:
            most_common = error_patterns[0]
            summary_lines.append(
                f"Most common error: {most_common.step_name} - "
                f"{most_common.error_message[:80]} ({most_common.count}x)"
            )
        report.summary = "\n".join(summary_lines)

        return report

    def print_report(self, report: Optional[AnalysisReport] = None) -> None:
        """Print a formatted analysis report to stdout."""
        if report is None:
            report = self.generate_report()

        print("\n" + "=" * 70)
        print("TRACE ANALYSIS REPORT")
        print("=" * 70)
        print(f"\n{report.summary}")

        # Latency profiles
        print("\n--- Latency Profiles ---")
        print(f"  {'Step':<30} {'Type':<12} {'Count':<8} {'P50 ms':<10} {'P95 ms':<10} {'P99 ms':<10}")
        print(f"  {'-'*30} {'-'*12} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
        for profile in report.latency_profiles[:10]:
            print(
                f"  {profile.step_name:<30} {profile.run_type:<12} "
                f"{profile.count:<8} {profile.p50:<10.1f} {profile.p95:<10.1f} "
                f"{profile.p99:<10.1f}"
            )

        # Slow steps
        if report.slow_steps:
            print("\n--- Slow Steps (p95 > 2x median) ---")
            for step in report.slow_steps:
                severity_tag = "HIGH" if step["severity"] == "high" else "MEDIUM"
                print(
                    f"  [{severity_tag}] {step['step_name']} ({step['run_type']}): "
                    f"p95={step['p95_ms']}ms, count={step['count']}"
                )

        # Error patterns
        if report.error_patterns:
            print("\n--- Error Patterns ---")
            for pattern in report.error_patterns[:5]:
                print(
                    f"  [{pattern.count}x] {pattern.step_name}: "
                    f"{pattern.error_message[:60]}"
                )

        # Token anomalies
        if report.token_anomalies:
            print("\n--- Token Usage Anomalies ---")
            for anomaly in report.token_anomalies[:5]:
                print(
                    f"  {anomaly.step_name}: {anomaly.total_tokens} tokens "
                    f"(z-score: {anomaly.z_score})"
                )
                print(f"    {anomaly.explanation}")

        # Cost hotspots
        if report.cost_hotspots:
            print("\n--- Cost Hotspots ---")
            print(f"  {'Step':<30} {'Calls':<8} {'Total Tokens':<15} {'Cost USD':<12} {'% Total':<10}")
            print(f"  {'-'*30} {'-'*8} {'-'*15} {'-'*12} {'-'*10}")
            for hotspot in report.cost_hotspots:
                print(
                    f"  {hotspot.step_name:<30} {hotspot.call_count:<8} "
                    f"{hotspot.total_tokens:<15} ${hotspot.estimated_cost_usd:<11.6f} "
                    f"{hotspot.percentage_of_total:<10.1f}%"
                )

        print("\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Demo with synthetic trace data
# ---------------------------------------------------------------------------

def generate_synthetic_traces(count: int = 20) -> list[dict[str, Any]]:
    """Generate synthetic trace data for demonstration."""
    import random
    random.seed(42)

    traces = []
    for i in range(count):
        trace_id = f"trace-{i:04d}"

        # Vary latencies to create interesting patterns
        classify_latency = random.gauss(800, 200)
        summarize_latency = random.gauss(1200, 300)

        # Occasionally create slow outliers
        if random.random() < 0.1:
            summarize_latency = random.gauss(5000, 500)

        # Occasionally create errors
        classify_error = None
        if random.random() < 0.05:
            classify_error = "RateLimitError: Rate limit exceeded. Please retry after 30s."

        summarize_error = None
        if random.random() < 0.08:
            summarize_error = "ContextLengthExceeded: Input exceeds maximum context length of 128000 tokens"

        # Token usage with occasional anomalies
        classify_input_tokens = int(random.gauss(150, 30))
        classify_output_tokens = int(random.gauss(50, 10))
        summarize_input_tokens = int(random.gauss(350, 80))
        summarize_output_tokens = int(random.gauss(90, 20))

        # Token anomaly
        if random.random() < 0.05:
            summarize_input_tokens = int(random.gauss(3000, 200))

        trace = {
            "trace_id": trace_id,
            "project": "kavosh-clinical-ai",
            "start_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:00Z",
            "root_run": {
                "run_id": f"run-{trace_id}-root",
                "name": "clinical_note_pipeline",
                "run_type": "chain",
                "duration_ms": round(classify_latency + summarize_latency + 50, 2),
                "start_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:00Z",
                "end_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:03Z",
                "inputs": {"note": f"Clinical note #{i}..."},
                "outputs": None if classify_error else {"result": "processed"},
                "error": None,
                "children": [
                    {
                        "run_id": f"run-{trace_id}-classify",
                        "name": "classify_note",
                        "run_type": "chain",
                        "duration_ms": round(classify_latency, 2),
                        "start_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:00Z",
                        "end_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:01Z",
                        "inputs": {"note": f"Clinical note #{i}..."},
                        "outputs": None if classify_error else {"category": "Emergency"},
                        "error": classify_error,
                        "children": [
                            {
                                "run_id": f"run-{trace_id}-classify-llm",
                                "name": "gpt-4o",
                                "run_type": "llm",
                                "duration_ms": round(classify_latency * 0.95, 2),
                                "start_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:00Z",
                                "end_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:01Z",
                                "inputs": {},
                                "outputs": {},
                                "error": classify_error,
                                "token_usage": {
                                    "input_tokens": max(10, classify_input_tokens),
                                    "output_tokens": max(5, classify_output_tokens),
                                    "total_tokens": max(15, classify_input_tokens + classify_output_tokens),
                                },
                                "children": [],
                            }
                        ],
                    },
                    {
                        "run_id": f"run-{trace_id}-summarize",
                        "name": "summarize_note",
                        "run_type": "chain",
                        "duration_ms": round(summarize_latency, 2),
                        "start_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:01Z",
                        "end_time": f"2025-01-{15 + i % 15:02d}T{8 + i % 12:02d}:00:03Z",
                        "inputs": {"note": f"Clinical note #{i}..."},
                        "outputs": None if summarize_error else {"summary": "Patient presents with..."},
                        "error": summarize_error,
                        "children": [
                            {
                                "run_id": f"run-{trace_id}-summarize-retriever",
                                "name": "retrieve_context",
                                "run_type": "retriever",
                                "duration_ms": round(random.gauss(200, 50), 2),
                                "start_time": "",
                                "end_time": "",
                                "inputs": {},
                                "outputs": {},
                                "error": None,
                                "children": [],
                            },
                            {
                                "run_id": f"run-{trace_id}-summarize-llm",
                                "name": "gpt-4o",
                                "run_type": "llm",
                                "duration_ms": round(summarize_latency * 0.85, 2),
                                "start_time": "",
                                "end_time": "",
                                "inputs": {},
                                "outputs": {},
                                "error": summarize_error,
                                "token_usage": {
                                    "input_tokens": max(10, summarize_input_tokens),
                                    "output_tokens": max(5, summarize_output_tokens),
                                    "total_tokens": max(15, summarize_input_tokens + summarize_output_tokens),
                                },
                                "children": [],
                            },
                        ],
                    },
                ],
            },
        }
        traces.append(trace)

    return traces


def main() -> None:
    """Generate synthetic traces and run analysis."""
    print("Generating 20 synthetic traces...")
    traces = generate_synthetic_traces(20)

    analyzer = TraceAnalyzer(traces)
    report = analyzer.generate_report()
    analyzer.print_report(report)


if __name__ == "__main__":
    main()
