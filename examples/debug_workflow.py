"""
Debugging Workflow: Investigating a Failing LLM Chain

This walkthrough demonstrates how to use trace data to debug
a clinical note processing pipeline that is producing incorrect
classifications for certain note types.

Scenario:
- Users report that some "Follow-up" notes are being classified as "Emergency"
- We need to find the root cause using trace analysis

Steps:
1. Load traces from the failing period
2. Filter for misclassified traces
3. Analyze the failing run trees
4. Identify the root cause
5. Propose a fix
"""

import json
from typing import Any

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.trace_analyzer import TraceAnalyzer, flatten_runs


# ---------------------------------------------------------------------------
# Synthetic traces: mix of correct and misclassified results
# ---------------------------------------------------------------------------

def generate_debug_traces() -> list[dict[str, Any]]:
    """
    Generate traces that include a systematic misclassification bug.

    The bug: Notes containing the word "acute" in any context (even
    "no acute findings") get misclassified as Emergency due to a
    keyword-matching issue in the prompt.
    """
    traces = []

    # Correct classifications
    correct_traces = [
        {
            "trace_id": "debug-001",
            "note_type": "emergency",
            "note_text": "Severe chest pain, STEMI on ECG...",
            "classification": {"category": "Emergency", "confidence": 0.96},
            "correct": True,
        },
        {
            "trace_id": "debug-002",
            "note_type": "routine",
            "note_text": "Annual physical, no complaints...",
            "classification": {"category": "Routine", "confidence": 0.92},
            "correct": True,
        },
        {
            "trace_id": "debug-003",
            "note_type": "follow_up",
            "note_text": "Post-surgical follow-up, healing well...",
            "classification": {"category": "Follow-up", "confidence": 0.89},
            "correct": True,
        },
    ]

    # Misclassified traces (the bug)
    misclassified_traces = [
        {
            "trace_id": "debug-004",
            "note_type": "follow_up",
            "note_text": (
                "Follow-up visit. Patient recovering well after appendectomy. "
                "No acute findings on exam. Wound healing appropriately."
            ),
            "classification": {"category": "Emergency", "confidence": 0.71},
            "correct": False,
            "expected": "Follow-up",
        },
        {
            "trace_id": "debug-005",
            "note_type": "routine",
            "note_text": (
                "Routine diabetes management. Denies any acute symptoms. "
                "A1C stable at 6.8. Continue current regimen."
            ),
            "classification": {"category": "Emergency", "confidence": 0.62},
            "correct": False,
            "expected": "Routine",
        },
        {
            "trace_id": "debug-006",
            "note_type": "follow_up",
            "note_text": (
                "Post-op day 7 for knee replacement. No acute complications. "
                "Range of motion improving. Physical therapy progressing."
            ),
            "classification": {"category": "Emergency", "confidence": 0.68},
            "correct": False,
            "expected": "Follow-up",
        },
    ]

    # Build full trace structures
    for item in correct_traces + misclassified_traces:
        prompt_text = (
            "Classify this clinical note as Emergency, Routine, Follow-up, or Referral.\n"
            "Look for keywords: if the note contains 'acute', 'severe', 'emergency', "
            "classify as Emergency.\n\n"
            f"Note: {item['note_text']}"
        )

        trace = {
            "trace_id": item["trace_id"],
            "project": "kavosh-clinical-ai",
            "start_time": "2025-01-20T10:00:00Z",
            "metadata": {
                "note_type_actual": item["note_type"],
                "correct_classification": item["correct"],
                "expected_category": item.get("expected", item["classification"]["category"]),
            },
            "root_run": {
                "run_id": f"run-{item['trace_id']}-root",
                "name": "clinical_note_pipeline",
                "run_type": "chain",
                "duration_ms": 1250.0,
                "start_time": "2025-01-20T10:00:00Z",
                "end_time": "2025-01-20T10:00:01Z",
                "inputs": {"note": item["note_text"]},
                "outputs": {"classification": item["classification"]},
                "error": None,
                "children": [
                    {
                        "run_id": f"run-{item['trace_id']}-classify",
                        "name": "classify_note",
                        "run_type": "chain",
                        "duration_ms": 850.0,
                        "start_time": "2025-01-20T10:00:00Z",
                        "end_time": "2025-01-20T10:00:01Z",
                        "inputs": {"note": item["note_text"]},
                        "outputs": {"classification": item["classification"]},
                        "error": None,
                        "children": [
                            {
                                "run_id": f"run-{item['trace_id']}-prompt",
                                "name": "format_classification_prompt",
                                "run_type": "prompt",
                                "duration_ms": 2.0,
                                "start_time": "2025-01-20T10:00:00Z",
                                "end_time": "2025-01-20T10:00:00Z",
                                "inputs": {"template": "classify_v1", "note": item["note_text"]},
                                "outputs": {"formatted_prompt": prompt_text},
                                "error": None,
                                "children": [],
                            },
                            {
                                "run_id": f"run-{item['trace_id']}-llm",
                                "name": "gpt-4o",
                                "run_type": "llm",
                                "duration_ms": 830.0,
                                "start_time": "2025-01-20T10:00:00Z",
                                "end_time": "2025-01-20T10:00:01Z",
                                "inputs": {"prompt": prompt_text},
                                "outputs": {"response": json.dumps(item["classification"])},
                                "error": None,
                                "token_usage": {
                                    "input_tokens": len(prompt_text.split()) * 2,
                                    "output_tokens": 45,
                                    "total_tokens": len(prompt_text.split()) * 2 + 45,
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


# ---------------------------------------------------------------------------
# Debug workflow
# ---------------------------------------------------------------------------

def step_1_identify_failures(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Step 1: Filter traces to find misclassified notes."""
    print("\n" + "=" * 70)
    print("STEP 1: Identify Failing Traces")
    print("=" * 70)

    failures = []
    for trace in traces:
        metadata = trace.get("metadata", {})
        if not metadata.get("correct_classification", True):
            failures.append(trace)

    print(f"\nTotal traces: {len(traces)}")
    print(f"Failing traces: {len(failures)}")
    print(f"Failure rate: {len(failures)/len(traces)*100:.1f}%")

    print("\nFailing traces:")
    for trace in failures:
        meta = trace["metadata"]
        root = trace["root_run"]
        actual = root["outputs"]["classification"]["category"]
        expected = meta["expected_category"]
        confidence = root["outputs"]["classification"]["confidence"]
        print(f"  {trace['trace_id']}: Expected={expected}, Got={actual} "
              f"(confidence={confidence})")

    return failures


def step_2_analyze_patterns(failures: list[dict[str, Any]]) -> dict[str, Any]:
    """Step 2: Look for common patterns in failing traces."""
    print("\n" + "=" * 70)
    print("STEP 2: Analyze Patterns in Failures")
    print("=" * 70)

    # Extract inputs from failing traces
    print("\nInputs for failing traces:")
    inputs_text = []
    for trace in failures:
        note_text = trace["root_run"]["inputs"]["note"]
        inputs_text.append(note_text)
        print(f"\n  [{trace['trace_id']}]")
        print(f"  Note: {note_text[:100]}...")

    # Look for common keywords
    print("\n\nKeyword analysis:")
    keywords = ["acute", "severe", "emergency", "follow-up", "routine", "no acute"]
    for kw in keywords:
        count = sum(1 for text in inputs_text if kw.lower() in text.lower())
        if count > 0:
            print(f"  '{kw}' appears in {count}/{len(inputs_text)} failing notes")

    pattern = {
        "common_keyword": "acute",
        "context": "All failing notes contain 'acute' but in negated context ('no acute', 'denies acute')",
        "hypothesis": "Prompt uses keyword matching that doesn't handle negation",
    }

    print(f"\n  PATTERN IDENTIFIED: {pattern['context']}")
    print(f"  HYPOTHESIS: {pattern['hypothesis']}")

    return pattern


def step_3_examine_prompts(failures: list[dict[str, Any]]) -> dict[str, Any]:
    """Step 3: Examine the prompts used in failing traces."""
    print("\n" + "=" * 70)
    print("STEP 3: Examine Prompts in Failing Traces")
    print("=" * 70)

    # Find the prompt step in the run tree
    for trace in failures[:1]:  # Just examine the first one in detail
        print(f"\n  Trace: {trace['trace_id']}")
        root = trace["root_run"]

        for child in root.get("children", []):
            for grandchild in child.get("children", []):
                if grandchild["run_type"] == "prompt":
                    prompt_output = grandchild["outputs"].get("formatted_prompt", "")
                    print(f"\n  Prompt template output:")
                    print(f"  {'='*50}")
                    for line in prompt_output.split("\n"):
                        print(f"    {line}")
                    print(f"  {'='*50}")

    prompt_issue = {
        "problem": "Prompt instruction says 'if the note contains acute, classify as Emergency'",
        "root_cause": "Simple keyword matching without semantic understanding",
        "affected_phrases": ["no acute findings", "denies acute symptoms", "no acute complications"],
    }

    print(f"\n  ROOT CAUSE FOUND:")
    print(f"  Problem: {prompt_issue['problem']}")
    print(f"  This causes false positives when 'acute' appears in negated phrases:")
    for phrase in prompt_issue["affected_phrases"]:
        print(f"    - '{phrase}'")

    return prompt_issue


def step_4_check_confidence(failures: list[dict[str, Any]]) -> None:
    """Step 4: Check if confidence scores could have caught this."""
    print("\n" + "=" * 70)
    print("STEP 4: Analyze Confidence Scores")
    print("=" * 70)

    print("\nConfidence comparison (correct vs. misclassified):")
    print(f"  {'Trace':<15} {'Category':<15} {'Confidence':<12} {'Correct?':<10}")
    print(f"  {'-'*15} {'-'*15} {'-'*12} {'-'*10}")

    all_traces = generate_debug_traces()
    for trace in all_traces:
        meta = trace.get("metadata", {})
        root = trace["root_run"]
        category = root["outputs"]["classification"]["category"]
        confidence = root["outputs"]["classification"]["confidence"]
        correct = meta.get("correct_classification", True)
        print(f"  {trace['trace_id']:<15} {category:<15} {confidence:<12.2f} "
              f"{'Yes' if correct else 'NO':<10}")

    print("\n  OBSERVATION: Misclassified notes have LOWER confidence (0.62-0.71)")
    print("  vs. correct classifications (0.89-0.96)")
    print("  RECOMMENDATION: Add a confidence threshold (e.g., 0.80) to flag")
    print("  low-confidence classifications for human review.")


def step_5_propose_fix() -> None:
    """Step 5: Propose a fix based on the analysis."""
    print("\n" + "=" * 70)
    print("STEP 5: Proposed Fix")
    print("=" * 70)

    print("""
  ROOT CAUSE: The classification prompt uses naive keyword matching
  that doesn't handle negation. The instruction "if the note contains
  'acute', classify as Emergency" triggers false positives for phrases
  like "no acute findings" or "denies acute symptoms."

  FIX 1 - Prompt Engineering (immediate):
  Replace keyword-based instructions with semantic instructions:

    OLD: "Look for keywords: if the note contains 'acute', 'severe',
         'emergency', classify as Emergency."

    NEW: "Classify based on the clinical context and severity, not
         individual keywords. Consider the full meaning of phrases.
         For example, 'no acute findings' indicates a non-emergency
         visit, even though it contains the word 'acute'."

  FIX 2 - Confidence Threshold (defense in depth):
  Add a confidence threshold gate:
    - If confidence < 0.80, route to human review
    - Log low-confidence cases for prompt improvement

  FIX 3 - Regression Test (prevention):
  Add test cases to the eval suite:
    - "No acute findings" -> should NOT be Emergency
    - "Denies acute symptoms" -> should NOT be Emergency
    - "No acute complications" -> should NOT be Emergency
    - "Acute MI" -> SHOULD be Emergency

  VALIDATION:
  After applying fixes, re-run eval suite and verify:
    1. All negated-acute test cases classify correctly
    2. True emergency cases still classify correctly
    3. Overall accuracy does not regress
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the complete debugging workflow."""
    print("=" * 70)
    print("DEBUGGING WORKFLOW: Misclassified Clinical Notes")
    print("=" * 70)
    print("\nScenario: Users report follow-up notes being classified as Emergency")
    print("Method: Trace-based root cause analysis")

    # Generate traces
    traces = generate_debug_traces()

    # Run debug workflow steps
    failures = step_1_identify_failures(traces)
    pattern = step_2_analyze_patterns(failures)
    prompt_issue = step_3_examine_prompts(failures)
    step_4_check_confidence(failures)
    step_5_propose_fix()

    # Run the automated trace analyzer for additional insights
    print("\n" + "=" * 70)
    print("BONUS: Automated Trace Analysis")
    print("=" * 70)
    analyzer = TraceAnalyzer(traces)
    report = analyzer.generate_report()
    analyzer.print_report(report)

    print("\n" + "=" * 70)
    print("DEBUGGING WORKFLOW COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
