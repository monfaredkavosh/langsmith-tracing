# LangSmith Tracing and Debugging

End-to-end observability for LLM pipelines -- tracing, debugging, and performance analysis. This module provides both LangSmith integration patterns and a custom local tracing fallback for environments without cloud access.

![Trace Anatomy](docs/images/trace_anatomy.png)

---

## Why Tracing Matters

When an LLM pipeline fails in production, you need to answer:

- **Which step failed?** Was it the prompt, the LLM call, the parser, or the retriever?
- **What were the inputs?** Did the step receive malformed or unexpected data?
- **How long did each step take?** Is latency concentrated in one bottleneck?
- **How many tokens were consumed?** Are there anomalous inputs driving up costs?

Traces provide a structured record of every operation in a pipeline execution, with parent-child relationships, timing data, and full input/output capture.

---

## Debugging Workflow

A systematic approach to diagnosing LLM pipeline failures using trace data.

![Debug Workflow](docs/images/debug_workflow.png)

### The Six Steps

| Step | Action | Tools |
|------|--------|-------|
| **1. Identify Failure** | Alert fires, user reports issue, or quality score drops | Monitoring dashboard, alerting rules |
| **2. Find Trace** | Filter traces by time range, error status, user ID, or task type | LangSmith UI or `trace_analyzer.py` |
| **3. Isolate Span** | Navigate the run tree to find the failing step | Trace viewer, run tree visualization |
| **4. Read I/O** | Inspect the exact inputs and outputs of the failing step | Run detail view, JSON inspection |
| **5. Diagnose** | Determine root cause: prompt issue, data issue, model issue, or infrastructure | Comparison with successful traces |
| **6. Fix & Validate** | Update the pipeline, run regression tests, redeploy | Test suite, canary deployment |

See `outputs/debug_findings.md` for a real-world example of this workflow applied to three production issues.

---

## Token Usage Analysis

Understanding where tokens are consumed across pipeline steps helps identify optimization opportunities and cost hotspots.

![Token Analysis](docs/images/token_analysis.png)

Key insights from the sample trace:
- **Entity extraction** is the most token-heavy step (525 tokens, 42% of total)
- **LLM calls** account for 100% of tokens -- prompt formatting and parsing are zero-token operations
- **Input tokens** dominate output tokens roughly 2.7:1, suggesting concise LLM responses

---

## Project Structure

```
16-langsmith-tracing/
  src/
    trace_decorator.py         # Custom tracing decorators with LangSmith/local fallback
    trace_analyzer.py          # Analyze traces for performance and quality insights
    __init__.py
  examples/
    instrumented_chain.py      # Fully instrumented LangChain pipeline
    debug_workflow.py          # Debugging walkthrough
    sample_trace.json          # Realistic sample trace output
    __init__.py
  inputs/
    sample_chain_inputs.json   # Sample clinical notes for pipeline testing
  outputs/
    analyzed_traces.json       # Trace analysis results (150 traces)
    debug_findings.md          # Debug report with root causes and fixes
  scripts/
    generate_figures.py        # Generate all diagrams
  docs/images/
    trace_anatomy.png          # Run tree with timing bars
    debug_workflow.png         # Debugging flowchart
    token_analysis.png         # Token usage breakdown
  notes.md                     # Detailed study notes
  requirements.txt
  LICENSE
```

## Key Components

### Trace Decorator (`src/trace_decorator.py`)

A custom tracing system that provides a LangSmith-compatible interface but falls back to local JSON logging when LangSmith is unavailable. Switch between backends via environment variable.

```bash
# Use LangSmith (requires API key)
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=your-key-here

# Use local tracing fallback (no account needed)
export TRACE_BACKEND=local
export TRACE_OUTPUT_DIR=./traces
```

### Trace Analyzer (`src/trace_analyzer.py`)

Parses traces (from LangSmith export or local JSON) and produces:
- **Performance summary**: Duration percentiles, success rates
- **Token usage breakdown**: Per-step token consumption and cost estimates
- **Latency analysis**: Identifies bottleneck steps
- **Error patterns**: Groups failures by type and affected step
- **Anomaly detection**: Flags latency outliers and token usage spikes

### Sample Trace (`examples/sample_trace.json`)

A complete trace from a clinical note processing pipeline showing the full run tree: `validate_input -> classify_note -> extract_entities -> generate_summary -> assemble_output`, with nested LLM calls, prompt formatting, and output parsing at each stage.

---

## Quick Start

```bash
pip install -r requirements.txt

# Copy the environment template and configure
cp .env.example .env
# Edit .env with your API keys (see .env.example for details)

# Run the instrumented chain example
python examples/instrumented_chain.py

# Run the debug workflow walkthrough
python examples/debug_workflow.py

# Generate figures
python scripts/generate_figures.py
```

---

## Key Takeaways

1. **Traces are DAGs, not flat logs**: Parent-child run relationships reveal where failures and latency concentrate
2. **Always capture I/O**: The exact inputs to a failing step are essential for diagnosis
3. **Token analysis reveals cost optimization opportunities**: Entity extraction consumed 42% of tokens in our pipeline
4. **Local tracing works**: You do not need LangSmith to get observability -- local JSON traces with the analyzer provide most of the value
5. **Systematic debugging**: Follow the six-step workflow rather than guessing at root causes

## License

MIT -- see [LICENSE](LICENSE).
