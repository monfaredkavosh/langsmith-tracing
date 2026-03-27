# LangSmith Tracing — Study Notes

## 1. Trace Anatomy

### What is a Trace?
A trace is a directed acyclic graph (DAG) of runs representing a single end-to-end
execution of your LLM application. Every trace has:

- **Trace ID**: Unique identifier (UUID)
- **Root Run**: The top-level operation that initiated the trace
- **Child Runs**: Nested operations within the root run
- **Metadata**: Tags, project name, user session info
- **Timing**: Start time, end time, total duration

### What is a Run?
A run is a single operation within a trace. Types include:

| Run Type | Description | Example |
|----------|-------------|---------|
| `chain` | A sequence of operations | `SequentialChain`, `RunnableSequence` |
| `llm` | A direct LLM API call | `ChatOpenAI.invoke()` |
| `tool` | A tool or function call | `search_database()`, `calculate_bmi()` |
| `retriever` | A retrieval operation | `VectorStoreRetriever.invoke()` |
| `prompt` | Prompt template rendering | `ChatPromptTemplate.format()` |
| `parser` | Output parsing | `JsonOutputParser.parse()` |
| `embedding` | Embedding generation | `OpenAIEmbeddings.embed_query()` |

### Run Fields
Every run records:
- `run_id`: Unique UUID
- `parent_run_id`: ID of parent run (null for root)
- `run_type`: One of the types above
- `name`: Human-readable name
- `inputs`: The input data passed to this step
- `outputs`: The output data produced
- `error`: Error message if the run failed
- `start_time`: When the run started
- `end_time`: When the run completed
- `extra`: Additional metadata including:
  - `tokens`: Input/output/total token counts (for LLM runs)
  - `model`: Model name and parameters
  - `invocation_params`: Full API call parameters

---

## 2. Run Trees

### Structure
Run trees represent the parent-child relationships between runs in a trace.
This is critical for understanding:
- Which step in a chain caused a failure
- Where latency is concentrated
- How data flows through the pipeline

### Reading a Run Tree
```
Root: clinical_note_pipeline (chain, 2847ms)
  |-- classify_note (chain, 1203ms)
  |     |-- format_prompt (prompt, 3ms)
  |     |-- gpt-4o (llm, 1180ms, 450 tokens)
  |     |-- parse_json (parser, 2ms)
  |
  |-- summarize_note (chain, 1620ms)
        |-- retrieve_context (retriever, 312ms, 5 docs)
        |-- format_prompt (prompt, 5ms)
        |-- gpt-4o (llm, 1285ms, 820 tokens)
        |-- parse_output (parser, 1ms)
```

Key observations from this tree:
- Total latency: 2847ms (both chains run sequentially)
- LLM calls dominate latency (1180ms + 1285ms = 2465ms, 87% of total)
- Retrieval adds 312ms (11%)
- Prompt formatting and parsing are negligible

### Parallelism in Run Trees
If using `RunnableParallel`, child runs execute concurrently:
```
Root: parallel_processor (chain, 1650ms)
  |-- [parallel]
        |-- classify (chain, 1200ms)
        |-- extract_entities (chain, 1650ms)  <-- bottleneck
        |-- check_completeness (chain, 800ms)
```
Total latency = max(children) = 1650ms, not sum.

---

## 3. Feedback Collection

### Types of Feedback
LangSmith supports attaching feedback to runs:

| Feedback Type | Values | Use Case |
|---------------|--------|----------|
| `score` | 0.0-1.0 float | Automated quality scores |
| `value` | categorical string | "correct", "incorrect", "partial" |
| `correction` | free text | Human-provided correct answer |
| `comment` | free text | Notes on why output was wrong |

### Feedback Workflow
1. User sees LLM output in the application
2. User provides feedback (thumbs up/down, correction, rating)
3. Application sends feedback to LangSmith, linked to the run ID
4. LangSmith aggregates feedback for analysis
5. Feedback can be used to:
   - Track quality over time
   - Build evaluation datasets
   - Identify systematic failure patterns
   - Trigger retraining or prompt updates

### Healthcare-Specific Feedback
- Clinician corrections to AI summaries
- Override of AI classifications
- Flagging of hallucinated medications or diagnoses
- Accuracy ratings on extracted entities (ICD-10 codes, CPT codes)

---

## 4. Dataset Management

### Creating Datasets
Datasets in LangSmith are collections of examples, each with:
- `inputs`: The input data for a test case
- `outputs` (optional): The expected/reference output
- `metadata`: Tags, source information, difficulty level

### Dataset Sources
1. **Manual curation**: Hand-picked examples covering edge cases
2. **Production sampling**: Randomly sample from production traces
3. **Feedback-driven**: Examples where users provided corrections
4. **Synthetic generation**: LLM-generated test cases with human review

### Dataset Operations
- **Create**: Initialize a new dataset with a name and description
- **Add examples**: Insert input/output pairs
- **Run evaluation**: Execute an LLM chain against all examples and score
- **Compare runs**: See how different chain versions perform on the same dataset
- **Export**: Download dataset for local use or CI/CD integration

### Healthcare Data Considerations
- Never include real PHI in datasets
- Use synthetic clinical notes for testing
- De-identify production examples before adding to datasets
- Maintain data provenance records for compliance

---

## 5. Debugging with Traces

### Common Debugging Scenarios

#### Scenario 1: Output Quality Regression
1. Filter traces by time range (when did quality drop?)
2. Compare run trees from good vs. bad outputs
3. Check: Did the prompt change? Did the model change? Did retrieval quality drop?
4. Look at the specific LLM input/output pairs for bad traces

#### Scenario 2: Latency Spike
1. Sort traces by duration (descending)
2. Open the slowest traces
3. Identify which child run is the bottleneck
4. Common causes: large input (many tokens), retrieval timeout, rate limiting

#### Scenario 3: Intermittent Errors
1. Filter traces with error status
2. Group by error type/message
3. Check: Is it always the same step? Same input pattern? Time-correlated?
4. Common causes: rate limits, context length exceeded, malformed input

#### Scenario 4: Token Usage Anomaly
1. Sort traces by total token count
2. Identify outliers
3. Check: Is the input unusually large? Is the model generating excessive output?
4. Common causes: accidentally including full documents, retrieval returning too many chunks

### Debugging Checklist
- [ ] What is the exact error message?
- [ ] Which step in the chain failed?
- [ ] What were the inputs to the failing step?
- [ ] Was this a one-time failure or a pattern?
- [ ] Did anything change recently (prompt, model, data)?
- [ ] Are there similar successful traces to compare against?

---

## 6. Best Practices

### Naming Conventions
- Use descriptive run names: `classify_clinical_note`, not `step1`
- Tag traces with: `user_id`, `session_id`, `task_type`, `model_version`
- Use projects to separate environments: `prod`, `staging`, `eval`

### Performance
- Tracing adds minimal overhead (<5ms per run typically)
- Batch trace uploads to reduce API calls
- Use sampling in high-traffic production (trace 10-20% of requests)
- Store full traces for errors, sampled traces for successes

### Security
- Never log PHI in trace inputs/outputs in cloud LangSmith
- Use local tracing or self-hosted LangSmith for healthcare workloads
- Implement input/output sanitization before tracing
- Review trace retention policies for compliance

### Cost Management
- LangSmith pricing is based on trace volume
- Implement sampling to control costs
- Archive old traces to cold storage
- Set up alerts for unexpected trace volume spikes
