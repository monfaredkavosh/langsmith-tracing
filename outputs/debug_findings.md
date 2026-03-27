# Debug Findings Report

**Date**: 2025-01-21
**Pipeline**: clinical_note_pipeline v2.1
**Analyzed Traces**: 150 (2025-01-14 to 2025-01-20)

---

## Issue 1: JSON Parse Failure in Entity Extraction

**Severity**: Medium
**Frequency**: 1 in 150 traces (0.67%)
**Trace ID**: trace_20250117_042

### Root Cause
The LLM returned a response with a trailing comma in the JSON array for `icd10_codes`:
```json
{"diagnoses": ["Type 2 DM", "Diabetic neuropathy"], "icd10_codes": ["E11.9", "G63",]}
```

### Debugging Steps
1. Filtered traces by `error IS NOT NULL` for date range
2. Found trace with `json_parse_error` in `parse_json_output` step
3. Inspected LLM output: raw response contained invalid JSON
4. Checked prompt: no explicit instruction to produce strictly valid JSON

### Fix
- Added `json_repair` fallback using regex to strip trailing commas before parsing
- Updated prompt to include: "Respond with strictly valid JSON. No trailing commas."
- Added schema validation as a post-processing step

---

## Issue 2: Rate Limit Errors During Peak Hours

**Severity**: Low
**Frequency**: 2 in 150 traces (1.33%)
**Affected Traces**: trace_20250115_067, trace_20250119_103

### Root Cause
Both errors occurred between 10:00-11:00 AM EST during peak clinical documentation hours.
The OpenAI API returned 429 (rate limit exceeded) during the `gpt-4o` LLM call step.

### Debugging Steps
1. Filtered traces by error type `rate_limit_exceeded`
2. Correlated timestamps: both occurred during Monday/Friday morning peaks
3. Checked concurrent request count: 12 simultaneous requests at time of error
4. Normal peak: 8-10 concurrent requests

### Fix
- Implemented exponential backoff with jitter (initial delay 1s, max 3 retries)
- Added request queue with concurrency limit of 10
- Set up monitoring alert for when queue depth exceeds 15

---

## Issue 3: Latency Outlier in Entity Extraction

**Severity**: Low
**Frequency**: 1 in 150 traces
**Trace ID**: trace_20250118_089

### Root Cause
Entity extraction step took 5,200ms (vs average 1,420ms). The clinical note was
a complex multi-page discharge summary with 18 medications and 12 diagnoses.
The LLM generated a large structured response (580 output tokens vs average 185).

### Debugging Steps
1. Sorted traces by total duration (descending)
2. Opened slowest trace, identified extract_entities as bottleneck
3. Checked input: note was 1,800 words (average: 150 words)
4. Checked output: 580 tokens (3x average), all valid entities

### Fix
- Not a bug -- expected behavior for complex notes
- Added input length warning when note exceeds 500 words
- Consider chunking strategy for very long notes

---

## Summary

| Issue | Severity | Status | Resolution |
|-------|----------|--------|------------|
| JSON parse failure | Medium | Fixed | Added json_repair + prompt update |
| Rate limit errors | Low | Fixed | Added retry with backoff + queue |
| Latency outlier | Low | Monitored | Added input length warning |

All fixes deployed in pipeline v2.2 on 2025-01-22.
