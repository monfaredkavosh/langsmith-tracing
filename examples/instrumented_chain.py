"""
Fully Instrumented LangChain Pipeline with LangSmith Tracing

Demonstrates a clinical note processing pipeline instrumented with
comprehensive tracing. Uses our custom TraceManager for portability
(works with LangSmith or local JSON logging).

Pipeline Steps:
1. Validate input note format
2. Classify the note (Emergency/Routine/Follow-up/Referral)
3. Extract key clinical entities
4. Generate a structured summary
5. Produce final output with metadata

No external API calls -- all LLM outputs are simulated with synthetic data.
"""

import json
import time
import random
import sys
import os
from typing import Any, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.trace_decorator import TraceManager, LocalJsonBackend, traceable


# ---------------------------------------------------------------------------
# Synthetic LLM responses (simulates actual API calls)
# ---------------------------------------------------------------------------

CLASSIFICATION_RESPONSES: dict[str, dict[str, Any]] = {
    "emergency": {
        "category": "Emergency",
        "confidence": 0.96,
        "reasoning": "Patient presents with acute symptoms requiring immediate intervention.",
    },
    "routine": {
        "category": "Routine",
        "confidence": 0.91,
        "reasoning": "Scheduled visit for chronic condition management with stable vitals.",
    },
    "follow_up": {
        "category": "Follow-up",
        "confidence": 0.88,
        "reasoning": "Post-procedure or post-treatment follow-up visit.",
    },
}

ENTITY_RESPONSES: dict[str, dict[str, Any]] = {
    "emergency": {
        "diagnoses": ["Acute ST-elevation myocardial infarction (STEMI)"],
        "medications": ["Aspirin 325mg", "Heparin IV", "Nitroglycerin SL"],
        "vitals": {"BP": "90/60", "HR": "110", "SpO2": "94%"},
        "procedures": ["12-lead ECG", "Troponin level", "Cardiology consult"],
        "icd10_codes": ["I21.0"],
    },
    "routine": {
        "diagnoses": ["Type 2 Diabetes Mellitus, controlled", "Essential Hypertension"],
        "medications": ["Metformin 1000mg BID", "Lisinopril 10mg daily"],
        "vitals": {"BP": "128/82", "HR": "76", "SpO2": "98%", "BMI": "31"},
        "procedures": ["HbA1c lab order", "Lipid panel"],
        "icd10_codes": ["E11.65", "I10"],
    },
    "follow_up": {
        "diagnoses": ["Post-operative recovery, uncomplicated"],
        "medications": ["Acetaminophen 500mg PRN", "Cephalexin 500mg QID"],
        "vitals": {"BP": "118/74", "HR": "72", "SpO2": "99%", "Temp": "98.6F"},
        "procedures": ["Wound inspection", "Suture removal"],
        "icd10_codes": ["Z48.812"],
    },
}

SAMPLE_NOTES: list[dict[str, str]] = [
    {
        "id": "note_001",
        "type": "emergency",
        "text": (
            "CC: Severe chest pain. 67M presents to ED with crushing substernal chest "
            "pain radiating to left arm, onset 45 minutes ago. Associated diaphoresis "
            "and nausea. PMH: HTN, HLD. Vitals: BP 90/60, HR 110, SpO2 94%. "
            "ECG: ST elevation leads II, III, aVF. Troponin I: 2.4 ng/mL (elevated). "
            "Assessment: STEMI. Plan: Aspirin 325mg, heparin bolus, nitro SL, "
            "emergent cardiology consult for cath lab."
        ),
    },
    {
        "id": "note_002",
        "type": "routine",
        "text": (
            "CC: Diabetes follow-up. 54F presents for routine DM2 management. "
            "Reports good medication compliance. No hypoglycemic episodes. "
            "Diet: following 1800 cal ADA diet. Exercise: walking 30 min 3x/week. "
            "Vitals: BP 128/82, HR 76, SpO2 98%, BMI 31. Labs: A1C 7.1 (improved "
            "from 8.2). BMP wnl. Assessment: DM2 with improving control. "
            "Plan: Continue metformin 1000mg BID, lisinopril 10mg daily. "
            "Recheck A1C in 3 months. Reinforce diet and exercise."
        ),
    },
    {
        "id": "note_003",
        "type": "follow_up",
        "text": (
            "CC: Post-op follow-up. 42M presents 10 days after laparoscopic "
            "cholecystectomy. Reports mild incisional tenderness, no fever, "
            "tolerating regular diet. Vitals: BP 118/74, HR 72, SpO2 99%, "
            "Temp 98.6F. Exam: Incisions clean, dry, intact. No erythema or "
            "drainage. Assessment: Uncomplicated post-op recovery. "
            "Plan: Remove steri-strips, complete antibiotic course (cephalexin "
            "500mg QID x 3 more days), resume normal activities gradually. "
            "Follow up PRN."
        ),
    },
]


# ---------------------------------------------------------------------------
# Pipeline steps (each instrumented with tracing)
# ---------------------------------------------------------------------------

# Create a global trace manager for the demo
manager = TraceManager(
    backend=LocalJsonBackend(output_dir="/tmp/kavosh_instrumented_traces"),
    project="kavosh-clinical-ai",
)


@traceable(manager, name="validate_input", run_type="chain")
def validate_input(note_text: str) -> dict[str, Any]:
    """Validate that the input note meets minimum requirements."""
    time.sleep(0.005)  # Simulate processing

    errors = []
    if not note_text or len(note_text.strip()) < 20:
        errors.append("Note text is too short (minimum 20 characters)")
    if len(note_text) > 50000:
        errors.append("Note text exceeds maximum length (50000 characters)")

    word_count = len(note_text.split())
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "word_count": word_count,
        "char_count": len(note_text),
    }


@traceable(manager, name="classify_note", run_type="llm")
def classify_note(note_text: str) -> dict[str, Any]:
    """Classify the clinical note into a category."""
    time.sleep(random.uniform(0.08, 0.15))  # Simulate LLM latency

    # Simple keyword-based classification (simulating LLM)
    text_lower = note_text.lower()
    if any(kw in text_lower for kw in ["emergency", "ed ", "stemi", "acute", "severe"]):
        return CLASSIFICATION_RESPONSES["emergency"]
    elif any(kw in text_lower for kw in ["follow-up", "post-op", "post-operative"]):
        return CLASSIFICATION_RESPONSES["follow_up"]
    else:
        return CLASSIFICATION_RESPONSES["routine"]


@traceable(manager, name="extract_entities", run_type="llm")
def extract_entities(note_text: str, note_type: str) -> dict[str, Any]:
    """Extract clinical entities from the note."""
    time.sleep(random.uniform(0.1, 0.2))  # Simulate LLM latency

    return ENTITY_RESPONSES.get(note_type, ENTITY_RESPONSES["routine"])


@traceable(manager, name="generate_summary", run_type="llm")
def generate_summary(
    note_text: str,
    classification: dict[str, Any],
    entities: dict[str, Any],
) -> str:
    """Generate a structured clinical summary."""
    time.sleep(random.uniform(0.12, 0.25))  # Simulate LLM latency

    category = classification.get("category", "Unknown")
    diagnoses = ", ".join(entities.get("diagnoses", []))
    medications = ", ".join(entities.get("medications", []))

    summary = (
        f"[{category}] {diagnoses}. "
        f"Current medications: {medications}. "
        f"Key vitals recorded. "
        f"See entities for full extraction."
    )
    return summary


@traceable(manager, name="assemble_output", run_type="chain")
def assemble_output(
    note_id: str,
    classification: dict[str, Any],
    entities: dict[str, Any],
    summary: str,
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the final structured output."""
    time.sleep(0.003)

    return {
        "note_id": note_id,
        "classification": classification,
        "entities": entities,
        "summary": summary,
        "metadata": {
            "word_count": validation["word_count"],
            "pipeline_version": "v2.1",
            "model": "gpt-4o (simulated)",
        },
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_clinical_note(note: dict[str, str]) -> dict[str, Any]:
    """
    Process a single clinical note through the full pipeline.

    Each step is automatically traced via the @traceable decorator.
    When running inside an active trace context, all steps become
    child runs of that trace.
    """
    note_id = note["id"]
    note_text = note["text"]

    with manager.trace(
        name=f"process_note_{note_id}",
        tags=["clinical", "pipeline", "demo"],
        metadata={"note_id": note_id},
    ):
        # Step 1: Validate
        validation = validate_input(note_text)
        if not validation["valid"]:
            return {"note_id": note_id, "error": validation["errors"]}

        # Step 2: Classify
        classification = classify_note(note_text)

        # Step 3: Extract entities
        entities = extract_entities(note_text, note["type"])

        # Step 4: Generate summary
        summary = generate_summary(note_text, classification, entities)

        # Step 5: Assemble output
        result = assemble_output(note_id, classification, entities, summary, validation)

    return result


def main() -> None:
    """Process all sample notes through the instrumented pipeline."""
    random.seed(42)

    print("=" * 60)
    print("Instrumented Clinical Note Processing Pipeline")
    print("=" * 60)
    print(f"\nProcessing {len(SAMPLE_NOTES)} clinical notes...\n")

    results = []
    for note in SAMPLE_NOTES:
        print(f"--- Processing: {note['id']} ({note['type']}) ---")
        result = process_clinical_note(note)
        results.append(result)

        # Print summary
        if "error" not in result:
            print(f"  Category: {result['classification']['category']} "
                  f"(confidence: {result['classification']['confidence']})")
            print(f"  Diagnoses: {', '.join(result['entities']['diagnoses'])}")
            print(f"  Summary: {result['summary'][:80]}...")
        else:
            print(f"  Error: {result['error']}")
        print()

    print(f"\nProcessed {len(results)} notes.")
    print("Traces saved to /tmp/kavosh_instrumented_traces/")
    print("\nTo analyze traces, run:")
    print("  python -m src.trace_analyzer")


if __name__ == "__main__":
    main()
