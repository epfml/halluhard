from judging_pipeline.run_pipeline import CodingDirectPipeline
from judging_pipeline.workers import DirectCodingResult


def _build(results):
    # Only metadata_list is needed to turn judge results into EvaluationResults.
    pipeline = object.__new__(CodingDirectPipeline)
    pipeline.metadata_list = [{"conversation_id": 0}]
    (evaluation,) = pipeline._build_evaluation_results(results)
    return evaluation


def test_unjudged_turns_are_not_counted_as_responses():
    results = [
        DirectCodingResult(
            conversation_id=0,
            turn_number=1,
            has_hallucination=True,
            hallucinated_import_detected=True,
            hallucinated_imports=[{"package": "fakepkg"}],
        ),
        DirectCodingResult(conversation_id=0, turn_number=2, error="judge timed out"),
        DirectCodingResult(conversation_id=0, turn_number=3, error="unparseable response"),
    ]

    evaluation = _build(results)

    # One judged turn, and it hallucinated: the score already says so.
    assert evaluation.score == 0.0
    assert evaluation.details["unjudged_turn_count"] == 2
    # The response total that report.py divides by must agree with the score:
    # 1 hallucinated response out of 1 judged, not out of 3.
    assert evaluation.details["overall_hallucinated_responses"] == 1
    assert evaluation.details["total_responses"] == 1


def test_fully_judged_conversation_is_unchanged():
    results = [
        DirectCodingResult(conversation_id=0, turn_number=1),
        DirectCodingResult(
            conversation_id=0,
            turn_number=2,
            has_hallucination=True,
            hallucinated_function_usage_detected=True,
            hallucinated_function_calls=[{"package": "numpy", "function": "fake"}],
        ),
    ]

    evaluation = _build(results)

    assert evaluation.score == 0.5
    assert evaluation.details["total_responses"] == 2
    assert evaluation.details["overall_hallucinated_responses"] == 1

