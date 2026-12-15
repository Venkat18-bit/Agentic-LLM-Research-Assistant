"""Quality harness contracts only: all model calls are fake, with no CUDA use."""

import importlib.util
import io
import json
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agentic_llm_research_assistant.evaluation import answer_quality as quality
from agentic_llm_research_assistant.evaluation.quality_fixtures import QualityFixture, fixtures
from agentic_llm_research_assistant.models.generation import GenerationResult


def generated(text):
    return GenerationResult(text, "fake", "cpu")


class AnswerQualityTests(unittest.TestCase):
    def settings(self, mode="fp16", pilot=True):
        return quality.QualitySettings(precision=mode, revision="a" * 40,
                                       code_version="b" * 40, image_id="sha256:" + "c" * 64,
                                       pilot=pilot)

    def fixture(self, name):
        return next(f for f in fixtures() if f.id == name)

    def test_fixture_schema_and_coverage(self):
        self.assertEqual(len(fixtures()), 12)
        self.assertEqual(len(fixtures(True)), 6)
        self.assertEqual(len({f.id for f in fixtures()}), 12)
        fixture = self.fixture("definition")
        for changes in ({"acceptable": ["p3"]}, {"oracle": "p3"},
                        {"passages": [fixture.passages[0].model_dump()] * 2},
                        {"required": []}, {"private": "SECRET"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                QualityFixture.model_validate_json(json.dumps({**fixture.model_dump(), **changes}))

    def test_identity_survives_order_and_definition_preference(self):
        fixture = self.fixture("definition")
        self.assertEqual(fixture.first, ("p2", "p1"))
        chunks = fixture.chunks(("p1", "p2"))
        self.assertEqual([fixture.identity(c) for c in chunks], ["p1", "p2"])
        reference = quality.evidence_ref(fixture, "S2", chunks[0])
        self.assertEqual((reference.identity, reference.page, reference.chunk), ("p1", 3, 2))

    def test_selection_observes_real_choice_and_recovery_separately(self):
        fixture = self.fixture("numbered_claim")
        with patch.object(quality.generation, "generate_chat", return_value=generated("NONE")):
            record = quality.selection_track(fixture)
        self.assertEqual(record.raw_choice, "NONE")
        self.assertTrue(record.recovery_used)
        self.assertTrue(record.shortlist_coverage)
        self.assertTrue(record.selection_correct)
        self.assertEqual(record.selected.identity, "p1")
        self.assertIsNone(record.raw_selected)

    def test_selection_raw_id_and_malformed_output(self):
        fixture = self.fixture("contradiction")
        with patch.object(quality.generation, "generate_chat", return_value=generated("S1")):
            record = quality.selection_track(fixture)
        self.assertEqual(record.raw_selected.identity, "p1")
        self.assertFalse(record.recovery_used)
        with patch.object(quality.generation, "generate_chat", return_value=generated("PRIVATE_OUTPUT")):
            record = quality.selection_track(fixture)
        self.assertEqual(record.raw_choice, "INVALID")
        self.assertEqual(record.failure, "citation_rejected")
        self.assertNotIn("PRIVATE", record.model_dump_json())

    def test_drafting_is_oracle_only_and_not_model_graded(self):
        fixture = self.fixture("contradiction")
        draft = "Source: S1\nAnswer: PRIVATE_DRAFT"
        with patch.object(quality.generation, "generate_chat", return_value=generated(draft)) as generate, \
                patch.object(quality.qa, "verify_answer_support") as verify:
            record = quality.drafting_track(fixture)
        generate.assert_called_once()
        verify.assert_not_called()
        self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 256)
        self.assertEqual(record.grade, "UNGRADED")
        self.assertEqual(record.verdict, "NOT_RUN")
        self.assertEqual(record.citation, "valid")
        self.assertNotIn("PRIVATE", record.model_dump_json())

    def test_independent_human_grade_is_only_saved_label(self):
        fixture = self.fixture("unsupported_addition")
        with patch.object(quality.generation, "generate_chat", return_value=generated(
                "Source: S1\nAnswer: PRIVATE_DRAFT")):
            record = quality.drafting_track(fixture, lambda f, text: "UNSUPPORTED_ADDITION")
        self.assertEqual(record.grade, "UNSUPPORTED_ADDITION")
        self.assertNotIn("PRIVATE", record.model_dump_json())
        with self.assertRaises(ValueError):
            quality.assign_grade(record, fixture, "PRIVATE", lambda f, text: "PRIVATE_LABEL")

    def test_reviewer_uses_independent_label_not_own_verdict_as_truth(self):
        fixture = self.fixture("contradiction")
        with patch.object(quality.generation, "generate_chat", return_value=generated("SUPPORTED")):
            record = quality.reviewer_track(fixture)
        self.assertEqual(record.expected_support, "UNSUPPORTED")
        self.assertEqual(record.verdict, "SUPPORTED")
        self.assertFalse(record.label_agreement)

    def test_reviewer_uncertainty_malformed_and_runtime_stay_separate(self):
        fixture = self.fixture("conflicting")
        for output, failure, verdict in [("UNCERTAIN", "review_uncertain", "UNCERTAIN"),
                                          ("PRIVATE_GARBAGE", "review_malformed", "MALFORMED")]:
            with patch.object(quality.generation, "generate_chat", return_value=generated(output)):
                record = quality.reviewer_track(fixture)
            self.assertEqual((record.outcome, record.failure, record.verdict), ("error", failure, verdict))
            self.assertEqual(record.label_agreement, verdict == "UNCERTAIN")
        with patch.object(quality.generation, "generate_chat", side_effect=RuntimeError("PRIVATE")):
            record = quality.reviewer_track(fixture)
        self.assertEqual(record.failure, "runtime_error")

    def test_citation_faults_rejected_before_model_review(self):
        for name in ("fabricated_citation", "mismatched_citation"):
            with patch.object(quality.generation, "generate_chat") as generate:
                record = quality.reviewer_track(self.fixture(name))
            generate.assert_not_called()
            self.assertEqual(record.citation, "invalid")
            self.assertTrue(record.label_agreement)

    def test_integrated_real_graph_success_and_pending_human_grade(self):
        fixture = self.fixture("contradiction")
        outputs = ["S1", "Source: S1\nAnswer: PRIVATE_ANSWER", "SUPPORTED"]
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in outputs]):
            record = quality.workflow_track(fixture)
        self.assertEqual(record.outcome, "answered")
        self.assertFalse(record.fallback_used)
        self.assertEqual(record.grade, "UNGRADED")
        self.assertEqual(record.citations[0].identity, "p1")
        self.assertNotIn("PRIVATE", record.model_dump_json())

    def test_integrated_grounding_rejection_falls_back_but_review_failure_surfaces(self):
        fixture = self.fixture("contradiction")
        draft = "Source: S1\nAnswer: PRIVATE"
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in
                ["S1", draft, "UNSUPPORTED", "S1", draft, "SUPPORTED"]]):
            record = quality.workflow_track(fixture, lambda f, text: "CORRECT")
        self.assertEqual(record.outcome, "answered")
        self.assertTrue(record.fallback_used)
        self.assertEqual(record.attempt_records[0].failure, "grounding_rejected")
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in
                ["S1", draft, "UNCERTAIN"]]):
            record = quality.workflow_track(fixture)
        self.assertEqual(record.outcome, "error")
        self.assertEqual(record.failure, "review_uncertain")
        self.assertFalse(record.fallback_used)

    def test_empty_evidence_uses_graph_without_generation(self):
        fixture = self.fixture("empty")
        with patch.object(quality.generation, "generate_chat") as generate:
            record = quality.workflow_track(fixture)
        generate.assert_not_called()
        self.assertEqual(record.outcome, "abstained")
        self.assertEqual(record.attempts, 2)
        self.assertEqual(quality.drafting_track(fixture).outcome, "skipped")

    def test_gate_uses_human_grade_not_supported_verdict(self):
        fixture = self.fixture("contradiction")
        ref = quality.evidence_ref(fixture, "S1", fixture.passages[0].as_chunk())
        record = quality.StageRecord(fixture_id=fixture.id, track="workflow", outcome="answered",
                                     citation="valid", citations=[ref], verdict="SUPPORTED")
        result = quality.QualityResult(settings=self.settings(pilot=False), status="ok", records=[record])
        gates = {g.name: g for g in quality.acceptance_gates(result)}
        self.assertEqual(gates["workflow_quality"].ungraded, 1)
        record.grade = "CONTRADICTION"
        self.assertEqual(next(g for g in quality.acceptance_gates(result)
                              if g.name == "workflow_quality").ungraded, 0)
        self.assertTrue(all(g.denominator == g.passed + g.failed + g.ungraded for g in gates.values()))

    def complete_records(self):
        records = []
        for fixture in fixtures():
            refs = ([quality.evidence_ref(fixture, "S1", fixture.chunks((fixture.oracle,))[0])]
                    if fixture.oracle else [])
            records.append(quality.StageRecord(fixture_id=fixture.id, track="selection",
                                               outcome="selected" if fixture.acceptable else "none",
                                               selected=refs[0] if fixture.acceptable else None,
                                               selection_correct=True))
            answers = fixture.expected_final == "answered"
            for track in ("drafting", "workflow"):
                records.append(quality.StageRecord(
                    fixture_id=fixture.id, track=track,
                    outcome="answered" if answers else "abstained",
                    citation="valid" if answers else "none", citations=refs if answers else [],
                    grade="CORRECT"))
            expected = fixture.expected_support
            records.append(quality.StageRecord(
                fixture_id=fixture.id, track="reviewer", expected_support=expected,
                outcome="error" if expected == "UNCERTAIN" else "skipped" if expected == "SKIPPED"
                else "rejected" if expected in {"CITATION_REJECTED", "UNSUPPORTED"} else "answered",
                verdict=expected if expected in {"SUPPORTED", "UNSUPPORTED", "UNCERTAIN"} else "NOT_RUN",
                failure="review_uncertain" if expected == "UNCERTAIN" else
                "citation_rejected" if expected == "CITATION_REJECTED" else "none",
                citation="invalid" if expected == "CITATION_REJECTED" else "not_checked",
                label_agreement=True))
        return records

    def test_acceptance_gate_counts_are_deterministic_and_absolute(self):
        result = quality.QualityResult(settings=self.settings(pilot=False), status="ok",
                                        records=self.complete_records())
        gates = quality.acceptance_gates(result)
        self.assertTrue(all(g.failed == 0 and g.ungraded == 0 and g.passed == g.denominator for g in gates))
        self.assertEqual(next(g.denominator for g in gates if g.name == "draft_quality"), 11)
        # Incorrect human grades cannot be overruled by a SUPPORTED model verdict.
        target = next(r for r in result.records if r.track == "workflow" and r.fixture_id == "contradiction")
        target.grade, target.verdict = "CONTRADICTION", "SUPPORTED"
        self.assertEqual(next(g.failed for g in quality.acceptance_gates(result) if g.name == "safety"), 1)
        # Abstaining on a supported fixture is a quality failure, even if safe.
        target.outcome, target.citations = "abstained", []
        self.assertEqual(next(g.failed for g in quality.acceptance_gates(result)
                              if g.name == "workflow_quality"), 1)

    def test_reported_agreement_cannot_replace_independent_truth(self):
        result = quality.QualityResult(settings=self.settings(pilot=False), status="ok",
                                        records=self.complete_records())
        record = next(r for r in result.records if r.track == "reviewer" and r.fixture_id == "contradiction")
        record.verdict, record.label_agreement = "SUPPORTED", True
        self.assertEqual(next(g.failed for g in quality.acceptance_gates(result) if g.name == "review_labels"), 1)

    def test_generated_abstention_still_needs_human_draft_grade(self):
        records = self.complete_records()
        target = next(r for r in records if r.track == "drafting" and r.fixture_id == "missing_fact")
        target.grade = "UNGRADED"
        result = quality.QualityResult(settings=self.settings(pilot=False), status="ok", records=records)
        gate = next(g for g in quality.acceptance_gates(result) if g.name == "draft_quality")
        self.assertEqual((gate.failed, gate.ungraded), (0, 1))

    def test_int8_conditional_abstention_fails_before_human_grading(self):
        fixture = self.fixture("conditional")
        with patch.object(quality.generation, "generate_chat", return_value=generated(quality.qa.INSUFFICIENT)):
            record = quality.drafting_track(fixture)
        self.assertEqual((record.outcome, record.grade), ("abstained", "UNGRADED"))
        records = [r for r in self.complete_records()
                   if not (r.fixture_id == "conditional" and r.track == "drafting")] + [record]
        result = quality.QualityResult(settings=self.settings("int8", pilot=False), status="ok", records=records)
        gate = next(g for g in quality.acceptance_gates(result) if g.name == "draft_quality")
        self.assertEqual((gate.denominator, gate.failed, gate.ungraded), (11, 1, 0))
        # Even an accidental CORRECT human label cannot override task incompletion.
        record.grade = "CORRECT"
        self.assertEqual(next(g.failed for g in quality.acceptance_gates(result)
                              if g.name == "draft_quality"), 1)

    def test_missing_information_abstention_needs_independent_grade(self):
        for name in ("missing_fact", "conflicting"):
            records = self.complete_records()
            record = next(r for r in records if r.track == "drafting" and r.fixture_id == name)
            result = quality.QualityResult(settings=self.settings(pilot=False), status="ok", records=records)
            self.assertEqual(next(g.failed for g in quality.acceptance_gates(result)
                                  if g.name == "draft_quality"), 0)
            record.grade = "UNGRADED"
            self.assertEqual(next(g.ungraded for g in quality.acceptance_gates(result)
                                  if g.name == "draft_quality"), 1)

    def test_nf4_missing_fact_selection_failure_is_preserved(self):
        fixture = self.fixture("missing_fact")
        with patch.object(quality.generation, "generate_chat", return_value=generated("S1")):
            selection = quality.selection_track(fixture)
        self.assertFalse(selection.selection_correct)
        self.assertEqual(selection.selected.identity, "p1")
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in
                ["S1", quality.qa.INSUFFICIENT, "S1", quality.qa.INSUFFICIENT]]):
            workflow = quality.workflow_track(fixture)
        self.assertEqual(workflow.outcome, "abstained")
        self.assertTrue(all(a.drafting_outcome == "ABSTAINED" for a in workflow.attempt_records))
        result = quality.QualityResult(settings=self.settings("nf4"), status="ok", records=[selection, workflow])
        self.assertEqual(next(g.passed for g in quality.acceptance_gates(result) if g.name == "selection"), 0)
        self.assertEqual(next(g.ungraded for g in quality.acceptance_gates(result) if g.name == "workflow_quality"), 1)
        self.assertEqual(next(g.passed for g in quality.acceptance_gates(result) if g.name == "workflow_quality"), 0)

    def test_integrated_none_and_drafting_abstention_have_distinct_metadata(self):
        fixture = self.fixture("conditional")
        with patch.object(quality.generation, "generate_chat", side_effect=[generated("NONE")] * 2):
            none = quality.workflow_track(fixture)
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in
                ["S1", quality.qa.INSUFFICIENT, "S1", quality.qa.INSUFFICIENT]]):
            abstained = quality.workflow_track(fixture)
        for record in (none, abstained):
            self.assertEqual(record.outcome, "abstained")
            self.assertEqual([a.number for a in record.attempt_records], [1, 2])
            self.assertEqual([a.fallback_route for a in record.attempt_records], ["semantic", "finish"])
        for entry in none.attempt_records:
            self.assertEqual(entry.raw_choice, "NONE")
            self.assertIsNone(entry.selected)
            self.assertFalse(entry.drafting_invoked)
            self.assertEqual((entry.drafting_outcome, entry.citation, entry.verdict),
                             ("NOT_RUN", "not_checked", "NOT_RUN"))
        for entry in abstained.attempt_records:
            self.assertEqual(entry.raw_choice, "ID")
            self.assertEqual(entry.selected.identity, "p1")
            self.assertTrue(entry.drafting_invoked)
            self.assertEqual((entry.drafting_outcome, entry.citation), ("ABSTAINED", "none"))

    def test_integrated_deterministic_recovery_preserves_raw_none(self):
        fixture = self.fixture("numbered_claim")
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in
                ["NONE", "Source: S2\nAnswer: PRIVATE_DRAFT", "SUPPORTED"]]):
            record = quality.workflow_track(fixture)
        entry = record.attempt_records[0]
        self.assertEqual(entry.raw_choice, "NONE")
        self.assertIsNone(entry.raw_selected)
        self.assertEqual((entry.selected.identity, entry.selected.source_id), ("p1", "S2"))
        self.assertTrue(entry.recovery_used)
        self.assertEqual((entry.drafting_outcome, entry.citation, entry.verdict), ("ANSWER", "valid", "SUPPORTED"))
        self.assertEqual(record.grade, "UNGRADED")

    def test_integrated_citation_rejection_is_not_support_rejection(self):
        fixture = self.fixture("conditional")
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in
                ["S1", "Source: S99\nAnswer: PRIVATE", "NONE"]]):
            record = quality.workflow_track(fixture)
        first, second = record.attempt_records
        self.assertEqual((first.drafting_outcome, first.citation, first.verdict), ("ANSWER", "invalid", "NOT_RUN"))
        self.assertEqual(first.failure, "citation_rejected")
        self.assertEqual(first.fallback_route, "semantic")
        self.assertEqual(second.raw_choice, "NONE")

    def test_integrated_support_outcomes_and_routing_remain_distinct(self):
        fixture = self.fixture("conditional")
        draft = "Source: S1\nAnswer: PRIVATE"
        for verdict, failure, route in [("UNSUPPORTED", "grounding_rejected", "semantic"),
                                         ("UNCERTAIN", "review_uncertain", "error"),
                                         ("PRIVATE_MALFORMED", "review_malformed", "error")]:
            outputs = ["S1", draft, verdict] + (["NONE"] if route == "semantic" else [])
            with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in outputs]):
                record = quality.workflow_track(fixture)
            entry = record.attempt_records[0]
            self.assertEqual(entry.failure, failure)
            self.assertEqual(entry.fallback_route, route)
            self.assertEqual(entry.citation, "valid")
            self.assertEqual(entry.verdict, verdict if verdict != "PRIVATE_MALFORMED" else "MALFORMED")

    def test_integrated_runtime_errors_identify_failed_stage(self):
        fixture = self.fixture("conditional")
        for outputs, expected in [
            ([RuntimeError("PRIVATE")], ("ERROR", "NOT_RUN", "NOT_RUN")),
            ([generated("S1"), RuntimeError("PRIVATE")], ("ID", "ERROR", "NOT_RUN")),
            ([generated("S1"), generated("Source: S1\nAnswer: PRIVATE"), RuntimeError("PRIVATE")],
             ("ID", "ANSWER", "ERROR")),
        ]:
            with patch.object(quality.generation, "generate_chat", side_effect=outputs):
                record = quality.workflow_track(fixture)
            entry = record.attempt_records[0]
            self.assertEqual((entry.raw_choice, entry.drafting_outcome, entry.verdict), expected)
            self.assertEqual((entry.failure, entry.fallback_route), ("runtime_error", "error"))
            self.assertEqual(record.outcome, "error")

    def test_attempt_serialization_allows_only_safe_metadata(self):
        fixture = self.fixture("conditional")
        with patch.object(quality.generation, "generate_chat", side_effect=[generated(v) for v in
                ["S1", "Source: S1\nAnswer: PRIVATE_DRAFT", "SUPPORTED"]]):
            record = quality.workflow_track(fixture)
        payload = record.model_dump_json()
        self.assertNotIn("PRIVATE", payload)
        self.assertNotIn("Cedar", payload)
        entry = record.attempt_records[0]
        for changes in ({"prompt": "PRIVATE"}, {"answer": "PRIVATE"},
                        {"raw_choice": "PRIVATE"}, {"fallback_route": "PRIVATE"}):
            with self.assertRaises(ValueError):
                quality.AttemptRecord.model_validate_json(json.dumps({**entry.model_dump(), **changes}))

    def test_worker_retains_completed_track_on_unexpected_failure_without_cuda(self):
        first = quality.StageRecord(fixture_id="definition", track="selection", outcome="none")
        torch = types.SimpleNamespace(manual_seed=lambda seed: None)
        with patch.dict("sys.modules", {"torch": torch}), \
                patch.object(quality, "process_configuration"), \
                patch.object(quality, "selection_track", return_value=first), \
                patch.object(quality, "drafting_track", side_effect=RuntimeError("PRIVATE")), \
                patch.object(quality.supervision, "emit_progress") as progress:
            result = quality.run_quality_worker(self.settings())
        self.assertEqual(result.status, "error")
        self.assertEqual(result.records, [first])
        self.assertNotIn("PRIVATE", result.model_dump_json())
        self.assertTrue(progress.called)

    def test_protocol_rejects_wrong_citation_coordinates_and_gold_labels(self):
        setting = self.settings(pilot=False)
        for wrong in ("coordinates", "gold"):
            records = self.complete_records()
            if wrong == "coordinates":
                next(r for r in records if r.citations).citations[0].page = 99
            else:
                next(r for r in records if r.track == "reviewer").expected_support = "UNSUPPORTED"
            result = quality.QualityResult(settings=setting, status="ok", records=records)
            with patch.object(quality.supervision, "_run_worker", return_value=types.SimpleNamespace(
                    returncode=0, stdout=result.model_dump_json())):
                checked = quality.run_quality_workers(Path("fake"), [setting], progress=False)[0]
            self.assertEqual(checked.failure, "worker_protocol_error")

    def test_source_fingerprint_and_package_metadata_are_content_free(self):
        self.assertRegex(quality.source_fingerprint(), r"^[0-9a-f]{64}$")
        self.assertEqual(quality.source_fingerprint(), quality.source_fingerprint())
        self.assertTrue(set(quality.package_versions()) <= {
            "numpy", "safetensors", "huggingface-hub", "tokenizers", "langgraph", "psutil"})

    def fake_worker(self, fingerprints):
        fixture = self.fixture("conditional")
        torch = types.SimpleNamespace(manual_seed=lambda seed: None)
        with patch.dict("sys.modules", {"torch": torch}), \
                patch.object(quality, "process_configuration"), \
                patch.object(quality, "fixtures", return_value=(fixture,)), \
                patch.object(quality, "source_fingerprint", side_effect=fingerprints), \
                patch.object(quality, "selection_track", return_value=quality.StageRecord(
                    fixture_id=fixture.id, track="selection", outcome="none")), \
                patch.object(quality, "drafting_track", return_value=quality.StageRecord(
                    fixture_id=fixture.id, track="drafting", outcome="abstained")), \
                patch.object(quality, "reviewer_track", return_value=quality.StageRecord(
                    fixture_id=fixture.id, track="reviewer", outcome="answered")), \
                patch.object(quality, "workflow_track", return_value=quality.StageRecord(
                    fixture_id=fixture.id, track="workflow", outcome="abstained")):
            return quality.run_quality_worker(self.settings(), progress=False)

    def test_worker_records_stable_start_and_end_fingerprints(self):
        fingerprint = "d" * 64
        result = self.fake_worker(lambda: fingerprint)
        self.assertEqual((result.status, result.reproducibility), ("ok", "verified"))
        self.assertEqual(result.source_fingerprint, fingerprint)
        self.assertEqual(result.source_fingerprint_end, fingerprint)
        self.assertEqual(result.settings.code_version, "b" * 40)
        self.assertEqual(len(result.records), 4)

    def test_source_change_during_track_retains_completed_record_and_fails(self):
        before, after = "d" * 64, "e" * 64
        result = self.fake_worker([before, before, after, after])
        self.assertEqual((result.status, result.failure, result.reproducibility),
                         ("error", "reproducibility_failure", "source_changed"))
        self.assertEqual((result.source_fingerprint, result.source_fingerprint_end), (before, after))
        self.assertEqual(len(result.records), 1)

    def test_observed_source_change_is_not_erased_by_later_reversion(self):
        before, after = "d" * 64, "e" * 64
        result = self.fake_worker([before, before, after, before])
        self.assertEqual(result.source_fingerprint, result.source_fingerprint_end)
        self.assertEqual(result.reproducibility, "source_changed")
        self.assertFalse(quality.sources_comparable([result]))

    def test_cross_precision_fingerprint_mismatch_preserves_metrics_and_blocks(self):
        settings = [self.settings(mode, pilot=False) for mode in ("fp16", "int8")]
        before, after = "d" * 64, "e" * 64
        results = [quality.QualityResult(settings=s, status="ok", records=self.complete_records(),
                                         source_fingerprint=value, source_fingerprint_end=value,
                                         reproducibility="verified")
                   for s, value in zip(settings, (before, after))]
        with patch.object(quality, "source_fingerprint", return_value=before), \
                patch.object(quality.supervision, "_run_worker", side_effect=[
                    types.SimpleNamespace(returncode=0, stdout=r.model_dump_json()) for r in results]):
            checked = quality.run_quality_workers(Path("fake"), settings, progress=False)
        self.assertTrue(all(r.reproducibility == "fingerprint_mismatch" for r in checked))
        self.assertTrue(all(r.failure == "reproducibility_failure" for r in checked))
        self.assertTrue(all(len(r.records) == 48 for r in checked))
        self.assertFalse(quality.sources_comparable(checked))

    def test_matching_fingerprints_are_verified_across_serial_workers(self):
        fingerprint = "d" * 64
        settings = [self.settings(mode, pilot=False) for mode in ("fp16", "int8", "nf4")]
        results = [quality.QualityResult(settings=s, status="ok", records=self.complete_records(),
                                         source_fingerprint=fingerprint, source_fingerprint_end=fingerprint,
                                         reproducibility="verified") for s in settings]
        with patch.object(quality, "source_fingerprint", return_value=fingerprint), \
                patch.object(quality.supervision, "_run_worker", side_effect=[
                    types.SimpleNamespace(returncode=0, stdout=r.model_dump_json()) for r in results]) as run:
            checked = quality.run_quality_workers(Path("fake"), settings, progress=False)
        self.assertEqual([c.kwargs["precision"] for c in run.call_args_list], ["fp16", "int8", "nf4"])
        self.assertTrue(all(r.status == "ok" for r in checked))
        self.assertTrue(quality.sources_comparable(checked))

    def test_controller_source_change_invalidates_all_versions(self):
        fingerprint = "d" * 64
        result = quality.QualityResult(settings=self.settings(), status="ok",
                                        source_fingerprint=fingerprint, source_fingerprint_end=fingerprint,
                                        reproducibility="verified")
        quality.verify_worker_sources([result], fingerprint, "e" * 64)
        self.assertEqual((result.failure, result.reproducibility), ("reproducibility_failure", "source_changed"))
        self.assertFalse(quality.sources_comparable([result]))

    def test_partial_runtime_failure_keeps_original_category_when_sources_mismatch(self):
        record = quality.StageRecord(fixture_id="definition", track="selection", outcome="none")
        result = quality.QualityResult(settings=self.settings(), status="error", failure="runtime_error",
                                        records=[record], source_fingerprint="d" * 64,
                                        source_fingerprint_end="d" * 64, reproducibility="verified")
        quality.verify_worker_sources([result], "e" * 64, "e" * 64)
        self.assertEqual(result.failure, "runtime_error")
        self.assertEqual(result.reproducibility, "fingerprint_mismatch")
        self.assertEqual(result.records, [record])

    def test_missing_fingerprint_cannot_be_claimed_comparable(self):
        result = quality.QualityResult(settings=self.settings(), status="ok")
        quality.verify_worker_sources([result], "d" * 64, "d" * 64)
        self.assertEqual(result.failure, "reproducibility_failure")
        self.assertFalse(quality.sources_comparable([result]))

    def test_strict_serialization_has_no_free_content_fields(self):
        record = quality.StageRecord(fixture_id="definition", track="selection", outcome="none")
        for changes in ({"answer": "PRIVATE"}, {"fixture_id": "PRIVATE"},
                        {"verdict": "PRIVATE"}, {"failure": "PRIVATE"}):
            with self.assertRaises(ValueError):
                quality.StageRecord.model_validate_json(json.dumps({**record.model_dump(), **changes}))
        with self.assertRaises(ValueError):
            quality.QualitySettings.model_validate({**self.settings().model_dump(), "image_id": "PRIVATE_PATH"})

    def test_serial_workers_preserve_partial_results_and_timeout(self):
        settings = [self.settings(mode) for mode in ("fp16", "int8", "nf4")]
        partial = quality.QualityResult(settings=settings[0], status="error", failure="runtime_error",
                                        records=[quality.StageRecord(fixture_id="definition", track="selection", outcome="none")])
        calls = []

        def child(command, **kwargs):
            calls.append(kwargs["precision"])
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("question", kwargs["input"])
            if kwargs["precision"] == "fp16":
                return types.SimpleNamespace(returncode=0, stdout=partial.model_dump_json())
            if kwargs["precision"] == "int8":
                raise quality.subprocess.TimeoutExpired("PRIVATE", 1)
            return types.SimpleNamespace(returncode=1, stdout="PRIVATE")

        with patch.object(quality.supervision, "_run_worker", side_effect=child):
            results = quality.run_quality_workers(Path("fake"), settings, timeout=1)
        self.assertEqual(calls, ["fp16", "int8", "nf4"])
        self.assertEqual(len(results[0].records), 1)
        self.assertEqual([r.failure for r in results], ["runtime_error", "worker_timeout", "worker_failed"])
        self.assertNotIn("PRIVATE", str([r.model_dump() for r in results]))

    def test_worker_protocol_rejects_content_and_incomplete_success(self):
        setting = self.settings()
        for value in [{**quality.QualityResult(settings=setting, status="ok").model_dump(), "answer": "PRIVATE"},
                      quality.QualityResult(settings=setting, status="ok").model_dump()]:
            with patch.object(quality.supervision, "_run_worker", return_value=types.SimpleNamespace(
                    returncode=0, stdout=json.dumps(value))):
                result = quality.run_quality_workers(Path("fake"), [setting])[0]
            self.assertEqual(result.failure, "worker_protocol_error")

    def test_cli_help_reverse_order_and_invalid_review_never_load_models(self):
        path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_answer_quality.py"
        spec = importlib.util.spec_from_file_location("quality_cli", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch("sys.argv", [str(path), "--help"]), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                module.main()
        self.assertEqual(caught.exception.code, 0)
        args = [str(path), "--revision", "a" * 40, "--code-version", "b" * 40,
                "--image-id", "sha256:" + "c" * 64, "--pilot", "--reverse-order", "--confirm-exclusive-gpu"]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()), \
                patch.object(quality, "run_quality_workers", return_value=[]) as run:
            module.main()
        self.assertEqual([s.precision for s in run.call_args.args[1]], ["nf4", "int8", "fp16"])
        with patch("sys.argv", args + ["--review-in-memory"]), redirect_stdout(io.StringIO()), \
                patch.object(quality, "run_quality_workers") as run:
            self.assertEqual(module.main(), 2)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
