"""Task 19 synthetic data, completion masking, QLoRA loading and private metrics."""
import copy
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from agentic_llm_research_assistant.finetuning import experiment as ex, comparison as ev


class QLoRATests(unittest.TestCase):
    def test_nonfinite_adapter_gradients_abort_before_optimizer_step(self):
        model = MagicMock()
        model.named_parameters.return_value = [("q.lora_A", types.SimpleNamespace(requires_grad=True, grad=object()))]
        torch = MagicMock()
        torch.isfinite.return_value.all.return_value.item.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Nonfinite adapter gradients"):
            ex.finite_adapter_gradients(model, torch)
        torch.isfinite.return_value.all.return_value.item.return_value = True
        ex.finite_adapter_gradients(model, torch)

    def test_training_guard_rejects_base_or_missing_gradients(self):
        for name, parameter in (("base.weight", types.SimpleNamespace(requires_grad=False, grad=object())),
                                ("q.lora_A", types.SimpleNamespace(requires_grad=True, grad=None))):
            model = MagicMock()
            model.named_parameters.return_value = [(name, parameter)]
            with self.assertRaises(RuntimeError):
                ex.finite_adapter_gradients(model, MagicMock())

    def settings(self):
        return ex.Settings("a" * 40, "b" * 40)

    def test_sizes_categories_and_originality(self):
        splits = ex.load_splits()
        self.assertEqual({k: len(v) for k, v in splits.items()}, dict(train=24, validation=6, heldout=10))
        for items in splits.values():
            self.assertEqual({r["category"] for r in items}, {"factual", "condition", "missing", "scope", "citation"})

    def test_cross_split_duplicates_and_near_duplicates_are_rejected(self):
        splits = ex.load_splits()
        duplicate = copy.deepcopy(splits["train"][0])
        duplicate["id"] = "t19-validation-99"
        splits["validation"].append(duplicate)
        with self.assertRaises(ValueError):
            ex.validate_splits(splits)

    def test_original_evaluation_domains_are_not_training_material(self):
        splits = ex.load_splits()
        splits["train"][0]["passages"] = ["The lantern register has a new design."]
        with self.assertRaises(ValueError):
            ex.validate_splits(splits)

    def test_invalid_reference_source_is_rejected(self):
        splits = ex.load_splits()
        splits["train"][0]["answer"] = "Source: S99\nAnswer: Six."
        with self.assertRaises(ValueError):
            ex.validate_splits(splits)

    def test_settings_require_pins_and_bounded_hyperparameters(self):
        self.assertEqual(self.settings().rank, 8)
        for kwargs in (dict(rank=32), dict(sequence_length=4096), dict(epochs=0), dict(accumulation=0)):
            with self.assertRaises(ValueError):
                ex.Settings("a" * 40, "b" * 40, **kwargs)
        with self.assertRaises(ValueError):
            ex.Settings("main", "HEAD")

    def test_accumulation_groups_cover_data_once_and_preserve_short_final_batch(self):
        groups = ex.epoch_groups(7, 3, 19, 0)
        self.assertEqual([len(g) for g in groups], [3, 3, 1])
        self.assertEqual(sorted(i for g in groups for i in g), list(range(7)))
        self.assertEqual(groups, ex.epoch_groups(7, 3, 19, 0))
        self.assertNotEqual(groups, ex.epoch_groups(7, 3, 19, 1))

    def test_no_heldout_expected_answers_or_rubrics_in_prompt(self):
        item = ex.load_splits()["heldout"][0]
        prompt = ex.messages(item)
        self.assertEqual([m["role"] for m in prompt], ["system", "user"])
        self.assertNotIn(item["answer"], prompt[1]["content"])
        self.assertNotIn("required", prompt[1]["content"])

    def test_completion_only_labels_and_eos_retained(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = [[1, 2, 3], [1, 2, 3, 4, 5, 99]]
        row = ex.encode(tokenizer, ex.load_splits()["train"][0], 384)
        self.assertEqual(row["labels"], [-100, -100, -100, 4, 5, 99])
        for call in tokenizer.apply_chat_template.call_args_list:
            self.assertIs(call.kwargs["return_dict"], False)

    def test_chat_tokenization_rejects_unexpected_mapping_instead_of_counting_keys(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = {"input_ids": [1, 2], "attention_mask": [1, 1]}
        with self.assertRaises(ValueError):
            ex.chat_tokens(tokenizer, [], True)

    def test_no_silent_truncation_or_chat_boundary_guessing(self):
        for prefix, full, limit in (([1], [2, 3], 384), ([1], [1, 2, 3], 2)):
            tokenizer = MagicMock()
            tokenizer.apply_chat_template.side_effect = [prefix, full]
            with self.assertRaises(ValueError):
                ex.encode(tokenizer, ex.load_splits()["train"][0], limit)

    def test_missing_dependencies_fail_before_cuda_import(self):
        with patch.object(ex, "dependencies", return_value={"compatible_pins": False}):
            with self.assertRaises(RuntimeError):
                ex.load_base(self.settings())

    def test_nf4_loading_is_offline_and_device_zero_without_post_load_conversion(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True), float16="fp16")
        model = MagicMock(device="cuda:0", hf_device_map={"": 0})
        model.parameters.return_value = [types.SimpleNamespace(device="cuda:0")]
        model.buffers.return_value = []
        transformers = types.SimpleNamespace(AutoTokenizer=MagicMock(), AutoModelForCausalLM=MagicMock(), BitsAndBytesConfig=MagicMock())
        transformers.AutoModelForCausalLM.from_pretrained.return_value = model
        with patch.object(ex, "require_dependencies"), patch.dict(sys.modules, torch=torch, transformers=transformers):
            ex.load_base(self.settings())
        kwargs = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs["device_map"], {"": 0})
        self.assertTrue(kwargs["local_files_only"])
        self.assertEqual(kwargs["revision"], "a" * 40)
        self.assertTrue(kwargs["use_safetensors"])
        self.assertEqual(transformers.BitsAndBytesConfig.call_args.kwargs["bnb_4bit_quant_type"], "nf4")
        model.to.assert_not_called()

    def test_missing_device_map_requires_real_cuda_zero_parameters_and_buffers(self):
        model = types.SimpleNamespace(device="cuda:0", parameters=lambda: [types.SimpleNamespace(device="cuda:0")],
                                      buffers=lambda: [types.SimpleNamespace(device="cuda:0")])
        ex.verify_cuda_placement(model)
        for device in ("cpu", "meta", "cuda:1"):
            model.buffers = lambda: [types.SimpleNamespace(device=device)]
            with self.assertRaises(RuntimeError):
                ex.verify_cuda_placement(model)

    def test_missing_map_cannot_hide_cpu_parameters_or_empty_model(self):
        for parameters in ([], [types.SimpleNamespace(device="cpu")]):
            model = types.SimpleNamespace(device="cuda:0", parameters=lambda: parameters, buffers=lambda: [])
            with self.assertRaises(RuntimeError):
                ex.verify_cuda_placement(model)

    def test_cpu_offload_is_rejected(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True), float16="fp16")
        transformers = types.SimpleNamespace(AutoTokenizer=MagicMock(), AutoModelForCausalLM=MagicMock(), BitsAndBytesConfig=MagicMock())
        transformers.AutoModelForCausalLM.from_pretrained.return_value = MagicMock(device="cuda:0", hf_device_map={"a": "cpu"})
        with patch.object(ex, "require_dependencies"), patch.dict(sys.modules, torch=torch, transformers=transformers), self.assertRaises(RuntimeError):
            ex.load_base(self.settings())

    def test_only_adapter_parameters_are_trainable(self):
        model = MagicMock()
        model.named_parameters.return_value = [("q_proj.lora_A", types.SimpleNamespace(requires_grad=True))]
        peft = types.SimpleNamespace(LoraConfig=MagicMock(), get_peft_model=MagicMock(return_value=model), prepare_model_for_kbit_training=MagicMock())
        with patch.dict(sys.modules, peft=peft):
            self.assertIs(ex.attach_trainable(MagicMock(), self.settings()), model)
            model.named_parameters.return_value = [("base.weight", types.SimpleNamespace(requires_grad=True))]
            with self.assertRaises(RuntimeError):
                ex.attach_trainable(MagicMock(), self.settings())
        self.assertEqual(peft.LoraConfig.call_args.kwargs["target_modules"], ["q_proj", "v_proj"])

    def adapter(self, directory):
        path = Path(directory)
        weights = path / "adapter_model.safetensors"
        weights.write_bytes(b"synthetic fake adapter")
        (path / "experiment.json").write_text(json.dumps(dict(model_id=ex.MODEL_ID, settings=asdict(self.settings()),
                       dataset_sha256=ex.dataset_hash(), adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())))
        (path / "adapter_config.json").write_text(json.dumps(dict(base_model_name_or_path=ex.MODEL_ID, peft_type="LORA", bias="none")))
        return path

    def test_adapter_load_preserves_base_and_requires_matching_provenance(self):
        peft = types.SimpleNamespace(PeftModel=MagicMock())
        with tempfile.TemporaryDirectory(dir=ex.ROOT) as directory, patch.dict(sys.modules, peft=peft):
            path = self.adapter(directory)
            base = object()
            ex.load_adapter(base, path, self.settings())
            self.assertIs(peft.PeftModel.from_pretrained.call_args.args[0], base)
            self.assertFalse(peft.PeftModel.from_pretrained.call_args.kwargs["is_trainable"])
            with self.assertRaises(ValueError):
                ex.load_adapter(base, path, ex.Settings("c" * 40, "b" * 40))
            (path / "adapter_model.safetensors").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                ex.load_adapter(base, path, self.settings())

    def test_artifacts_must_be_fresh_and_ignored(self):
        with self.assertRaises(ValueError):
            ex.fresh_path(str(ex.ROOT / "README.md"), "adapters")
        with self.assertRaises(ValueError):
            ex.fresh_path(str(ex.ROOT / "adapters"), "adapters")
        self.assertEqual(ex.fresh_path(str(ex.ROOT / "adapters/task19-new"), "adapters").parent, ex.ROOT / "adapters")
        ignore = (ex.ROOT / ".gitignore").read_text()
        self.assertIn("/adapters/", ignore)
        self.assertIn("/outputs/", ignore)

    def test_exact_answer_is_still_pending_independent_grades(self):
        item = ex.load_splits()["heldout"][0]
        row = ev.score(item, item["answer"])
        self.assertTrue(row["exact_reference_match"])
        self.assertEqual(ev.acceptance(dict(status="ok", records=[row])), "PENDING")

    def test_incorrect_abstention_fails_and_correct_abstention_needs_review(self):
        answerable, missing = ex.load_splits()["heldout"][:2]
        row = ev.score(answerable, ex.ABSTAIN)
        self.assertEqual(ev.acceptance(dict(status="ok", records=[row])), "FAIL")
        row = ev.score(missing, ex.ABSTAIN)
        self.assertTrue(row["abstention_correct"])
        self.assertEqual(ev.acceptance(dict(status="ok", records=[row])), "PENDING")

    def test_citation_identity_not_just_known_source_is_checked(self):
        item = next(r for r in ex.load_splits()["heldout"] if r["category"] == "citation")
        row = ev.score(item, item["answer"].replace("S2", "S1"))
        self.assertTrue(row["citation_valid"])
        self.assertFalse(row["expected_source_selected"])

    def test_privacy_records_do_not_include_answers_or_passages(self):
        item = ex.load_splits()["heldout"][0]
        row = ev.score(item, "SYNTHETIC_PRIVATE_ANSWER")
        text = json.dumps(row)
        self.assertNotIn("SYNTHETIC_PRIVATE", text)
        self.assertNotIn(item["passages"][0], text)
        with self.assertRaises(ValueError):
            ev.validate_records([{**row, "grades": {"bad": "SYNTHETIC_PRIVATE"}}], [item])

    def test_independent_failure_labels_and_missing_grades_cannot_pass(self):
        item = ex.load_splits()["heldout"][0]
        grades = {key: "PASS" for key in ev.DIMENSIONS}
        row = ev.score(item, item["answer"], grades)
        self.assertEqual(ev.acceptance(dict(status="ok", records=[row])), "PASS")
        row = ev.score(item, item["answer"], {**grades, "unsupported_claims": "FAIL"})
        self.assertEqual(ev.acceptance(dict(status="ok", records=[row])), "FAIL")
        with self.assertRaises(ValueError):
            ev.score(item, item["answer"], {**grades, "conditional_reasoning": "NOT_APPLICABLE"})

    def test_untrusted_worker_fields_cannot_leak_into_metrics(self):
        items = ex.load_splits()["heldout"]
        rows = [ev.score(item, item["answer"]) for item in items]
        for key, value in (("answer", "SYNTHETIC_PRIVATE"), ("id", "SYNTHETIC_PRIVATE"),
                           ("exact_reference_match", "SYNTHETIC_PRIVATE")):
            changed = copy.deepcopy(rows)
            changed[0][key] = value
            with self.assertRaises(ValueError):
                ev.validate_records(changed, items)

    def test_serial_workers_timeout_partial_failure_and_no_raw_output(self):
        settings = self.settings()
        calls = []
        def run(command, **kwargs):
            arm = json.loads(kwargs["input"])["arm"]
            calls.append(arm)
            if arm == "adapter":
                raise subprocess.TimeoutExpired(command, 1, output="SYNTHETIC_PRIVATE")
            rows = [ev.score(item, item["answer"]) for item in ex.load_splits()["heldout"]]
            report = dict(arm=arm, status="ok", records=rows, source_sha256=ex.source_hash(),
                          dataset_sha256=ex.dataset_hash(), settings=asdict(settings))
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(report))
        with tempfile.TemporaryDirectory(dir=ex.ROOT) as directory, patch.object(ev.subprocess, "run", side_effect=run):
            path = self.adapter(directory)
            output = path / "metrics.json"
            final = ev.compare("fake-script", settings, path, output)
            self.assertEqual(calls, ["baseline", "adapter"])
            self.assertEqual(final["reports"][0]["status"], "ok")
            self.assertEqual(final["reports"][1]["status"], "error")
            self.assertNotIn("SYNTHETIC_PRIVATE", output.read_text())
            with self.assertRaises(FileExistsError):
                ev.compare("fake-script", settings, path, output)


if __name__ == "__main__":
    unittest.main()
