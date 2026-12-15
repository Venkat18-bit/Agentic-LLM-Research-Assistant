"""Qwen configuration/placement tests with fake loaders; never import real torch."""

import types
import unittest
from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock, patch

from agentic_llm_research_assistant.models import generation, precision
from agentic_llm_research_assistant.models.runtime import ModelCache, use_model_cache


class PrecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        frozen = patch.object(precision, "_frozen", None)
        frozen.start()
        self.addCleanup(frozen.stop)
        self.model = Mock(device="cuda:0", hf_device_map={"": 0})
        self.model.to.return_value = self.model
        self.tokenizer = Mock()
        self.auto_model = Mock()
        self.auto_model.from_pretrained.return_value = self.model
        self.auto_tokenizer = Mock()
        self.auto_tokenizer.from_pretrained.return_value = self.tokenizer
        self.bnb = Mock()
        self.torch = types.SimpleNamespace(
            cuda=Mock(), float16="mock_fp16", device=lambda value: value,
        )
        self.torch.cuda.is_available.return_value = True
        self.modules = {"torch": self.torch, "transformers": types.SimpleNamespace(
            AutoModelForCausalLM=self.auto_model, AutoTokenizer=self.auto_tokenizer,
            BitsAndBytesConfig=self.bnb,
        )}

    def load(self, mode, revision=None):
        precision.process_configuration(mode, revision)
        with patch.dict("sys.modules", self.modules), \
                patch.object(generation, "require_quantization_dependencies"):
            return generation._load_qwen(True)

    def test_fp16_loader_arguments_and_placement_are_unchanged(self) -> None:
        self.load("fp16")
        self.auto_model.from_pretrained.assert_called_once_with(
            generation.MODEL_ID, cache_dir=str(generation.CACHE_DIR), use_safetensors=True,
            dtype="mock_fp16", trust_remote_code=False, local_files_only=True,
        )
        self.auto_tokenizer.from_pretrained.assert_called_once_with(
            generation.MODEL_ID, cache_dir=str(generation.CACHE_DIR),
            trust_remote_code=False, local_files_only=True,
        )
        self.model.to.assert_called_once_with("cuda:0")
        self.model.eval.assert_called_once()
        self.bnb.assert_not_called()

    def test_int8_loads_directly_on_cuda_zero_without_to(self) -> None:
        self.load("int8", "a" * 40)
        self.bnb.assert_called_once_with(load_in_8bit=True)
        kwargs = self.auto_model.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs["device_map"], {"": 0})
        self.assertEqual(kwargs["dtype"], "mock_fp16")
        self.assertEqual(kwargs["revision"], "a" * 40)
        self.assertIs(kwargs["quantization_config"], self.bnb.return_value)
        self.assertEqual(self.auto_tokenizer.from_pretrained.call_args.kwargs["revision"], "a" * 40)
        self.model.to.assert_not_called()

    def test_nf4_uses_explicit_fp16_compute_and_nonquantized_dtype(self) -> None:
        self.load("nf4")
        self.bnb.assert_called_once_with(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="mock_fp16", bnb_4bit_use_double_quant=False,
        )
        self.assertEqual(self.auto_model.from_pretrained.call_args.kwargs["dtype"], "mock_fp16")
        self.model.to.assert_not_called()

    def test_invalid_precision_revision_and_process_switch_fail(self) -> None:
        for value in ["fp32", "auto", "FP16", "", None]:
            with self.subTest(invalid_mode_type=type(value).__name__):
                with self.assertRaisesRegex(ValueError, "Precision must"):
                    precision.parse_precision(value)
        with self.assertRaises(ValueError):
            precision.QwenConfiguration(revision="main")
        self.assertEqual(precision.process_configuration().precision, precision.Precision.FP16)
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            precision.process_configuration("nf4")

    def test_unspecified_configuration_reuses_frozen_precision_and_revision(self) -> None:
        selected = precision.process_configuration("int8", "b" * 40)
        self.assertEqual(precision.process_configuration(), selected)
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            precision.process_configuration(revision="c" * 40)

    def test_missing_and_old_quantization_dependencies_fail_helpfully(self) -> None:
        for values in [PackageNotFoundError("PRIVATE_VALUE"), ["1.0.0", "0.50.2"],
                       ["1.16.0", "0.45.0"]]:
            with self.subTest(dependency_state="absent or old"):
                with patch.object(precision, "version", side_effect=values):
                    with self.assertRaises(precision.QuantizationUnavailableError) as caught:
                        precision.require_quantization_dependencies()
                self.assertIn("accelerate", str(caught.exception))
                self.assertIn("bitsandbytes", str(caught.exception))
                self.assertNotIn("PRIVATE_VALUE", str(caught.exception))

    def test_quantization_missing_dependencies_prevents_model_loading(self) -> None:
        precision.process_configuration("nf4")
        with patch.dict("sys.modules", self.modules), patch.object(
            generation, "require_quantization_dependencies",
            side_effect=precision.QuantizationUnavailableError("Unavailable"),
        ):
            with self.assertRaises(precision.QuantizationUnavailableError):
                generation._load_qwen(True)
        self.auto_model.from_pretrained.assert_not_called()

    def test_no_cuda_and_offloaded_quantized_modules_are_rejected(self) -> None:
        self.torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
            self.load("int8")
        self.auto_model.from_pretrained.assert_not_called()
        self.torch.cuda.is_available.return_value = True
        self.model.hf_device_map = {"first": 0, "last": "cpu"}
        with self.assertRaisesRegex(RuntimeError, "entirely on CUDA device 0"):
            self.load("int8")

    def test_model_cache_rejects_mismatched_precision_before_reuse(self) -> None:
        cache = ModelCache()
        loader = Mock(return_value=object())
        first = precision.QwenConfiguration("fp16")
        self.assertIs(cache.get("qwen", loader, configuration=first),
                      cache.get("qwen", loader, configuration=first))
        with self.assertRaisesRegex(RuntimeError, "configuration mismatch"):
            cache.get("qwen", loader, configuration=precision.QwenConfiguration("nf4"))
        loader.assert_called_once()

    def test_cached_loader_keeps_one_bundle_and_omitted_mode_inherits_it(self) -> None:
        with use_model_cache(ModelCache()), patch.object(generation, "_load_qwen") as loader:
            first = generation.load_qwen(precision="int8", local_files_only=True)
            self.assertIs(generation.load_qwen(local_files_only=True), first)
            with self.assertRaisesRegex(RuntimeError, "frozen"):
                generation.load_qwen(precision="fp16")
        loader.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
