import unittest
from unittest.mock import patch

import torch

import run_mps


class DummyTokenizer:
    pass


class DummyModel:
    def __init__(self):
        self.config = type("Cfg", (), {})()

    def eval(self):
        return self

    def to(self, device):
        self.device = device
        return self


class RunMpsHelpersTest(unittest.TestCase):
    def test_resolve_runtime_dtype_auto(self):
        self.assertEqual(
            run_mps.resolve_runtime_dtype(torch.device("mps"), "auto"),
            torch.float16,
        )
        self.assertEqual(
            run_mps.resolve_runtime_dtype(torch.device("cpu"), "auto"),
            torch.float32,
        )

    def test_resolve_runtime_dtype_explicit(self):
        self.assertEqual(
            run_mps.resolve_runtime_dtype(torch.device("mps"), "float32"),
            torch.float32,
        )
        self.assertEqual(
            run_mps.resolve_runtime_dtype(torch.device("mps"), "bf16"),
            torch.bfloat16,
        )

    def test_load_model_uses_safe_dtype_and_sets_runtime_flags(self):
        dummy_model = DummyModel()

        with patch.object(run_mps.AutoTokenizer, "from_pretrained", return_value=DummyTokenizer()) as tok_mock, \
             patch.object(run_mps.AutoModel, "from_pretrained", return_value=dummy_model) as model_mock:
            model, tokenizer = run_mps.load_model("model_hf", torch.device("mps"), dtype_choice="auto")

        self.assertIs(model, dummy_model)
        self.assertIsInstance(tokenizer, DummyTokenizer)
        tok_mock.assert_called_once()
        model_mock.assert_called_once()
        self.assertEqual(model_mock.call_args.kwargs["dtype"], torch.float16)
        self.assertEqual(dummy_model.config._runtime_dtype, torch.float16)
        self.assertTrue(dummy_model.config._disable_runtime_autocast)
        self.assertEqual(dummy_model.config._autocast_device_type, "mps")

    def test_patched_autocast_is_noop_for_cuda_on_mps(self):
        originals = run_mps.patch_cuda_for_mps(torch.device("mps"), enable_autocast=False)
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                self.assertFalse(torch.is_autocast_enabled())
        finally:
            run_mps.restore_cuda(originals)


if __name__ == "__main__":
    unittest.main()
