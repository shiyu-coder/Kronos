"""Network- and weight-free tests for the cached inference example."""

import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from examples import prediction_offline as example


def prediction(timestamps=(1, 2)):
    result = Mock()
    result.columns = example.FEATURES.copy()
    result.shape = (len(timestamps), len(result.columns))
    result.index = list(timestamps)
    result.itertuples.return_value = [(1.0,) * 6] * len(timestamps)
    return result


class OfflineInferenceExampleTest(unittest.TestCase):
    def test_default_arguments(self):
        args = example.parse_args([])
        self.assertEqual((args.device, args.model), ("cpu", "small"))

    def test_invalid_windows(self):
        for args in (
            ["--context-length", "0"],
            ["--context-length", "513"],
            ["--prediction-length", "0"],
        ):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    example.parse_args(args)
                self.assertEqual(caught.exception.code, 2)

    def test_loader_does_not_request_network(self):
        hub = Mock()
        model_type = Mock()
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            result = example.load_cached(model_type, "org/test")
        hub.hf_hub_download.assert_called_once_with("org/test", "config.json", local_files_only=True)
        model_type.from_pretrained.assert_called_once_with("org/test", local_files_only=True)
        self.assertIs(result, model_type.from_pretrained.return_value.eval.return_value)

    def test_incomplete_cache(self):
        for missing in ("config", "weights"):
            with self.subTest(missing=missing):
                hub, model_type = Mock(), Mock()
                if missing == "config":
                    hub.hf_hub_download.side_effect = FileNotFoundError
                else:
                    model_type.from_pretrained.side_effect = FileNotFoundError
                with patch.dict(sys.modules, {"huggingface_hub": hub}):
                    with self.assertRaisesRegex(RuntimeError, "Cache incomplete for org/test"):
                        example.load_cached(model_type, "org/test")
                if missing == "config":
                    model_type.from_pretrained.assert_not_called()

    def test_prediction_validation(self):
        example.validate_prediction(prediction(), [1, 2])
        for failure, regex in (
            ("shape", "columns or shape"),
            ("columns", "columns or shape"),
            ("nan", "non-finite"),
            ("inf", "non-finite"),
            ("index", "timestamps"),
        ):
            with self.subTest(failure=failure):
                result = prediction()
                if failure == "shape":
                    result.shape = (1, 6)
                elif failure == "columns":
                    result.columns[0] = "wrong"
                elif failure in ("nan", "inf"):
                    result.itertuples.return_value = [(float(failure),) * 6] * 2
                else:
                    result.index = [2, 1]
                with self.assertRaisesRegex(ValueError, regex):
                    example.validate_prediction(result, [1, 2])

    def test_cpu_and_mps_entry_points(self):
        for device in ("cpu", "mps"):
            with self.subTest(device=device):
                args = example.parse_args(["--device", device, "--context-length", "4",
                                           "--prediction-length", "2"])
                hub, np, pd, torch = Mock(), Mock(), Mock(), MagicMock()
                torch.backends.mps.is_available.return_value = True

                def assert_offline(*unused_args, **kwargs):
                    self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                    self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
                    self.assertTrue(kwargs["local_files_only"])

                hub.hf_hub_download.side_effect = assert_offline
                model_module = Mock()
                model = model_module.Kronos.from_pretrained.return_value.eval.return_value
                model.parameters.return_value = iter([SimpleNamespace(device=SimpleNamespace(type=device))])
                predictor = model_module.KronosPredictor.return_value
                predictor.predict.return_value = prediction()
                predictor.predict.return_value.to_string.return_value = "synthetic forecast"

                data = pd.read_csv.return_value = MagicMock()
                data.__len__.return_value = 6
                history = MagicMock()
                data.iloc.__getitem__.return_value.reset_index.return_value = history
                future = MagicMock()
                data.__getitem__.return_value = future
                future.iloc.__getitem__.return_value.reset_index.return_value = [1, 2]
                modules = {"huggingface_hub": hub, "numpy": np, "pandas": pd,
                           "torch": torch, "model": model_module}

                with patch.dict(sys.modules, modules), patch.dict(os.environ), \
                        patch.object(sys, "path", list(sys.path)), contextlib.redirect_stdout(io.StringIO()) as output:
                    example.run(args)

                self.assertEqual(hub.hf_hub_download.call_args_list, [
                    call(example.TOKENIZER_ID, "config.json", local_files_only=True),
                    call("NeoQuasar/Kronos-small", "config.json", local_files_only=True),
                ])
                model_module.KronosPredictor.assert_called_once()
                self.assertEqual(model_module.KronosPredictor.call_args.kwargs["device"], device)
                self.assertEqual(predictor.predict.call_args.kwargs["pred_len"], 2)
                self.assertEqual(predictor.predict.call_args.kwargs["y_timestamp"], [1, 2])
                self.assertIn('"timestamps_match": true', output.getvalue())
                self.assertEqual(torch.mps.synchronize.call_count, 2 if device == "mps" else 0)

    def test_mps_unavailable(self):
        torch = Mock()
        torch.backends.mps.is_available.return_value = False
        with patch.dict(sys.modules, {"numpy": Mock(), "pandas": Mock(), "torch": torch,
                                      "model": Mock()}), patch.dict(os.environ), \
                patch.object(sys, "path", list(sys.path)):
            with self.assertRaisesRegex(RuntimeError, "MPS is not available"):
                example.run(example.parse_args(["--device", "mps"]))


if __name__ == "__main__":
    unittest.main()
