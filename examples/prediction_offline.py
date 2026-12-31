"""Check cached Kronos inference against the bundled historical fixture.

This is an offline execution and output-structure check, not a forecast-quality
benchmark. It never downloads models and does not require external market data.
"""

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/data/regression_input.csv"
FEATURES = ["open", "high", "low", "close", "volume", "amount"]
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-base"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("small", "base"), default="small")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--prediction-length", type=int, default=8)
    args = parser.parse_args(argv)
    if not 1 <= args.context_length <= 512:
        parser.error("--context-length must be between 1 and 512")
    if args.prediction_length < 1:
        parser.error("--prediction-length must be positive")
    return args


def load_cached(cls, repo_id):
    from huggingface_hub import hf_hub_download

    try:
        # Without a cached config, from_pretrained may fail while constructing
        # the model rather than reporting a missing checkpoint.
        hf_hub_download(repo_id, "config.json", local_files_only=True)
        return cls.from_pretrained(repo_id, local_files_only=True).eval()
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Cache incomplete for {repo_id}; populate its config and weights "
            "while online, then rerun this example. No download was attempted."
        ) from exc


def validate_prediction(prediction, timestamps):
    if list(prediction.columns) != FEATURES or prediction.shape != (len(timestamps), len(FEATURES)):
        raise ValueError(f"Unexpected prediction columns or shape: {prediction.shape}")
    if not all(math.isfinite(value) for row in prediction.itertuples(index=False, name=None) for value in row):
        raise ValueError("Prediction contains non-finite values")
    if list(prediction.index) != list(timestamps):
        raise ValueError("Prediction timestamps do not match requested timestamps")


def run(args):
    # Set these before importing libraries that may initialize the Hub client.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import numpy as np
    import pandas as pd
    import torch

    sys.path.insert(0, str(ROOT))
    from model import Kronos, KronosPredictor, KronosTokenizer

    if args.device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS is not available; use --device cpu")

    data = pd.read_csv(FIXTURE, parse_dates=["timestamps"])
    context_len, pred_len = args.context_length, args.prediction_length
    if len(data) < context_len + pred_len:
        raise ValueError("Bundled fixture does not have enough rows for this window")
    history = data.iloc[:context_len].reset_index(drop=True)
    future = data["timestamps"].iloc[context_len:context_len + pred_len].reset_index(drop=True)

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    if args.device == "mps":
        torch.mps.manual_seed(123)

    model_id = f"NeoQuasar/Kronos-{args.model}"
    tokenizer = load_cached(KronosTokenizer, TOKENIZER_ID)
    model = load_cached(Kronos, model_id)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=512)
    actual_device = next(model.parameters()).device
    if actual_device.type != args.device:
        raise RuntimeError(f"Model is on {actual_device}, expected {args.device}")

    if args.device == "mps":
        torch.mps.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        prediction = predictor.predict(
            df=history[FEATURES],
            x_timestamp=history["timestamps"],
            y_timestamp=future,
            pred_len=pred_len,
            T=1.0,
            top_k=1,
            top_p=1.0,
            sample_count=1,
            verbose=False,
        )
    if args.device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - start

    validate_prediction(prediction, future)
    print(prediction.to_string())
    print(json.dumps({
        "model": model_id,
        "device": str(actual_device),
        "context_length": context_len,
        "prediction_length": pred_len,
        "shape": list(prediction.shape),
        "all_finite": True,
        "timestamps_match": True,
        "inference_seconds": round(elapsed, 3),
    }, indent=2))


def main():
    args = parse_args()
    try:
        run(args)
    except (RuntimeError, ValueError) as exc:
        sys.exit(f"Offline inference check failed: {exc}")


if __name__ == "__main__":
    main()
