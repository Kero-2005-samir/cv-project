"""Single-pair inference CLI: one linear prediction and one fusion call with no search."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiment import predict
from fusion import features, fusion, guided_filter_fusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse a normalized CT/MRI slice pair.")
    parser.add_argument(
        "--pair",
        required=True,
        help="Prepared NPZ with pairs: (slices, 2, H, W), normalized as in prepare_data.py",
    )
    parser.add_argument("--slice", type=int, default=0)
    parser.add_argument("--model", default=str(Path(__file__).parent / "results/models.json"))
    parser.add_argument(
        "--method",
        default="guided_filter_ridge",
        choices=["guided_filter_ridge", "noise_contrast_linear", "contrast_linear"],
    )
    parser.add_argument("--rot90", action="store_true", help="Rotate output 90 deg CCW (for raw NIfTI arrays)")
    parser.add_argument("--output", default="fused.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    a, b = np.load(args.pair)["pairs"][args.slice]
    model_doc = json.loads(Path(args.model).read_text(encoding="utf-8"))
    model = model_doc["models"][args.method]

    if args.method == "guided_filter_ridge":
        out, k1, k2, f1, f2 = guided_filter_fusion(
            a, b, model, alpha=model_doc["fixed_alpha"], return_details=True
        )
        payload = {
            "method": "guided_filter_ridge",
            "alpha": model_doc["fixed_alpha"],
            "kappa_ct": k1,
            "kappa_mri": k2,
            "features_ct": list(f1),
            "features_mri": list(f2),
            "output": args.output,
            "fusion_calls": 1,
            "parameter_search": False,
        }
    else:
        feat = features(a, b)
        alpha = predict(model, feat)
        out = fusion(a, b, alpha)
        payload = {
            "method": args.method,
            "alpha": alpha,
            "features": feat.tolist(),
            "output": args.output,
            "fusion_calls": 1,
            "parameter_search": False,
        }

    rendered = np.rot90(out) if args.rot90 else out
    Image.fromarray(np.round(rendered * 255).astype("uint8")).save(args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
