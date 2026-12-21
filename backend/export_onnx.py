"""
Export every trained bot to ONNX for in-browser play (frontend/models/).

    python -m backend.export_onnx

Writes frontend/models/<bot_id>.onnx, a browser copy of catalog.json (with an
onnx_path per bot) and elo_ratings.json, then checks each ONNX file against
PyTorch on random positions.
"""

import json
import os
import shutil

import numpy as np
import onnxruntime as ort
import torch

from backend.model import CheckersNet

CATALOG = "backend/models/catalog.json"
OUT_DIR = "frontend/models"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    catalog = json.load(open(CATALOG))
    web_catalog = {}
    for bot_id, meta in catalog.items():
        entry = {k: v for k, v in meta.items() if k != "weight_path"}
        if meta.get("weight_path"):
            cfg = meta["config"]
            model = CheckersNet(cfg["layers"], cfg["channels"], 0.0)
            model.load_state_dict(torch.load(meta["weight_path"], weights_only=True))
            model.eval()
            path = os.path.join(OUT_DIR, f"{bot_id}.onnx")
            dummy = torch.zeros(1, 5, 8, 8)
            torch.onnx.export(
                model, (dummy,), path, dynamo=False, opset_version=17,
                input_names=["board"], output_names=["p_red", "p_white"],
                dynamic_axes={"board": {0: "n"}, "p_red": {0: "n"}, "p_white": {0: "n"}},
            )
            # Parity check against PyTorch
            x = (np.random.rand(16, 5, 8, 8) > 0.8).astype(np.float32)
            sess = ort.InferenceSession(path)
            onnx_red, onnx_white = sess.run(None, {"board": x})
            with torch.no_grad():
                t_red, t_white = model(torch.from_numpy(x))
            err = max(np.abs(onnx_red - t_red.numpy()).max(), np.abs(onnx_white - t_white.numpy()).max())
            size_mb = os.path.getsize(path) / 1e6
            print(f"{bot_id}: {path} ({size_mb:.1f} MB), max diff vs PyTorch {err:.2e}")
            assert err < 1e-4, "ONNX output does not match PyTorch"
            entry["onnx_path"] = f"models/{bot_id}.onnx"
        web_catalog[bot_id] = entry

    json.dump(web_catalog, open(os.path.join(OUT_DIR, "catalog.json"), "w"), indent=2)
    shutil.copy("backend/elo_ratings.json", os.path.join(OUT_DIR, "elo_ratings.json"))
    for extra in ("benchmark.json", "training_log.json"):
        src = os.path.join("backend/models", extra)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT_DIR, extra))
    print("Wrote", os.path.join(OUT_DIR, "catalog.json"))


if __name__ == "__main__":
    main()
