#!/usr/bin/env python3
"""Utility script to run Cascade R-CNN inference with a pre-trained model.

The script expects that the Python environment already has PyTorch, MMCV,
MMEngine, and MMDetection installed. Use
```
bash scripts/setup_cascade_rcnn_env.sh
```
to bootstrap a ready-to-use virtual environment before executing this script.

Example usage (after activating the environment):
```
python scripts/run_cascade_rcnn_inference.py \
    --image path/to/your_image.jpg \
    --score-thr 0.4
```
The resulting visualisation will be stored under ``artifacts/outputs``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

try:
    from mmdet.apis import inference_detector, init_detector
except ModuleNotFoundError as exc:  # pragma: no cover - defensive guard rail
    raise SystemExit(
        "MMDetection is not installed. Did you run 'bash scripts/setup_cascade_rcnn_env.sh'?"
    ) from exc


DEFAULT_CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmdetection/v2.0/cascade_rcnn/"
    "cascade_rcnn_r50_fpn_1x_coco/cascade_rcnn_r50_fpn_1x_coco_20200316-3dc56deb.pth"
)
DEFAULT_SAMPLE_IMAGE_URL = (
    "https://raw.githubusercontent.com/open-mmlab/mmdetection/v3.0.0/demo/demo.jpg"
)
DEFAULT_OUTPUT_NAME = "cascade_rcnn_inference.png"


def project_root() -> Path:
    """Return the repository root directory."""

    return Path(__file__).resolve().parents[1]


def _locate_default_config() -> Path:
    """Locate the bundled Cascade R-CNN config distributed with MMDetection."""

    import mmdet  # Imported lazily so we fail fast with a helpful error if missing.

    candidate = (
        Path(mmdet.__file__).resolve().parent
        / "configs"
        / "cascade_rcnn"
        / "cascade-rcnn_r50_fpn_1x_coco.py"
    )
    if not candidate.exists():
        raise FileNotFoundError(
            "Could not locate the default Cascade R-CNN config file inside the MMDetection package. "
            "If you installed MMDetection from source, ensure that configuration files are available."
        )
    return candidate


def download_if_missing(url: str, destination: Path, description: str) -> Path:
    """Download a file to ``destination`` when it does not already exist."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination

    print(f"[Download] Fetching {description} from {url}")
    try:
        from torch.hub import download_url_to_file

        download_url_to_file(url, str(destination), progress=True)
    except Exception as error:  # pragma: no cover - network/IO errors are user-facing
        raise SystemExit(
            f"Failed to download {description}. Please download it manually and place it at {destination}."
        ) from error

    return destination


def summarise_detections(model, result, score_thr: float, top_k: int = 5) -> list[dict[str, object]]:
    """Return a summary of the top detections above ``score_thr``."""

    data_sample = result if isinstance(result, list) else [result]
    summaries: list[dict[str, object]] = []
    classes = getattr(model, "dataset_meta", {}).get("classes", ())

    for sample in data_sample:
        instances = getattr(sample, "pred_instances", None)
        if instances is None:
            if isinstance(sample, (list, tuple)):
                for label, detections in enumerate(sample):
                    if detections is None:
                        continue
                    for bbox in detections:
                        score = float(bbox[-1])
                        if score < score_thr:
                            continue
                        label_name = classes[label] if classes and label < len(classes) else str(label)
                        summaries.append(
                            {
                                "label": int(label),
                                "label_name": label_name,
                                "score": score,
                                "bbox": [round(float(coord), 2) for coord in bbox[:4]],
                            }
                        )
            continue
        if len(instances) == 0:
            continue
        scores = instances.scores.tolist()
        labels = instances.labels.tolist()
        bboxes = instances.bboxes.tolist()
        for score, label, bbox in zip(scores, labels, bboxes):
            if score < score_thr:
                continue
            label_name = classes[label] if classes and label < len(classes) else str(label)
            summaries.append(
                {
                    "label": int(label),
                    "label_name": label_name,
                    "score": float(score),
                    "bbox": [round(float(coord), 2) for coord in bbox],
                }
            )

    summaries.sort(key=lambda item: item["score"], reverse=True)
    return summaries[:top_k]


def _resolve_image_path(path: str | None, force_download: bool) -> Path:
    """Resolve the image path, downloading the demo image when needed."""

    if path:
        image_path = Path(path).expanduser().resolve()
        if not image_path.exists():
            raise SystemExit(f"Provided image path does not exist: {image_path}")
        return image_path

    demo_dir = project_root() / "artifacts" / "samples"
    demo_path = demo_dir / "openmmlab_demo.jpg"
    if force_download and demo_path.exists():
        demo_path.unlink()
    return download_if_missing(DEFAULT_SAMPLE_IMAGE_URL, demo_path, "demo image")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Cascade R-CNN inference using pre-trained weights.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to the Cascade R-CNN config file. Uses the default MMDetection config when omitted.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to the checkpoint (.pth) file. Downloads the default COCO weights when omitted.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an input image. A sample image will be downloaded automatically when omitted.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Compute device to use (e.g. 'cpu', 'cuda', 'cuda:0').",
    )
    parser.add_argument(
        "--score-thr",
        type=float,
        default=0.3,
        help="Confidence threshold for drawing bounding boxes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT_NAME),
        help="Filename for the rendered detection output (stored in artifacts/outputs).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to save the detection summary as JSON.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download assets (weights/demo image) even if they already exist.",
    )

    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)

    config_path = args.config or _locate_default_config()
    if not config_path.exists():
        raise SystemExit(f"Config file not found: {config_path}")

    weights_dir = project_root() / "artifacts" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = weights_dir / Path(DEFAULT_CHECKPOINT_URL).name
        if args.force_download and checkpoint_path.exists():
            checkpoint_path.unlink()
        download_if_missing(DEFAULT_CHECKPOINT_URL, checkpoint_path, "Cascade R-CNN checkpoint")
    else:
        checkpoint_path = checkpoint_path.expanduser().resolve()
        if not checkpoint_path.exists():
            raise SystemExit(f"Checkpoint file not found: {checkpoint_path}")

    image_path = _resolve_image_path(args.image, args.force_download)

    print("[Cascade R-CNN] Loading model...")
    model = init_detector(str(config_path), str(checkpoint_path), device=args.device)
    if hasattr(model, "cfg"):
        visualizer_cfg = getattr(model.cfg, "visualizer", None)
        if visualizer_cfg and "vis_backends" in visualizer_cfg:
            visualizer_cfg["vis_backends"] = []

    print(f"[Cascade R-CNN] Running inference on {image_path} (device={args.device})")
    with torch.inference_mode():
        result = inference_detector(model, str(image_path))

    outputs_dir = project_root() / "artifacts" / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    output_path = outputs_dir / args.output
    print(f"[Cascade R-CNN] Saving visualisation to {output_path}")
    model.show_result(
        str(image_path),
        result,
        score_thr=args.score_thr,
        out_file=str(output_path),
    )

    summary = summarise_detections(model, result, args.score_thr)
    if summary:
        print("\nTop detections:")
        for item in summary:
            label = item["label_name"]
            score = item["score"]
            bbox = item["bbox"]
            print(f"  - {label:<15} score={score:.3f} bbox={bbox}")
    else:
        print("No detections above the specified threshold.")

    if args.summary_json:
        summary_path = Path(args.summary_json)
        if not summary_path.is_absolute():
            summary_path = outputs_dir / summary_path
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_payload = {"image": str(image_path), "detections": summary}
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print(f"Detection summary saved to {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
