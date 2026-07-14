from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wmfusion.config import load_config
from wmfusion.data.dataset import PairedImageFusionDataset
from wmfusion.models.wmfusion import build_model
from wmfusion.utils.checkpoint import load_checkpoint
from wmfusion.utils.image import image_to_tensor, load_image, save_tensor_image, save_ycbcr_color_fusion
from wmfusion.utils.misc import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with WMFusion.")
    parser.add_argument("--config", type=str, default="configs/wmfusion.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--ir-path", type=str, default=None, help="Single IR image path.")
    parser.add_argument("--vis-path", type=str, default=None, help="Single VIS image path.")
    parser.add_argument("--ir-dir", type=str, default=None, help="Directory of IR images.")
    parser.add_argument("--vis-dir", type=str, default=None, help="Directory of VIS images.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--color-output",
        action="store_true",
        help="Save RGB color fusion by replacing visible Y channel with fused luminance in YCbCr space.",
    )
    return parser.parse_args()


def infer_single(
    model: torch.nn.Module,
    device: torch.device,
    ir_path: str,
    vis_path: str,
    output_path: str,
    color_output: bool = False,
) -> None:
    ir = image_to_tensor(load_image(ir_path, force_grayscale=True)).unsqueeze(0).to(device)
    vis = image_to_tensor(load_image(vis_path, force_grayscale=True)).unsqueeze(0).to(device)
    with torch.no_grad():
        fused = model(ir, vis)
    fused = torch.clamp(fused, 0.0, 1.0)
    if color_output:
        save_ycbcr_color_fusion(fused, vis_path, output_path)
    else:
        save_tensor_image(fused, output_path)


def infer_directory(
    model: torch.nn.Module,
    device: torch.device,
    ir_dir: str,
    vis_dir: str,
    output_dir: str,
    color_output: bool = False,
) -> None:
    dataset = PairedImageFusionDataset(ir_dir=ir_dir, vis_dir=vis_dir, crop_size=None, augment=False)
    output_dir = Path(output_dir)
    total = len(dataset)
    for idx, sample in enumerate(dataset, start=1):
        ir = sample["ir"].unsqueeze(0).to(device)
        vis = sample["vis"].unsqueeze(0).to(device)
        with torch.no_grad():
            fused = model(ir, vis)
        fused = torch.clamp(fused, 0.0, 1.0)
        output_path = output_dir / f"{sample['name']}.png"
        if color_output:
            vis_path = dataset.samples[idx - 1].vis_path
            save_ycbcr_color_fusion(fused, vis_path, output_path)
        else:
            save_tensor_image(fused, output_path)
        if idx == 1 or idx == total or idx % 25 == 0:
            print(f"[{idx}/{total}] saved {output_path}", flush=True)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device(config.get("train", {}).get("device"))
    model = build_model(config).to(device)
    checkpoint = load_checkpoint(args.ckpt, map_location=device)
    state_dict = checkpoint["model"]
    # Legacy key remap: rgb_* → vis_* (refactored class attribute naming)
    remap = {old_k: old_k.replace("rgb_", "vis_", 1) for old_k in state_dict if "rgb_" in old_k}
    for old_k, new_k in remap.items():
        state_dict[new_k] = state_dict.pop(old_k)
    strict = False  # Allow partial matches for legacy checkpoints
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if not strict:
        print(f"Infer load missing keys: {list(missing)}")
        print(f"Infer load unexpected keys: {list(unexpected)}")
    model.eval()

    output_dir = args.output_dir or config.get("output", {}).get("inference_dir", "outputs/inference")

    color_output = args.color_output or bool(config.get("output", {}).get("color_output", False))

    if args.ir_path and args.vis_path:
        output_path = Path(output_dir)
        if output_path.suffix:
            infer_single(model, device, args.ir_path, args.vis_path, str(output_path), color_output=color_output)
        else:
            output_path.mkdir(parents=True, exist_ok=True)
            name = Path(args.ir_path).stem
            infer_single(model, device, args.ir_path, args.vis_path, str(output_path / f"{name}.png"), color_output=color_output)
        return

    data_test = config.get("data", {}).get("test", {})
    ir_dir = args.ir_dir or data_test.get("ir_dir")
    vis_dir = args.vis_dir or data_test.get("vis_dir")
    if not ir_dir or not vis_dir:
        raise ValueError("Please provide --ir-dir and --vis-dir, or configure data.test.ir_dir and data.test.vis_dir.")
    infer_directory(model, device, ir_dir, vis_dir, output_dir, color_output=color_output)


if __name__ == "__main__":
    main()
