import importlib
import math
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torchvision import transforms


os.environ["CUDA_VISIBLE_DEVICES"] = "0"

ENV_PATH = str(Path(__file__).resolve().parent)
CHECKPOINT_PATH = str(Path(ENV_PATH) / "output/checkpoints/train/bat/rgbt/BATrack_ep0030.pth.tar")
DATASET_NAME = "lasher"
PARAMETER_NAME = "rgbt"
VIS_ROOT = Path("vis/attn/attention") / DATASET_NAME
SAVE_INTERVAL = 20
HEATMAP_ALPHA = 0.45
SAVE_PURE_WEIGHT_HEATMAP = True
DRAW_TOKEN_GRID = False
GRID_COLOR = (255, 255, 255)
GRID_THICKNESS = 1

if ENV_PATH not in sys.path:
    sys.path.append(ENV_PATH)

from lib.test.evaluation import get_dataset
from lib.test.tracker.bat import BATTrack


def read_image(image_file: str) -> np.ndarray:
    """Read an image as RGB uint8."""
    image = cv.imread(image_file, cv.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_file}")
    return cv.cvtColor(image, cv.COLOR_BGR2RGB)


def renorm_img(image: torch.Tensor) -> torch.Tensor:
    """Reverse ImageNet normalization for a CHW tensor."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    reverse_mean = [-m / s for m, s in zip(mean, std)]
    reverse_std = [1.0 / s for s in std]
    return transforms.Normalize(reverse_mean, reverse_std)(image)


def tensor_to_rgb_uint8(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW tensor into an RGB uint8 image."""
    image = renorm_img(image.detach().cpu()).clamp(0.0, 1.0)
    image = image.permute(1, 2, 0).numpy()
    return np.uint8(np.round(image * 255.0))


def normalize_map(feature_map: np.ndarray, min_value=None, max_value=None) -> np.ndarray:
    """Normalize a 2-D map into [0, 1]."""
    feature_map = np.asarray(feature_map, dtype=np.float32)
    if min_value is None:
        min_value = float(feature_map.min())
    if max_value is None:
        max_value = float(feature_map.max())

    scale = max_value - min_value
    if scale < 1e-12:
        return np.zeros_like(feature_map, dtype=np.float32)
    return np.clip((feature_map - min_value) / scale, 0.0, 1.0)


def draw_grid_lines(
    image_bgr: np.ndarray,
    grid_h: int,
    grid_w: int,
    color=GRID_COLOR,
    thickness: int = GRID_THICKNESS,
) -> np.ndarray:
    """Draw token-cell boundaries on an image."""
    output = image_bgr.copy()
    height, width = output.shape[:2]

    for row in range(1, grid_h):
        y = int(round(row * height / grid_h))
        cv.line(output, (0, y), (width - 1, y), color, thickness, cv.LINE_AA)

    for col in range(1, grid_w):
        x = int(round(col * width / grid_w))
        cv.line(output, (x, 0), (x, height - 1), color, thickness, cv.LINE_AA)

    cv.rectangle(output, (0, 0), (width - 1, height - 1), color, thickness)
    return output


def colorize_map(feature_map: np.ndarray, output_size=None, draw_grid=True) -> np.ndarray:
    """Render each token as a uniform color block instead of a smoothed heatmap."""
    feature_map = np.clip(feature_map, 0.0, 1.0)
    grid_h, grid_w = feature_map.shape
    heatmap = np.uint8(np.round(feature_map * 255.0))
    heatmap = cv.applyColorMap(heatmap, cv.COLORMAP_JET)

    if output_size is not None:
        heatmap = cv.resize(heatmap, output_size, interpolation=cv.INTER_NEAREST)

    if draw_grid and DRAW_TOKEN_GRID:
        heatmap = draw_grid_lines(heatmap, grid_h, grid_w)

    return heatmap


def overlay_map_on_rgb(
    rgb_image: np.ndarray,
    feature_map: np.ndarray,
    alpha: float = HEATMAP_ALPHA,
) -> np.ndarray:
    """Overlay a normalized spatial map on an RGB image and return BGR output."""
    height, width = rgb_image.shape[:2]
    grid_h, grid_w = feature_map.shape
    heatmap_bgr = colorize_map(
        feature_map,
        output_size=(width, height),
        draw_grid=False,
    )
    image_bgr = cv.cvtColor(rgb_image, cv.COLOR_RGB2BGR)
    overlay = cv.addWeighted(image_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0.0)
    if DRAW_TOKEN_GRID:
        overlay = draw_grid_lines(overlay, grid_h, grid_w)
    return overlay


def token_weight_to_map(weight: torch.Tensor) -> np.ndarray:
    """
    Convert token-level spatial weights into a 2-D map.

    The fusion module in the uploaded project returns w_r and w_t with shape
    [B, N], where N is the number of search tokens (normally 256 = 16 x 16).
    """
    if not torch.is_tensor(weight):
        weight = torch.as_tensor(weight)

    weight = weight.detach().float().cpu()

    while weight.ndim > 2 and weight.shape[0] == 1:
        weight = weight[0]

    if weight.ndim == 2:
        if weight.shape[0] == 1:
            weight = weight[0]
        elif weight.shape[0] == weight.shape[1]:
            return weight.numpy().astype(np.float32)
        elif weight.shape[1] == 1:
            weight = weight[:, 0]
        else:
            weight = weight[0]

    weight = weight.squeeze().reshape(-1)
    num_tokens = int(weight.numel())
    side = int(round(math.sqrt(num_tokens)))
    if side * side != num_tokens:
        raise ValueError(
            f"Cannot reshape {num_tokens} token weights into a square map. "
            f"Actual tensor shape: {tuple(weight.shape)}"
        )

    return weight.reshape(side, side).numpy().astype(np.float32)


def save_layer_weight_visualization(
    save_dir: Path,
    image_name: str,
    layer_id: int,
    rgb_weight: torch.Tensor,
    tir_weight: torch.Tensor,
    rgb_search: np.ndarray,
    tir_search: np.ndarray,
) -> None:
    """Save comparable RGB/TIR token-level spatial weight maps for one layer."""
    rgb_map_raw = token_weight_to_map(rgb_weight)
    tir_map_raw = token_weight_to_map(tir_weight)

    pair_min = min(float(rgb_map_raw.min()), float(tir_map_raw.min()))
    pair_max = max(float(rgb_map_raw.max()), float(tir_map_raw.max()))
    rgb_map = normalize_map(rgb_map_raw, pair_min, pair_max)
    tir_map = normalize_map(tir_map_raw, pair_min, pair_max)

    rgb_overlay = overlay_map_on_rgb(rgb_search, rgb_map)
    tir_overlay = overlay_map_on_rgb(tir_search, tir_map)

    cv.imwrite(
        str(save_dir / f"{image_name}_layer{layer_id}_w_rgb_overlay.jpg"),
        rgb_overlay,
    )
    cv.imwrite(
        str(save_dir / f"{image_name}_layer{layer_id}_w_tir_overlay.jpg"),
        tir_overlay,
    )

    if SAVE_PURE_WEIGHT_HEATMAP:
        height, width = rgb_search.shape[:2]
        cv.imwrite(
            str(save_dir / f"{image_name}_layer{layer_id}_w_rgb_heatmap.jpg"),
            colorize_map(rgb_map, output_size=(width, height)),
        )
        height, width = tir_search.shape[:2]
        cv.imwrite(
            str(save_dir / f"{image_name}_layer{layer_id}_w_tir_heatmap.jpg"),
            colorize_map(tir_map, output_size=(width, height)),
        )


def transformer_attention_to_map(
    attention: torch.Tensor,
    template_tokens: int = 128,
    search_tokens: int = 256,
) -> np.ndarray:
    """Aggregate template-to-search attention into a search-token spatial map."""
    attention = attention.detach().float().cpu()
    if attention.ndim != 4:
        raise ValueError(
            f"Expected transformer attention [B,H,L,L], got {tuple(attention.shape)}"
        )

    template_to_search = attention[0, :, :template_tokens, -search_tokens:]
    spatial = template_to_search.mean(dim=(0, 1))
    side = int(round(math.sqrt(search_tokens)))
    return normalize_map(spatial.reshape(side, side).numpy())


def scm_attention_to_map(
    attention: torch.Tensor,
    query_start: int = 128,
    query_end: int = 192,
    search_tokens: int = 256,
) -> np.ndarray:
    """Aggregate SCM attention into a search-token spatial map."""
    attention = attention.detach().float().cpu()
    if attention.ndim == 4:
        attention = attention.mean(dim=1)
    if attention.ndim != 3:
        raise ValueError(f"Expected SCM attention [B,L,L], got {tuple(attention.shape)}")

    spatial = attention[0, query_start:query_end, -search_tokens:].mean(dim=0)
    side = int(round(math.sqrt(search_tokens)))
    return normalize_map(spatial.reshape(side, side).numpy())


def save_existing_attention_visualization(
    save_dir: Path,
    image_name: str,
    out_dict: dict,
    rgb_search: np.ndarray,
    tir_search: np.ndarray,
) -> None:
    """Preserve the original layer-12 and SCM attention visualizations."""
    if "attn" in out_dict and len(out_dict["attn"]) >= 3:
        layer12_rgb = transformer_attention_to_map(out_dict["attn"][2])
        cv.imwrite(
            str(save_dir / f"{image_name}_layer12_rgb_attention.jpg"),
            overlay_map_on_rgb(rgb_search, layer12_rgb),
        )

    if "attni" in out_dict and len(out_dict["attni"]) >= 3:
        layer12_tir = transformer_attention_to_map(out_dict["attni"][2])
        cv.imwrite(
            str(save_dir / f"{image_name}_layer12_tir_attention.jpg"),
            overlay_map_on_rgb(tir_search, layer12_tir),
        )

    if "scm" in out_dict and out_dict["scm"] is not None:
        scm_rgb = scm_attention_to_map(out_dict["scm"])
        cv.imwrite(
            str(save_dir / f"{image_name}_scm_rgb_attention.jpg"),
            overlay_map_on_rgb(rgb_search, scm_rgb),
        )

    if "scm_i" in out_dict and out_dict["scm_i"] is not None:
        scm_tir = scm_attention_to_map(out_dict["scm_i"])
        cv.imwrite(
            str(save_dir / f"{image_name}_scm_tir_attention.jpg"),
            overlay_map_on_rgb(tir_search, scm_tir),
        )


def validate_fusion_weights(out_dict: dict) -> None:
    """Check that three fusion layers provide RGB and TIR token weights."""
    for key in ("w_r", "w_t"):
        if key not in out_dict:
            raise KeyError(f"out_dict does not contain '{key}'.")
        if not isinstance(out_dict[key], (list, tuple)) or len(out_dict[key]) < 3:
            raise ValueError(
                f"out_dict['{key}'] must contain at least three tensors, "
                f"but got {type(out_dict[key])} with length "
                f"{len(out_dict[key]) if hasattr(out_dict[key], '__len__') else 'N/A'}."
            )


def main() -> None:
    VIS_ROOT.mkdir(parents=True, exist_ok=True)

    param_module = importlib.import_module("lib.test.parameter.bat")
    params = param_module.parameters(PARAMETER_NAME)
    params.debug = 0
    params.checkpoint = CHECKPOINT_PATH

    tracker = BATTrack(params)
    dataset = get_dataset(DATASET_NAME)

    for seq in dataset:
        init_info = seq.init_info()
        image_v = read_image(seq.frames_v[0])
        image_t = read_image(seq.frames_i[0])

        if image_v.shape[:2] != image_t.shape[:2]:
            image_v = cv.resize(
                image_v,
                (image_t.shape[1], image_t.shape[0]),
                interpolation=cv.INTER_AREA,
            )

        tracker.initialize(np.concatenate((image_v, image_t), axis=-1), init_info)

        for frame_num, (frame_path_v, frame_path_i) in enumerate(
            zip(seq.frames_v[1:], seq.frames_i[1:]),
            start=1,
        ):
            image_v = read_image(frame_path_v)
            image_t = read_image(frame_path_i)

            if image_v.shape[:2] != image_t.shape[:2]:
                image_v = cv.resize(
                    image_v,
                    (image_t.shape[1], image_t.shape[0]),
                    interpolation=cv.INTER_AREA,
                )

            images = np.concatenate((image_v, image_t), axis=-1)
            info = seq.frame_info(frame_num)

            with torch.no_grad():
                x_dict, out_dict = tracker.track(images, info, vis_feat=True)

            if frame_num % SAVE_INTERVAL != 0:
                continue

            validate_fusion_weights(out_dict)

            rgb_search = tensor_to_rgb_uint8(x_dict[0])
            tir_search = tensor_to_rgb_uint8(x_dict[1])

            seq_name = Path(frame_path_v).parents[1].name
            image_name = f"{seq_name}_{frame_num:04d}"
            save_dir = VIS_ROOT / seq_name
            save_dir.mkdir(parents=True, exist_ok=True)

            cv.imwrite(
                str(save_dir / f"{image_name}_rgb.jpg"),
                cv.cvtColor(rgb_search, cv.COLOR_RGB2BGR),
            )
            cv.imwrite(
                str(save_dir / f"{image_name}_tir.jpg"),
                cv.cvtColor(tir_search, cv.COLOR_RGB2BGR),
            )

            for list_index, layer_id in enumerate((10, 11, 12)):
                save_layer_weight_visualization(
                    save_dir=save_dir,
                    image_name=image_name,
                    layer_id=layer_id,
                    rgb_weight=out_dict["w_r"][list_index],
                    tir_weight=out_dict["w_t"][list_index],
                    rgb_search=rgb_search,
                    tir_search=tir_search,
                )

            save_existing_attention_visualization(
                save_dir=save_dir,
                image_name=image_name,
                out_dict=out_dict,
                rgb_search=rgb_search,
                tir_search=tir_search,
            )

            print(f"Saved token-weight visualizations: {save_dir / image_name}")


if __name__ == "__main__":
    main()
