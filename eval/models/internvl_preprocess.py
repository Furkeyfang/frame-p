"""InternVL dynamic tiling (mirrors the official `dynamic_preprocess` / `load_image`) with
the tile layout returned so the harness can map boxes to tokens."""
from __future__ import annotations

from typing import List, Tuple

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _transform(input_size: int):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def tile_layout(width: int, height: int, min_num: int = 1, max_num: int = 12, image_size: int = 448,
                use_thumbnail: bool = True) -> Tuple[int, int, bool]:
    """Pure function: (cols, rows, has_thumbnail) for an image size.  Testable without torch."""
    aspect_ratio = width / height
    target_ratios = sorted({(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1)
                            for j in range(1, n + 1) if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    cols, rows = find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size)
    blocks = cols * rows
    return cols, rows, bool(use_thumbnail and blocks != 1)


def load_image_dynamic(path: str, input_size: int = 448, max_num: int = 12):
    import torch
    from PIL import Image
    image = Image.open(path).convert("RGB")
    w, h = image.size
    cols, rows, has_thumb = tile_layout(w, h, max_num=max_num, image_size=input_size)
    tf = _transform(input_size)
    resized = image.resize((input_size * cols, input_size * rows))
    tiles: List = []
    for i in range(cols * rows):
        box = ((i % cols) * input_size, (i // cols) * input_size,
               ((i % cols) + 1) * input_size, ((i // cols) + 1) * input_size)
        tiles.append(tf(resized.crop(box)))
    if has_thumb:
        tiles.append(tf(image.resize((input_size, input_size))))
    return torch.stack(tiles), (cols, rows, has_thumb)


def shift_down(img, top_px: int, bottom_px: int, fill):
    """`img` with its content moved down by top_px inside the same canvas (the strip on top is `fill`, the bottom
    top_px rows fall off) and its last bottom_px rows painted `fill`.  (0, 0) returns an identical copy."""
    from PIL import Image
    w, h = img.size
    out = Image.new("RGB", (w, h), fill)
    out.paste(img.crop((0, 0, w, h - top_px)) if top_px else img, (0, top_px))
    if bottom_px:
        out.paste(Image.new("RGB", (w, bottom_px), fill), (0, h - bottom_px))
    return out


def load_image_shifted(path: str, top_rows: int, bottom_rows: int, input_size: int = 448, max_num: int = 12,
                       side: int = 16):
    """load_image_dynamic with the image content moved down (given-set feat_src on InternVL, 2026-11-18): the resized
    cols x rows mosaic is shifted down by top_rows token rows (input_size / side px each; blank strip = the ImageNet
    mean colour, zero after normalisation) and its last bottom_rows token rows are blanked, then cut into the same
    tiles; the thumbnail (the image resized to one tile) gets the same shift scaled to its size, round(px / rows).
    Same layout and token count as load_image_dynamic; (0, 0) reproduces its tensors exactly."""
    import torch
    from PIL import Image
    image = Image.open(path).convert("RGB")
    w, h = image.size
    cols, rows, has_thumb = tile_layout(w, h, max_num=max_num, image_size=input_size)
    tf = _transform(input_size)
    fill = tuple(int(round(255 * v)) for v in IMAGENET_MEAN)
    cell = input_size // side
    tp, bp = int(top_rows) * cell, int(bottom_rows) * cell
    if tp + bp >= input_size * rows:
        raise ValueError(f"shift {top_rows} + {bottom_rows} token rows leaves nothing of a {rows}-tile-row image")
    resized = shift_down(image.resize((input_size * cols, input_size * rows)), tp, bp, fill)
    tiles: List = []
    for i in range(cols * rows):
        box = ((i % cols) * input_size, (i // cols) * input_size,
               ((i % cols) + 1) * input_size, ((i // cols) + 1) * input_size)
        tiles.append(tf(resized.crop(box)))
    if has_thumb:
        tiles.append(tf(shift_down(image.resize((input_size, input_size)), int(round(tp / rows)), int(round(bp / rows)), fill)))
    return torch.stack(tiles), (cols, rows, has_thumb)
