"""
Self-contained shear strain tracker for mechanical test image sequences.

The relevant reported strain is shear strain percent:

    strain_percent = abs(gamma_xy) * 100

Default batch behavior:
- reads image folders or zip archives
- uses the first 300 frames unless --max-frames is changed
- tracks automatically selected textured points
- fits an affine deformation field
- exports CSV files with only: time_s, strain_percent

Raw input image data is read only by the script.
"""

# ---- tracking core ----
from __future__ import annotations

import argparse
import csv
import io
import math
import re
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Iterable
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from scipy.ndimage import distance_transform_edt, uniform_filter
from skimage.feature import corner_peaks
from skimage.feature import match_template


IMAGE_EXTENSIONS = {
    ".bmp",
    ".dib",
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
}


@dataclass(frozen=True)
class PointDef:
    point_id: str
    x: float
    y: float


@dataclass(frozen=True)
class ImageRef:
    source: Path
    name: str
    zip_member: str | None = None


@dataclass(frozen=True)
class TrackPoint:
    x: float
    y: float
    score: float
    valid: bool


def natural_key(path: Path) -> list[object]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def natural_key_name(name: str) -> list[object]:
    parts = re.split(r"(\d+)", name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def split_zip_input(input_path: str) -> tuple[Path, str] | None:
    match = re.search(r"(?i)\.zip(?:[\\/]|$)", input_path)
    if not match:
        return None

    zip_end = match.start() + len(".zip")
    zip_path = Path(input_path[:zip_end])
    member_prefix = input_path[zip_end:].lstrip("\\/").replace("\\", "/")
    if not zip_path.is_file():
        return None
    return zip_path, member_prefix


def collect_zip_images(zip_path: Path, member_prefix: str = "") -> list[ImageRef]:
    prefix = member_prefix.strip("/")
    if prefix:
        prefix = f"{prefix}/"

    images: list[ImageRef] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            member = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            if prefix and not member.startswith(prefix):
                continue
            if PurePosixPath(member).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            images.append(ImageRef(source=zip_path, name=PurePosixPath(member).name, zip_member=member))

    images = sorted(images, key=lambda image: natural_key_name(image.name))
    if not images:
        location = f"{zip_path}!/{member_prefix}" if member_prefix else str(zip_path)
        raise FileNotFoundError(f"No images found in zip location: {location}")
    return images


def collect_images(input_path: str) -> list[ImageRef]:
    zip_input = split_zip_input(input_path)
    if zip_input:
        zip_path, member_prefix = zip_input
        return collect_zip_images(zip_path, member_prefix)

    path = Path(input_path)

    if any(ch in input_path for ch in "*?[]"):
        images = [ImageRef(source=Path(p), name=Path(p).name) for p in path.parent.glob(path.name)]
    elif path.is_dir():
        images = [
            ImageRef(source=p, name=p.name)
            for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    elif path.is_file() and path.suffix.lower() == ".zip":
        return collect_zip_images(path)
    elif path.is_file():
        images = [ImageRef(source=path, name=path.name)]
    else:
        raise FileNotFoundError(f"No file or directory found: {input_path}")

    images = sorted(images, key=lambda image: natural_key_name(image.name))
    if not images:
        raise FileNotFoundError(f"No images found in: {input_path}")
    return images


def open_image(image_ref: ImageRef) -> Image.Image:
    if image_ref.zip_member:
        with zipfile.ZipFile(image_ref.source) as archive:
            data = archive.read(image_ref.zip_member)
        return Image.open(io.BytesIO(data)).copy()
    return Image.open(image_ref.source)


def load_gray(image_ref: ImageRef) -> np.ndarray:
    image = open_image(image_ref).convert("L")
    return np.asarray(image, dtype=np.float32) / 255.0


def load_rgb(image_ref: ImageRef) -> np.ndarray:
    return np.asarray(open_image(image_ref).convert("RGB"))


def contrast_stretch(image: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(image, [lower, upper])
    if hi <= lo:
        return image
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)


def read_points(path: Path) -> list[PointDef]:
    rows = pd.read_csv(path)
    lowered = {col.lower(): col for col in rows.columns}
    if "x" not in lowered or "y" not in lowered:
        raise ValueError("Points CSV must contain x and y columns.")

    id_col = lowered.get("id") or lowered.get("point_id")
    points: list[PointDef] = []
    for idx, row in rows.iterrows():
        point_id = str(row[id_col]) if id_col else str(idx)
        points.append(PointDef(point_id, float(row[lowered["x"]]), float(row[lowered["y"]])))

    if len(points) < 2:
        raise ValueError("At least two points are needed to calculate strain.")
    return points


def write_points(path: Path, points: Iterable[PointDef]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "x", "y"])
        writer.writeheader()
        for point in points:
            writer.writerow({"id": point.point_id, "x": point.x, "y": point.y})


def timestamped_path(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return path.with_name(f"{path.stem}_{stamp}{path.suffix}")


def safe_to_csv(table: pd.DataFrame, path: Path) -> Path:
    try:
        table.to_csv(path, index=False)
        return path
    except PermissionError:
        fallback = timestamped_path(path)
        table.to_csv(fallback, index=False)
        print(f"Could not overwrite locked file: {path}")
        print(f"Saved this run to: {fallback}")
        return fallback


def safe_savefig(fig: plt.Figure, path: Path, **kwargs: object) -> Path:
    try:
        fig.savefig(path, **kwargs)
        return path
    except PermissionError:
        fallback = timestamped_path(path)
        fig.savefig(fallback, **kwargs)
        print(f"Could not overwrite locked file: {path}")
        print(f"Saved this plot to: {fallback}")
        return fallback


def select_points_matplotlib(first_image: ImageRef) -> list[PointDef]:
    gray = load_gray(first_image)
    display = contrast_stretch(gray)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(display, cmap="gray", origin="upper")
    ax.set_title("Click tracking points, then press Enter")
    ax.set_xlabel("x pixels")
    ax.set_ylabel("y pixels")
    ax.grid(color="yellow", alpha=0.25)
    fig.tight_layout()
    plt.show(block=False)
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.5)
    clicked = plt.ginput(n=-1, timeout=0)
    plt.close(fig)

    points = [PointDef(str(idx), float(x), float(y)) for idx, (x, y) in enumerate(clicked)]
    if len(points) < 2:
        raise ValueError("At least two clicked points are needed to calculate strain.")
    return points


def select_points_tkinter(first_image: ImageRef, num_points: int | None = None) -> list[PointDef]:
    import tkinter as tk
    from tkinter import ttk

    gray = load_gray(first_image)
    display = contrast_stretch(gray)
    height, width = display.shape

    root = tk.Tk()
    root.title("Select tracking points")
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    max_width = int(screen_width * 0.9)
    max_height = int(screen_height * 0.82)
    scale = min(max_width / width, max_height / height, 1.0)

    shown_width = max(1, int(round(width * scale)))
    shown_height = max(1, int(round(height * scale)))
    preview = Image.fromarray((display * 255.0).astype(np.uint8))
    if scale < 1.0:
        preview = preview.resize((shown_width, shown_height), Image.Resampling.LANCZOS)

    photo = ImageTk.PhotoImage(preview)
    selected: list[tuple[float, float]] = []
    markers: list[list[int]] = []

    header = ttk.Frame(root, padding=(8, 8, 8, 4))
    header.pack(fill="x")
    ttk.Label(
        header,
        text="Click tracking points. Press Enter or Done when finished. Backspace removes the last point.",
    ).pack(side="left")
    counter = ttk.Label(header, text="")
    counter.pack(side="right")

    canvas = tk.Canvas(root, width=shown_width, height=shown_height, highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    canvas.create_image(0, 0, image=photo, anchor="nw")

    footer = ttk.Frame(root, padding=(8, 4, 8, 8))
    footer.pack(fill="x")

    def update_counter() -> None:
        if num_points:
            counter.config(text=f"{len(selected)}/{num_points} points")
        else:
            counter.config(text=f"{len(selected)} points")

    def draw_marker(x: float, y: float, point_index: int) -> list[int]:
        sx = x * scale
        sy = y * scale
        radius = 6
        color = "#ff3333"
        ids = [
            canvas.create_oval(
                sx - radius,
                sy - radius,
                sx + radius,
                sy + radius,
                outline=color,
                width=2,
            ),
            canvas.create_line(sx - 10, sy, sx + 10, sy, fill=color, width=2),
            canvas.create_line(sx, sy - 10, sx, sy + 10, fill=color, width=2),
            canvas.create_text(
                sx + 12,
                sy - 12,
                text=str(point_index),
                fill=color,
                anchor="w",
                font=("Segoe UI", 11, "bold"),
            ),
        ]
        return ids

    def undo_last(event: tk.Event | None = None) -> None:
        if not selected:
            return
        selected.pop()
        for marker_id in markers.pop():
            canvas.delete(marker_id)
        update_counter()

    def finish(event: tk.Event | None = None) -> None:
        root.quit()

    def on_click(event: tk.Event) -> None:
        x = float(event.x) / scale
        y = float(event.y) / scale
        if x < 0 or y < 0 or x >= width or y >= height:
            return
        selected.append((x, y))
        markers.append(draw_marker(x, y, len(selected) - 1))
        update_counter()
        if num_points and len(selected) >= num_points:
            root.after(250, finish)

    ttk.Button(footer, text="Undo", command=undo_last).pack(side="left")
    ttk.Button(footer, text="Done", command=finish).pack(side="right")

    canvas.bind("<Button-1>", on_click)
    root.bind("<Return>", finish)
    root.bind("<KP_Enter>", finish)
    root.bind("<BackSpace>", undo_last)
    root.protocol("WM_DELETE_WINDOW", finish)
    update_counter()

    root.lift()
    root.focus_force()
    root.mainloop()
    root.destroy()

    points = [PointDef(str(idx), float(x), float(y)) for idx, (x, y) in enumerate(selected)]
    if len(points) < 2:
        raise ValueError("At least two clicked points are needed to calculate strain.")
    return points


def select_points_interactively(
    first_image: ImageRef,
    picker: str = "tkinter",
    num_points: int | None = None,
) -> list[PointDef]:
    if picker == "matplotlib":
        return select_points_matplotlib(first_image)
    return select_points_tkinter(first_image, num_points)


def crop_centered(
    image: np.ndarray,
    x: float,
    y: float,
    radius: int,
) -> tuple[np.ndarray, int, int] | None:
    cx = int(round(x))
    cy = int(round(y))
    x0 = cx - radius
    x1 = cx + radius + 1
    y0 = cy - radius
    y1 = cy + radius + 1

    if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
        return None
    return image[y0:y1, x0:x1], x0, y0


def crop_search_region(
    image: np.ndarray,
    x: float,
    y: float,
    template_radius: int,
    search_radius: int,
) -> tuple[np.ndarray, int, int] | None:
    cx = int(round(x))
    cy = int(round(y))
    margin = template_radius + search_radius
    x0 = max(0, cx - margin)
    x1 = min(image.shape[1], cx + margin + 1)
    y0 = max(0, cy - margin)
    y1 = min(image.shape[0], cy + margin + 1)

    if x1 - x0 < 2 * template_radius + 1 or y1 - y0 < 2 * template_radius + 1:
        return None
    return image[y0:y1, x0:x1], x0, y0


def refine_peak(response: np.ndarray, row: int, col: int) -> tuple[float, float]:
    def offset(v_minus: float, v0: float, v_plus: float) -> float:
        denom = v_minus - 2.0 * v0 + v_plus
        if abs(denom) < 1e-12:
            return 0.0
        value = 0.5 * (v_minus - v_plus) / denom
        if not np.isfinite(value):
            return 0.0
        return float(np.clip(value, -1.0, 1.0))

    dy = 0.0
    dx = 0.0
    center = float(response[row, col])
    if 0 < row < response.shape[0] - 1:
        dy = offset(float(response[row - 1, col]), center, float(response[row + 1, col]))
    if 0 < col < response.shape[1] - 1:
        dx = offset(float(response[row, col - 1]), center, float(response[row, col + 1]))
    return dy, dx


def track_one_point(
    previous_image: np.ndarray,
    current_image: np.ndarray,
    previous_point: TrackPoint,
    template_radius: int,
    search_radius: int,
    min_score: float,
    keep_low_confidence: bool,
) -> TrackPoint:
    if not np.isfinite(previous_point.x) or not np.isfinite(previous_point.y):
        return TrackPoint(np.nan, np.nan, np.nan, False)

    template_info = crop_centered(
        previous_image,
        previous_point.x,
        previous_point.y,
        template_radius,
    )
    search_info = crop_search_region(
        current_image,
        previous_point.x,
        previous_point.y,
        template_radius,
        search_radius,
    )
    if template_info is None or search_info is None:
        return TrackPoint(np.nan, np.nan, np.nan, False)

    template, _, _ = template_info
    search, search_x0, search_y0 = search_info
    if float(np.std(template)) < 1e-8:
        return TrackPoint(np.nan, np.nan, np.nan, False)

    response = match_template(search, template, pad_input=False)
    peak_row, peak_col = np.unravel_index(np.argmax(response), response.shape)
    score = float(response[peak_row, peak_col])
    dy, dx = refine_peak(response, int(peak_row), int(peak_col))

    x = search_x0 + float(peak_col) + dx + template_radius
    y = search_y0 + float(peak_row) + dy + template_radius
    valid = score >= min_score
    if not valid and not keep_low_confidence:
        return TrackPoint(np.nan, np.nan, score, False)
    return TrackPoint(x, y, score, valid)


def track_one_point_reference(
    reference_image: np.ndarray,
    current_image: np.ndarray,
    reference_point: PointDef,
    previous_point: TrackPoint,
    template_radius: int,
    search_radius: int,
    min_score: float,
    keep_low_confidence: bool,
) -> TrackPoint:
    if not np.isfinite(previous_point.x) or not np.isfinite(previous_point.y):
        return TrackPoint(np.nan, np.nan, np.nan, False)

    template_info = crop_centered(
        reference_image,
        reference_point.x,
        reference_point.y,
        template_radius,
    )
    search_info = crop_search_region(
        current_image,
        previous_point.x,
        previous_point.y,
        template_radius,
        search_radius,
    )
    if template_info is None or search_info is None:
        return TrackPoint(np.nan, np.nan, np.nan, False)

    template, _, _ = template_info
    search, search_x0, search_y0 = search_info
    if float(np.std(template)) < 1e-8:
        return TrackPoint(np.nan, np.nan, np.nan, False)

    response = match_template(search, template, pad_input=False)
    peak_row, peak_col = np.unravel_index(np.argmax(response), response.shape)
    score = float(response[peak_row, peak_col])
    dy, dx = refine_peak(response, int(peak_row), int(peak_col))

    x = search_x0 + float(peak_col) + dx + template_radius
    y = search_y0 + float(peak_row) + dy + template_radius
    valid = score >= min_score
    if not valid and not keep_low_confidence:
        return TrackPoint(np.nan, np.nan, score, False)
    return TrackPoint(x, y, score, valid)


def track_points(
    images: list[ImageRef],
    points: list[PointDef],
    template_radius: int,
    search_radius: int,
    min_score: float,
    keep_low_confidence: bool,
    template_mode: str,
) -> dict[str, list[TrackPoint]]:
    tracks: dict[str, list[TrackPoint]] = {
        point.point_id: [TrackPoint(point.x, point.y, 1.0, True)] for point in points
    }

    reference_image = load_gray(images[0])
    previous_image = load_gray(images[0])
    for image_index, image_path in enumerate(images[1:], start=1):
        current_image = load_gray(image_path)
        for point in points:
            previous_point = tracks[point.point_id][-1]
            if template_mode == "reference":
                tracked = track_one_point_reference(
                    reference_image,
                    current_image,
                    point,
                    previous_point,
                    template_radius,
                    search_radius,
                    min_score,
                    keep_low_confidence,
                )
            else:
                tracked = track_one_point(
                    previous_image,
                    current_image,
                    previous_point,
                    template_radius,
                    search_radius,
                    min_score,
                    keep_low_confidence,
                )
            tracks[point.point_id].append(tracked)

        previous_image = current_image
        if image_index == 1 or (image_index + 1) % 25 == 0 or image_index == len(images) - 1:
            print(f"Tracked frame {image_index + 1}/{len(images)}: {image_path.name}")

    return tracks


def parse_pairs(pair_spec: str, point_ids: list[str]) -> list[tuple[str, str]]:
    if len(point_ids) < 2:
        raise ValueError("At least two point IDs are needed.")

    if pair_spec == "adjacent":
        return list(zip(point_ids[:-1], point_ids[1:]))
    if pair_spec == "all":
        return list(combinations(point_ids, 2))

    pairs: list[tuple[str, str]] = []
    valid_ids = set(point_ids)
    for raw_pair in pair_spec.split(","):
        raw_pair = raw_pair.strip()
        if not raw_pair:
            continue
        if "-" not in raw_pair:
            raise ValueError(f"Pair '{raw_pair}' must look like A-B.")
        left, right = [part.strip() for part in raw_pair.split("-", maxsplit=1)]
        if left not in valid_ids or right not in valid_ids:
            raise ValueError(
                f"Pair '{raw_pair}' references unknown point IDs. "
                f"Known IDs: {', '.join(point_ids)}"
            )
        pairs.append((left, right))

    if not pairs:
        raise ValueError("No strain point pairs were parsed.")
    return pairs


def distance(point_a: TrackPoint, point_b: TrackPoint) -> float:
    if not (point_a.valid and point_b.valid):
        return np.nan
    return math.hypot(point_b.x - point_a.x, point_b.y - point_a.y)


def build_tracking_table(
    images: list[ImageRef],
    tracks: dict[str, list[TrackPoint]],
    fps: float | None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for frame_index, image_path in enumerate(images):
        for point_id, track in tracks.items():
            point = track[frame_index]
            rows.append(
                {
                    "frame_index": frame_index,
                    "time_s": frame_index / fps if fps else np.nan,
                    "image_name": image_path.name,
                    "point_id": point_id,
                    "x_px": point.x,
                    "y_px": point.y,
                    "score": point.score,
                    "valid": point.valid,
                }
            )
    return pd.DataFrame(rows)


def build_strain_table(
    images: list[ImageRef],
    tracks: dict[str, list[TrackPoint]],
    pairs: list[tuple[str, str]],
    mm_per_pixel: float | None,
    fps: float | None,
) -> pd.DataFrame:
    initial_lengths: dict[str, float] = {}
    for left, right in pairs:
        pair_name = f"{left}-{right}"
        initial_lengths[pair_name] = distance(tracks[left][0], tracks[right][0])
        if not np.isfinite(initial_lengths[pair_name]) or initial_lengths[pair_name] <= 0:
            raise ValueError(f"Initial length for pair {pair_name} is invalid.")

    rows: list[dict[str, object]] = []
    for frame_index, image_path in enumerate(images):
        for left, right in pairs:
            pair_name = f"{left}-{right}"
            length_px = distance(tracks[left][frame_index], tracks[right][frame_index])
            initial_px = initial_lengths[pair_name]
            strain = (length_px - initial_px) / initial_px if np.isfinite(length_px) else np.nan
            rows.append(
                {
                    "frame_index": frame_index,
                    "time_s": frame_index / fps if fps else np.nan,
                    "image_name": image_path.name,
                    "pair": pair_name,
                    "length_px": length_px,
                    "length_mm": length_px * mm_per_pixel if mm_per_pixel else np.nan,
                    "initial_length_px": initial_px,
                    "initial_length_mm": initial_px * mm_per_pixel if mm_per_pixel else np.nan,
                    "engineering_strain": strain,
                    "strain_percent": strain * 100.0 if np.isfinite(strain) else np.nan,
                    "valid": np.isfinite(strain),
                }
            )
    return pd.DataFrame(rows)


def fit_affine_robust(
    initial_xy: np.ndarray,
    current_xy: np.ndarray,
    residual_threshold: float,
    iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray, float]:
    if len(initial_xy) < 3:
        raise ValueError("At least three points are needed for affine strain.")

    inliers = np.ones(len(initial_xy), dtype=bool)
    coeff = np.zeros((3, 2), dtype=float)

    for _ in range(iterations):
        design = np.column_stack(
            [
                initial_xy[inliers, 0],
                initial_xy[inliers, 1],
                np.ones(np.count_nonzero(inliers)),
            ]
        )
        coeff, _, _, _ = np.linalg.lstsq(design, current_xy[inliers], rcond=None)
        predicted = np.column_stack(
            [initial_xy[:, 0], initial_xy[:, 1], np.ones(len(initial_xy))]
        ) @ coeff
        residuals = np.linalg.norm(current_xy - predicted, axis=1)
        median = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - median)))
        robust_sigma = 1.4826 * mad
        threshold = max(residual_threshold, median + 3.0 * robust_sigma)
        next_inliers = residuals <= threshold
        if np.count_nonzero(next_inliers) < 3 or np.array_equal(next_inliers, inliers):
            break
        inliers = next_inliers

    predicted_inliers = np.column_stack(
        [
            initial_xy[inliers, 0],
            initial_xy[inliers, 1],
            np.ones(np.count_nonzero(inliers)),
        ]
    ) @ coeff
    residuals_inliers = np.linalg.norm(current_xy[inliers] - predicted_inliers, axis=1)
    rmse = float(np.sqrt(np.mean(residuals_inliers**2))) if len(residuals_inliers) else np.nan
    return coeff, inliers, rmse


def build_affine_strain_table(
    images: list[ImageRef],
    tracks: dict[str, list[TrackPoint]],
    fps: float | None,
    residual_threshold: float,
) -> pd.DataFrame:
    point_ids = list(tracks)
    initial_by_id = {
        point_id: np.array([tracks[point_id][0].x, tracks[point_id][0].y], dtype=float)
        for point_id in point_ids
        if tracks[point_id][0].valid
    }

    rows: list[dict[str, object]] = []
    for frame_index, image_path in enumerate(images):
        initial_points: list[np.ndarray] = []
        current_points: list[np.ndarray] = []
        for point_id in point_ids:
            current = tracks[point_id][frame_index]
            if point_id not in initial_by_id or not current.valid:
                continue
            if not np.isfinite(current.x) or not np.isfinite(current.y):
                continue
            initial_points.append(initial_by_id[point_id])
            current_points.append(np.array([current.x, current.y], dtype=float))

        if len(initial_points) < 3:
            rows.append(
                {
                    "frame_index": frame_index,
                    "time_s": frame_index / fps if fps else np.nan,
                    "image_name": image_path.name,
                    "n_points": len(initial_points),
                    "n_inliers": 0,
                    "rmse_px": np.nan,
                    "epsilon_xx": np.nan,
                    "epsilon_yy": np.nan,
                    "epsilon_xx_percent": np.nan,
                    "epsilon_yy_percent": np.nan,
                    "gamma_xy": np.nan,
                    "translation_x_px": np.nan,
                    "translation_y_px": np.nan,
                    "valid": False,
                }
            )
            continue

        initial_xy = np.vstack(initial_points)
        current_xy = np.vstack(current_points)
        coeff, inliers, rmse = fit_affine_robust(initial_xy, current_xy, residual_threshold)
        axx = float(coeff[0, 0])
        bxy = float(coeff[1, 0])
        ayx = float(coeff[0, 1])
        byy = float(coeff[1, 1])
        tx = float(coeff[2, 0])
        ty = float(coeff[2, 1])
        epsilon_xx = axx - 1.0
        epsilon_yy = byy - 1.0

        rows.append(
            {
                "frame_index": frame_index,
                "time_s": frame_index / fps if fps else np.nan,
                "image_name": image_path.name,
                "n_points": len(initial_points),
                "n_inliers": int(np.count_nonzero(inliers)),
                "rmse_px": rmse,
                "epsilon_xx": epsilon_xx,
                "epsilon_yy": epsilon_yy,
                "epsilon_xx_percent": epsilon_xx * 100.0,
                "epsilon_yy_percent": epsilon_yy * 100.0,
                "gamma_xy": bxy + ayx,
                "translation_x_px": tx,
                "translation_y_px": ty,
                "valid": int(np.count_nonzero(inliers)) >= 3,
            }
        )
    return pd.DataFrame(rows)


def filter_tracks_by_quality(
    tracks: dict[str, list[TrackPoint]],
    min_valid_fraction: float,
    max_step_px: float,
) -> dict[str, list[TrackPoint]]:
    if max_step_px <= 0:
        return tracks

    filtered: dict[str, list[TrackPoint]] = {}
    for point_id, track in tracks.items():
        valid_points = [
            point
            for point in track
            if point.valid and np.isfinite(point.x) and np.isfinite(point.y)
        ]
        valid_fraction = len(valid_points) / len(track) if track else 0.0
        if valid_fraction < min_valid_fraction:
            continue

        max_step = 0.0
        previous: TrackPoint | None = None
        for point in track:
            if not point.valid or not np.isfinite(point.x) or not np.isfinite(point.y):
                previous = None
                continue
            if previous is not None:
                step = math.hypot(point.x - previous.x, point.y - previous.y)
                max_step = max(max_step, step)
            previous = point

        if max_step <= max_step_px:
            filtered[point_id] = track

    return filtered


def build_affine_linear_fit_table(
    affine_table: pd.DataFrame,
    fps: float | None,
    component: str,
    fit_start_frame: int | None,
    fit_end_frame: int | None,
) -> pd.DataFrame:
    fit_group = affine_table[affine_table["valid"]].copy()
    if fit_start_frame is not None:
        fit_group = fit_group[fit_group["frame_index"] >= fit_start_frame]
    if fit_end_frame is not None:
        fit_group = fit_group[fit_group["frame_index"] <= fit_end_frame]

    if len(fit_group) < 2:
        return pd.DataFrame(
            [
                {
                    "component": component,
                    "fit_start_frame": fit_start_frame,
                    "fit_end_frame": fit_end_frame,
                    "n_points": len(fit_group),
                    "slope_strain_per_frame": np.nan,
                    "slope_percent_per_frame": np.nan,
                    "slope_strain_per_second": np.nan,
                    "slope_percent_per_second": np.nan,
                    "intercept_strain": np.nan,
                    "r_squared": np.nan,
                }
            ]
        )

    x = fit_group["frame_index"].to_numpy(dtype=float)
    y = fit_group[component].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, deg=1)
    predicted = slope * x + intercept
    residual_sum = float(np.sum((y - predicted) ** 2))
    total_sum = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else np.nan

    return pd.DataFrame(
        [
            {
                "component": component,
                "fit_start_frame": int(x.min()),
                "fit_end_frame": int(x.max()),
                "n_points": len(fit_group),
                "slope_strain_per_frame": slope,
                "slope_percent_per_frame": slope * 100.0,
                "slope_strain_per_second": slope * fps if fps else np.nan,
                "slope_percent_per_second": slope * 100.0 * fps if fps else np.nan,
                "intercept_strain": intercept,
                "r_squared": r_squared,
            }
        ]
    )


def plot_trajectories(images: list[ImageRef], tracks: dict[str, list[TrackPoint]], output: Path) -> None:
    rgb = load_rgb(images[0])
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(rgb)
    for point_id, track in tracks.items():
        xy = np.array([[p.x, p.y] for p in track if np.isfinite(p.x) and np.isfinite(p.y)])
        if len(xy) == 0:
            continue
        ax.plot(xy[:, 0], xy[:, 1], marker="o", markersize=2, linewidth=1.5, label=point_id)
        ax.text(xy[0, 0], xy[0, 1], point_id, color="white", fontsize=9)
    ax.set_title("Tracked point trajectories")
    ax.set_axis_off()
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    safe_savefig(fig, output, dpi=180)
    plt.close(fig)


def plot_selected_points(image: ImageRef, points: list[PointDef], output: Path) -> None:
    gray = load_gray(image)
    display = contrast_stretch(gray)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(display, cmap="gray", origin="upper")
    ax.set_title("Selected tracking points")
    ax.set_xlabel("x pixels")
    ax.set_ylabel("y pixels")
    ax.grid(color="yellow", alpha=0.25)

    xs = [point.x for point in points]
    ys = [point.y for point in points]
    if len(points) <= 4:
        ax.plot(xs, ys, color="#ff3333", linewidth=1.5, alpha=0.9)
    ax.scatter(xs, ys, color="#ff3333", s=45)
    for point in points:
        ax.text(
            point.x + 10,
            point.y - 10,
            point.point_id,
            color="#ff3333",
            fontsize=11,
            fontweight="bold",
        )

    fig.tight_layout()
    safe_savefig(fig, output, dpi=180)
    plt.close(fig)


def build_linear_fit_table(
    strain_table: pd.DataFrame,
    fps: float | None,
    fit_start_frame: int | None,
    fit_end_frame: int | None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pair_name, group in strain_table.groupby("pair"):
        fit_group = group[group["valid"]].copy()
        if fit_start_frame is not None:
            fit_group = fit_group[fit_group["frame_index"] >= fit_start_frame]
        if fit_end_frame is not None:
            fit_group = fit_group[fit_group["frame_index"] <= fit_end_frame]

        if len(fit_group) < 2:
            rows.append(
                {
                    "pair": pair_name,
                    "fit_start_frame": fit_start_frame,
                    "fit_end_frame": fit_end_frame,
                    "n_points": len(fit_group),
                    "slope_strain_per_frame": np.nan,
                    "slope_percent_per_frame": np.nan,
                    "slope_strain_per_second": np.nan,
                    "slope_percent_per_second": np.nan,
                    "intercept_strain": np.nan,
                    "r_squared": np.nan,
                }
            )
            continue

        x = fit_group["frame_index"].to_numpy(dtype=float)
        y = fit_group["engineering_strain"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, deg=1)
        predicted = slope * x + intercept
        residual_sum = float(np.sum((y - predicted) ** 2))
        total_sum = float(np.sum((y - np.mean(y)) ** 2))
        r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else np.nan

        rows.append(
            {
                "pair": pair_name,
                "fit_start_frame": int(x.min()),
                "fit_end_frame": int(x.max()),
                "n_points": len(fit_group),
                "slope_strain_per_frame": slope,
                "slope_percent_per_frame": slope * 100.0,
                "slope_strain_per_second": slope * fps if fps else np.nan,
                "slope_percent_per_second": slope * 100.0 * fps if fps else np.nan,
                "intercept_strain": intercept,
                "r_squared": r_squared,
            }
        )
    return pd.DataFrame(rows)


def plot_strain(
    strain_table: pd.DataFrame,
    output: Path,
    fps: float | None,
    linear_fit_table: pd.DataFrame | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    x_column = "time_s" if fps else "frame_index"
    for pair_name, group in strain_table.groupby("pair"):
        ax.plot(group[x_column], group["strain_percent"], marker="o", markersize=2, label=pair_name)
        if linear_fit_table is not None:
            fit_row = linear_fit_table[linear_fit_table["pair"] == pair_name]
            if not fit_row.empty and np.isfinite(float(fit_row.iloc[0]["slope_strain_per_frame"])):
                row = fit_row.iloc[0]
                fit_group = group[group["valid"]].copy()
                fit_group = fit_group[fit_group["frame_index"] >= int(row["fit_start_frame"])]
                fit_group = fit_group[fit_group["frame_index"] <= int(row["fit_end_frame"])]
                if not fit_group.empty:
                    x_frame = fit_group["frame_index"].to_numpy(dtype=float)
                    y_fit_percent = (
                        float(row["slope_strain_per_frame"]) * x_frame
                        + float(row["intercept_strain"])
                    ) * 100.0
                    x_plot = fit_group[x_column].to_numpy(dtype=float)
                    ax.plot(x_plot, y_fit_percent, linestyle="--", linewidth=1.5, label=f"{pair_name} linear fit")
    ax.set_xlabel("Time (s)" if fps else "Frame index")
    ax.set_ylabel("Engineering strain (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Point pair")
    fig.tight_layout()
    safe_savefig(fig, output, dpi=180)
    plt.close(fig)


def plot_affine_strain(
    affine_table: pd.DataFrame,
    output: Path,
    fps: float | None,
    fit_table: pd.DataFrame | None = None,
    component: str = "epsilon_yy",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    x_column = "time_s" if fps else "frame_index"
    x = affine_table[x_column]
    ax.plot(x, affine_table["epsilon_xx_percent"], linewidth=1.0, alpha=0.75, label="epsilon_xx")
    ax.plot(x, affine_table["epsilon_yy_percent"], linewidth=1.5, label="epsilon_yy")

    if fit_table is not None and not fit_table.empty:
        row = fit_table.iloc[0]
        if np.isfinite(float(row["slope_strain_per_frame"])):
            fit_group = affine_table[affine_table["valid"]].copy()
            fit_group = fit_group[fit_group["frame_index"] >= int(row["fit_start_frame"])]
            fit_group = fit_group[fit_group["frame_index"] <= int(row["fit_end_frame"])]
            frame_x = fit_group["frame_index"].to_numpy(dtype=float)
            fit_y = (
                float(row["slope_strain_per_frame"]) * frame_x
                + float(row["intercept_strain"])
            ) * 100.0
            ax.plot(
                fit_group[x_column],
                fit_y,
                linestyle="--",
                linewidth=1.5,
                label=f"{component} linear fit",
            )

    ax.set_xlabel("Time (s)" if fps else "Frame index")
    ax.set_ylabel("Affine engineering strain (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    safe_savefig(fig, output, dpi=180)
    plt.close(fig)


def save_overlays(
    images: list[ImageRef],
    tracks: dict[str, list[TrackPoint]],
    output_dir: Path,
    every: int,
) -> None:
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(tracks))))
    color_by_id = {point_id: colors[idx % len(colors)] for idx, point_id in enumerate(tracks)}

    for frame_index, image_path in enumerate(images):
        if frame_index % every != 0 and frame_index != len(images) - 1:
            continue
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(load_rgb(image_path))
        for point_id, track in tracks.items():
            color = color_by_id[point_id]
            history = np.array(
                [
                    [p.x, p.y]
                    for p in track[: frame_index + 1]
                    if np.isfinite(p.x) and np.isfinite(p.y)
                ]
            )
            if len(history) == 0:
                continue
            ax.plot(history[:, 0], history[:, 1], color=color, linewidth=1.25)
            current = track[frame_index]
            if np.isfinite(current.x) and np.isfinite(current.y):
                marker = "o" if current.valid else "x"
                ax.scatter([current.x], [current.y], color=[color], marker=marker, s=35)
                ax.text(current.x + 4, current.y + 4, point_id, color="white", fontsize=9)
        ax.set_title(f"{frame_index}: {image_path.name}")
        ax.set_axis_off()
        fig.tight_layout()
        safe_savefig(fig, overlay_dir / f"overlay_{frame_index:06d}.png", dpi=150)
        plt.close(fig)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


def parse_roi(value: str | None) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be x0,y0,x1,y1.")
    x0, y0, x1, y1 = parts
    if x1 <= x0 or y1 <= y0:
        raise argparse.ArgumentTypeError("ROI must have x1 > x0 and y1 > y0.")
    return x0, y0, x1, y1


def auto_select_points(
    first_image: ImageRef,
    count: int,
    template_radius: int,
    min_distance: int,
    roi: tuple[int, int, int, int] | None,
    edge_clearance: int,
    dark_threshold: float,
    bright_threshold: float,
    min_texture: float,
) -> list[PointDef]:
    gray = load_gray(first_image)
    image = contrast_stretch(gray)
    height, width = image.shape
    margin = template_radius + 2

    if roi is None:
        x0, y0, x1, y1 = margin, margin, width - margin, height - margin
    else:
        x0, y0, x1, y1 = roi
        x0 = max(margin, x0)
        y0 = max(margin, y0)
        x1 = min(width - margin, x1)
        y1 = min(height - margin, y1)

    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI is too small after applying the template margin.")

    mask = np.zeros_like(image, dtype=bool)
    mask[y0:y1, x0:x1] = True

    bad_intensity = (gray <= dark_threshold) | (gray >= bright_threshold)
    far_from_bad = distance_transform_edt(~bad_intensity) >= edge_clearance
    mask &= far_from_bad

    patch_size = max(3, 2 * template_radius + 1)
    mean = uniform_filter(image, size=patch_size)
    mean_sq = uniform_filter(image * image, size=patch_size)
    local_texture = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    local_texture[~mask] = 0.0

    coordinates = corner_peaks(
        local_texture,
        min_distance=min_distance,
        threshold_abs=min_texture,
        num_peaks=count * 8,
        exclude_border=margin,
    )

    candidates: list[tuple[float, int, int]] = []
    for row, col in coordinates:
        if not mask[row, col]:
            continue
        patch_info = crop_centered(image, float(col), float(row), template_radius)
        if patch_info is None:
            continue
        patch, _, _ = patch_info
        patch_mask = mask[
            row - template_radius : row + template_radius + 1,
            col - template_radius : col + template_radius + 1,
        ]
        if patch_mask.shape != patch.shape or float(np.mean(patch_mask)) < 0.98:
            continue
        patch_std = float(np.std(patch))
        if patch_std < min_texture:
            continue
        candidates.append((patch_std + float(local_texture[row, col]), int(row), int(col)))

    candidates.sort(reverse=True)
    points = [
        PointDef(f"p{idx:03d}", float(col), float(row))
        for idx, (_, row, col) in enumerate(candidates[:count])
    ]

    if len(points) < 3:
        raise ValueError(
            "Automatic point selection found too few textured points. "
            "Try a larger ROI, lower --auto-min-distance, or click points manually."
        )
    return points


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track clicked/image points through a mechanical-test image sequence and calculate engineering strain.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "images",
        help=(
            "Image directory, zip file, single image, or glob pattern such as "
            "C:\\test\\frames\\*.png."
        ),
    )
    parser.add_argument(
        "--output",
        default="strain_results",
        help="Directory for CSV files, plots, and optional overlays.",
    )
    parser.add_argument(
        "--points",
        type=Path,
        help="CSV with id,x,y columns. If omitted, an interactive click window opens.",
    )
    parser.add_argument(
        "--auto-points",
        action="store_true",
        help="Automatically select many textured tracking points on the first frame.",
    )
    parser.add_argument(
        "--auto-point-count",
        type=positive_int,
        default=40,
        help="Number of points selected when --auto-points is used.",
    )
    parser.add_argument(
        "--auto-min-distance",
        type=positive_int,
        default=60,
        help="Minimum spacing between automatically selected points, in pixels.",
    )
    parser.add_argument(
        "--auto-edge-clearance",
        type=positive_int,
        default=60,
        help="Reject automatic points this many pixels from dark/bright fixture or edge regions.",
    )
    parser.add_argument(
        "--auto-dark-threshold",
        type=float,
        default=0.12,
        help="Raw grayscale threshold used to reject dark fixture regions for automatic points.",
    )
    parser.add_argument(
        "--auto-bright-threshold",
        type=float,
        default=0.97,
        help="Raw grayscale threshold used to reject saturated bright regions for automatic points.",
    )
    parser.add_argument(
        "--auto-min-texture",
        type=float,
        default=0.025,
        help="Minimum local texture standard deviation for automatic points.",
    )
    parser.add_argument(
        "--roi",
        type=parse_roi,
        help="Optional auto-point region as x0,y0,x1,y1 in first-frame pixels.",
    )
    parser.add_argument(
        "--strain-mode",
        choices=["auto", "pair", "affine", "both"],
        default="auto",
        help="Which strain calculation to write. Auto uses affine for 3+ auto points, otherwise pair.",
    )
    parser.add_argument(
        "--picker",
        choices=["tkinter", "matplotlib"],
        default="tkinter",
        help="Interactive point picker used when --points is omitted.",
    )
    parser.add_argument(
        "--num-points",
        type=positive_int,
        help="Optional number of points to click. The picker closes automatically after this many clicks.",
    )
    parser.add_argument(
        "--select-only",
        action="store_true",
        help="Only select/save points and selected_points.png, then stop before tracking.",
    )
    parser.add_argument(
        "--pairs",
        default="adjacent",
        help="Strain pairs: adjacent, all, or explicit IDs like 0-1,2-3.",
    )
    parser.add_argument(
        "--template-radius",
        type=positive_int,
        default=20,
        help="Half-size of the square patch tracked around each point, in pixels.",
    )
    parser.add_argument(
        "--search-radius",
        type=positive_int,
        default=60,
        help="Maximum point movement allowed between consecutive frames, in pixels.",
    )
    parser.add_argument(
        "--template-mode",
        choices=["previous", "reference"],
        default="reference",
        help="Use the previous-frame patch or the original first-frame patch for matching.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.45,
        help="Minimum normalized correlation score for a point to count as valid.",
    )
    parser.add_argument(
        "--keep-low-confidence",
        action="store_true",
        help="Continue tracking low-score matches but mark those frames invalid.",
    )
    parser.add_argument(
        "--affine-residual-threshold",
        type=float,
        default=5.0,
        help="Minimum residual cutoff in pixels for robust affine-strain outlier rejection.",
    )
    parser.add_argument(
        "--max-track-step",
        type=float,
        default=15.0,
        help="For affine strain, discard tracks with a larger frame-to-frame jump. Use 0 to disable.",
    )
    parser.add_argument(
        "--min-track-valid-fraction",
        type=float,
        default=0.95,
        help="For affine strain, discard tracks valid in less than this fraction of frames.",
    )
    parser.add_argument(
        "--mm-per-pixel",
        type=float,
        help="Optional calibration factor. Strain is unchanged; lengths are also written in mm.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        help="Optional frame rate. Adds time_s and plots strain versus time.",
    )
    parser.add_argument(
        "--fit-start-frame",
        type=int,
        help="First frame included in the linear strain fit.",
    )
    parser.add_argument(
        "--fit-end-frame",
        type=int,
        help="Last frame included in the linear strain fit.",
    )
    parser.add_argument(
        "--save-overlays",
        action="store_true",
        help="Save one annotated image per frame to output/overlays.",
    )
    parser.add_argument(
        "--overlay-every",
        type=positive_int,
        default=1,
        help="Save every Nth overlay frame; the final frame is always saved.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PNG trajectory and strain plots.",
    )
    parser.add_argument(
        "--max-frames",
        type=positive_int,
        help="Optional limit for quick tests; processes only the first N frames.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = collect_images(args.images)
    if args.max_frames:
        images = images[: args.max_frames]
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.points and args.auto_points:
        raise ValueError("Use either --points or --auto-points, not both.")

    if args.points:
        points = read_points(args.points)
    elif args.auto_points:
        points = auto_select_points(
            first_image=images[0],
            count=args.auto_point_count,
            template_radius=args.template_radius,
            min_distance=args.auto_min_distance,
            roi=args.roi,
            edge_clearance=args.auto_edge_clearance,
            dark_threshold=args.auto_dark_threshold,
            bright_threshold=args.auto_bright_threshold,
            min_texture=args.auto_min_texture,
        )
        write_points(output_dir / "points.csv", points)
        write_points(output_dir / "auto_points.csv", points)
    else:
        points = select_points_interactively(images[0], args.picker, args.num_points)
        write_points(output_dir / "points.csv", points)

    plot_selected_points(images[0], points, output_dir / "selected_points.png")
    if args.select_only:
        print("")
        print(f"Images found: {len(images)}")
        print(f"Points selected: {len(points)}")
        print(f"Points CSV: {(output_dir / 'points.csv').resolve()}")
        print(f"Point preview: {(output_dir / 'selected_points.png').resolve()}")
        return

    point_ids = [point.point_id for point in points]
    strain_mode = args.strain_mode
    if strain_mode == "auto":
        strain_mode = "affine" if args.auto_points and len(points) >= 3 else "pair"
    run_pair_strain = strain_mode in {"pair", "both"}
    run_affine_strain = strain_mode in {"affine", "both"}

    if run_affine_strain and len(points) < 3:
        raise ValueError("Affine strain needs at least three points.")

    pairs: list[tuple[str, str]] = []
    if run_pair_strain:
        pairs = parse_pairs(args.pairs, point_ids)

    tracks = track_points(
        images=images,
        points=points,
        template_radius=args.template_radius,
        search_radius=args.search_radius,
        min_score=args.min_score,
        keep_low_confidence=args.keep_low_confidence,
        template_mode=args.template_mode,
    )

    tracking_table = build_tracking_table(images, tracks, args.fps)
    tracking_path = safe_to_csv(tracking_table, output_dir / "tracking.csv")

    strain_path: Path | None = None
    linear_fit_path: Path | None = None
    affine_path: Path | None = None
    affine_fit_path: Path | None = None
    strain_table: pd.DataFrame | None = None
    linear_fit_table: pd.DataFrame | None = None
    affine_table: pd.DataFrame | None = None
    affine_fit_table: pd.DataFrame | None = None

    if run_pair_strain:
        strain_table = build_strain_table(images, tracks, pairs, args.mm_per_pixel, args.fps)
        linear_fit_table = build_linear_fit_table(
            strain_table,
            args.fps,
            args.fit_start_frame,
            args.fit_end_frame,
        )
        strain_path = safe_to_csv(strain_table, output_dir / "strain.csv")
        linear_fit_path = safe_to_csv(linear_fit_table, output_dir / "linear_fit.csv")

    if run_affine_strain:
        affine_tracks = filter_tracks_by_quality(
            tracks,
            args.min_track_valid_fraction,
            args.max_track_step,
        )
        if len(affine_tracks) < 3:
            print(
                "Track-quality filtering left fewer than three points; "
                "falling back to all tracks for affine strain."
            )
            affine_tracks = tracks
        elif len(affine_tracks) != len(tracks):
            print(
                f"Affine strain using {len(affine_tracks)}/{len(tracks)} tracks "
                "after quality filtering."
            )
        affine_table = build_affine_strain_table(
            images,
            affine_tracks,
            args.fps,
            args.affine_residual_threshold,
        )
        affine_fit_table = build_affine_linear_fit_table(
            affine_table,
            args.fps,
            "epsilon_yy",
            args.fit_start_frame,
            args.fit_end_frame,
        )
        affine_path = safe_to_csv(affine_table, output_dir / "affine_strain.csv")
        affine_fit_path = safe_to_csv(affine_fit_table, output_dir / "affine_linear_fit.csv")

    if not args.no_plots:
        plot_trajectories(images, tracks, output_dir / "trajectories.png")
        if strain_table is not None:
            plot_strain(strain_table, output_dir / "strain_plot.png", args.fps, linear_fit_table)
        if affine_table is not None:
            plot_affine_strain(
                affine_table,
                output_dir / "affine_strain_plot.png",
                args.fps,
                affine_fit_table,
            )

    if args.save_overlays:
        save_overlays(images, tracks, output_dir, args.overlay_every)

    print("")
    print(f"Images processed: {len(images)}")
    print(f"Points tracked: {len(points)}")
    if pairs:
        print(f"Strain pairs: {', '.join(f'{a}-{b}' for a, b in pairs)}")
    print(f"Strain mode: {strain_mode}")
    print(f"Results written to: {output_dir.resolve()}")
    print(f"Tracking CSV: {tracking_path.resolve()}")
    if strain_path:
        print(f"Strain CSV: {strain_path.resolve()}")
    if linear_fit_path:
        print(f"Linear fit CSV: {linear_fit_path.resolve()}")
    if affine_path:
        print(f"Affine strain CSV: {affine_path.resolve()}")
    if affine_fit_path:
        print(f"Affine linear fit CSV: {affine_fit_path.resolve()}")




# ---- batch shear-strain CLI ----
import argparse
import csv
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd



IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class SequenceJob:
    name: str
    source: str
    frame_count: int
    fps: float | None
    status: str
    reason: str = ""


def sanitize_name(value: str) -> str:
    value = re.sub(r"\.zip$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = value.strip("._")
    return value or "sequence"


def parse_fps_from_text(text: str) -> float | None:
    match = re.search(r"Average Frame Rate\s*=\s*([0-9]+(?:\.[0-9]+)?)", text)
    if match:
        return float(match.group(1))
    match = re.search(r"(?:fps|frame rate)\D+([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def read_zip_text(archive: zipfile.ZipFile, name: str) -> str:
    return archive.read(name).decode("utf-8", errors="replace")


def discover_zip_sequences(zip_path: Path, min_frames: int) -> list[SequenceJob]:
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        return [
            SequenceJob(
                name=sanitize_name(zip_path.stem),
                source=str(zip_path),
                frame_count=0,
                fps=None,
                status="incomplete_or_invalid_zip",
                reason="Zip central directory is not readable; download is probably incomplete.",
            )
        ]

    with archive:
        image_counts: dict[str, int] = {}
        log_files: list[str] = []
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            suffix = Path(name).suffix.lower()
            folder = str(Path(name).parent).replace("\\", "/")
            if suffix in IMAGE_EXTENSIONS:
                image_counts[folder] = image_counts.get(folder, 0) + 1
            if name.lower().endswith("log.txt"):
                log_files.append(name)

        jobs: list[SequenceJob] = []
        for folder, count in sorted(image_counts.items()):
            if count < min_frames:
                continue

            fps = None
            for log_name in log_files:
                log_folder = str(Path(log_name).parent).replace("\\", "/")
                if log_folder == folder or log_name.startswith(f"{folder}/"):
                    fps = parse_fps_from_text(read_zip_text(archive, log_name))
                    if fps:
                        break

            display_name = sanitize_name(Path(folder).name if folder != "." else zip_path.stem)
            source = str(zip_path) if folder == "." else f"{zip_path}\\{folder}"
            status = "ready" if fps else "missing_timing"
            reason = "" if fps else "No camera log/frame rate found; time_s would be invented."
            jobs.append(SequenceJob(display_name, source, count, fps, status, reason))

        if not jobs:
            return [
                SequenceJob(
                    name=sanitize_name(zip_path.stem),
                    source=str(zip_path),
                    frame_count=0,
                    fps=None,
                    status="no_image_sequence",
                    reason=f"No image folder with at least {min_frames} frames.",
                )
            ]
        return jobs


def discover_sequences(inputs: list[Path], min_frames: int) -> list[SequenceJob]:
    jobs: list[SequenceJob] = []
    for input_path in inputs:
        if input_path.is_file() and input_path.suffix.lower() == ".zip":
            jobs.extend(discover_zip_sequences(input_path, min_frames))
        elif input_path.is_dir():
            for zip_path in sorted(input_path.glob("*.zip")):
                jobs.extend(discover_zip_sequences(zip_path, min_frames))
    return jobs


def adaptive_settings(first_image: ImageRef) -> dict[str, object]:
    height, width = load_gray(first_image).shape
    min_dim = min(width, height)
    template_radius = max(8, min(18, int(round(min_dim / 110))))
    return {
        "template_radius": template_radius,
        "search_radius": max(20, int(round(template_radius * 1.7))),
        "auto_point_count": 50,
        "auto_min_distance": max(25, int(round(template_radius * 3.0))),
        "auto_edge_clearance": max(20, int(round(min_dim * 0.023))),
        "roi": (
            int(round(width * 0.25)),
            int(round(height * 0.13)),
            int(round(width * 0.73)),
            int(round(height * 0.88)),
        ),
    }


def contiguous_true_runs(values: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(values):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(values) - 1))
    return runs


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    slope, intercept = np.polyfit(x, y, deg=1)
    predicted = slope * x + intercept
    residual_sum = float(np.sum((y - predicted) ** 2))
    total_sum = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - residual_sum / total_sum if total_sum > 0 else float("nan")


def choose_usable_window(
    affine_table: pd.DataFrame,
    min_length: int,
    min_r2: float,
    component: str,
) -> tuple[int, int, float]:
    table = affine_table.copy()
    finite = table["valid"].astype(bool) & np.isfinite(table[component])
    strain = table[component].to_numpy(dtype=float)

    if not finite.any():
        raise ValueError("No finite affine strain values.")

    # Ignore the initial nearly-flat seating region.
    strain_percent = strain * 100.0
    active_candidates = np.where(finite.to_numpy() & (strain_percent > 0.1))[0]
    active_start = int(active_candidates[0]) if len(active_candidates) else int(np.where(finite)[0][0])

    smooth = pd.Series(strain_percent).rolling(9, center=True, min_periods=1).median().to_numpy()
    delta = np.diff(smooth, prepend=smooth[0])
    stable_step = np.abs(delta) < 0.25
    candidate = finite.to_numpy() & stable_step
    candidate[:active_start] = False

    best: tuple[int, int, float] | None = None
    for start, end in contiguous_true_runs(candidate):
        if end - start + 1 < min_length:
            continue
        x_all = table.loc[start:end, "frame_index"].to_numpy(dtype=float)
        y_all = table.loc[start:end, component].to_numpy(dtype=float)
        current_end = end
        current_r2 = r_squared(x_all, y_all)
        while current_end - start + 1 >= min_length and (
            not np.isfinite(current_r2) or current_r2 < min_r2
        ):
            current_end -= 1
            x = table.loc[start:current_end, "frame_index"].to_numpy(dtype=float)
            y = table.loc[start:current_end, component].to_numpy(dtype=float)
            current_r2 = r_squared(x, y)
        if current_end - start + 1 < min_length:
            continue
        if best is None or current_end - start > best[1] - best[0]:
            best = (start, current_end, current_r2)

    if best is not None:
        return best

    # Fallback: use the longest finite run, clearly marked by a lower R2 in the audit output.
    finite_runs = contiguous_true_runs(finite.to_numpy())
    if not finite_runs:
        raise ValueError("No usable finite run found.")
    start, end = max(finite_runs, key=lambda run: run[1] - run[0])
    x = table.loc[start:end, "frame_index"].to_numpy(dtype=float)
    y = table.loc[start:end, component].to_numpy(dtype=float)
    return start, end, r_squared(x, y)


def analyze_sequence(
    job: SequenceJob,
    output_dir: Path,
    audit_dir: Path,
    max_frames: int | None,
    min_window_frames: int,
    min_r2: float,
) -> dict[str, object]:
    images = collect_images(job.source)
    if max_frames:
        images = images[:max_frames]

    settings = adaptive_settings(images[0])
    points = auto_select_points(
        first_image=images[0],
        count=int(settings["auto_point_count"]),
        template_radius=int(settings["template_radius"]),
        min_distance=int(settings["auto_min_distance"]),
        roi=settings["roi"],  # type: ignore[arg-type]
        edge_clearance=int(settings["auto_edge_clearance"]),
        dark_threshold=0.12,
        bright_threshold=0.97,
        min_texture=0.025,
    )

    tracks = track_points(
        images=images,
        points=points,
        template_radius=int(settings["template_radius"]),
        search_radius=int(settings["search_radius"]),
        min_score=0.45,
        keep_low_confidence=False,
        template_mode="reference",
    )
    affine = build_affine_strain_table(
        images=images,
        tracks=tracks,
        fps=job.fps,
        residual_threshold=5.0,
    )
    affine["gamma_xy_percent"] = affine["gamma_xy"] * 100.0
    affine["shear_strain"] = affine["gamma_xy"].abs()
    affine["shear_strain_percent"] = affine["shear_strain"] * 100.0

    start, end, fit_r2 = choose_usable_window(affine, min_window_frames, min_r2, "shear_strain")
    fit = build_affine_linear_fit_table(affine, job.fps, "shear_strain", start, end)

    usable = affine.loc[start:end].copy()
    result = pd.DataFrame(
        {
            "time_s": usable["time_s"].to_numpy(dtype=float),
            "strain_percent": usable["shear_strain_percent"].to_numpy(dtype=float),
        }
    )

    result_path = output_dir / f"{job.name}.csv"
    result.to_csv(result_path, index=False)

    audit_dir.mkdir(parents=True, exist_ok=True)
    affine.to_csv(audit_dir / f"{job.name}_affine_audit.csv", index=False)
    fit.to_csv(audit_dir / f"{job.name}_fit_audit.csv", index=False)
    plot_selected_points(images[0], points, audit_dir / f"{job.name}_selected_points.png")

    return {
        "name": job.name,
        "source": job.source,
        "frame_count": job.frame_count,
        "fps": job.fps,
        "usable_start_frame": int(affine.loc[start, "frame_index"]),
        "usable_end_frame": int(affine.loc[end, "frame_index"]),
        "usable_rows": len(result),
        "fit_r2": fit_r2,
        "slope_percent_per_second": fit.iloc[0]["slope_percent_per_second"],
        "result_csv": str(result_path),
        "status": "exported",
    }


def write_audit(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch export read-only shear strain CSVs containing only time_s and strain_percent.",
    )
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        default=None,
        help="Input folder or zip file. Can be passed more than once.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output folder for final result CSVs only.",
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=Path("batch_audit"),
        help="Workspace folder for diagnostics, not raw data.",
    )
    parser.add_argument("--min-frames", type=int, default=50)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--min-window-frames", type=int, default=120)
    parser.add_argument("--min-r2", type=float, default=0.98)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input is None:
        args.input = [Path.home() / "Downloads"]

    args.output.mkdir(parents=True, exist_ok=True)
    args.audit_output.mkdir(parents=True, exist_ok=True)

    jobs = discover_sequences(args.input, args.min_frames)
    audit_rows: list[dict[str, object]] = []
    for job in jobs:
        base = {
            "name": job.name,
            "source": job.source,
            "frame_count": job.frame_count,
            "fps": job.fps,
            "discovery_status": job.status,
            "reason": job.reason,
        }
        if job.status != "ready":
            print(f"SKIP {job.name}: {job.status} - {job.reason}")
            audit_rows.append({**base, "status": "skipped"})
            continue

        print(f"ANALYZE {job.name}: {job.frame_count} frames, fps={job.fps}")
        try:
            result = analyze_sequence(
                job,
                args.output,
                args.audit_output,
                args.max_frames,
                args.min_window_frames,
                args.min_r2,
            )
            audit_rows.append({**base, **result})
            print(
                f"  exported {result['usable_rows']} rows "
                f"({result['usable_start_frame']}-{result['usable_end_frame']}) -> {result['result_csv']}"
            )
        except Exception as exc:
            print(f"FAIL {job.name}: {exc}")
            audit_rows.append({**base, "status": "failed", "reason": str(exc)})

    write_audit(args.audit_output / "batch_status.csv", audit_rows)


if __name__ == "__main__":
    main()
