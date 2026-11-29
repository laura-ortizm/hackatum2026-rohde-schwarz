"""Export a 1080p side-by-side pitch clip: camera POV plus a projected 3D view.

    .venv/bin/python viz_3d/render_side_by_side.py --sequence seq10
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruct import cache_dir, read_cloud  # noqa: E402


def look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return right, up, forward


def project(points: np.ndarray, eye, right, up, forward, focal, cx, cy):
    relative = points - eye
    depth = relative @ forward
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    pixels_u = focal * (relative @ right) / safe + cx
    pixels_v = -focal * (relative @ up) / safe + cy
    return pixels_u, pixels_v, depth


def paint(image: np.ndarray, u, v, color, depth) -> None:
    height, width = image.shape[:2]
    keep = (depth > 0.05) & (u >= 1) & (v >= 1) & (u < width - 2) & (v < height - 2)
    if not np.any(keep):
        return
    u = u[keep].astype(np.int32)
    v = v[keep].astype(np.int32)
    color = color[keep]
    order = np.argsort(-depth[keep])
    u, v, color = u[order], v[order], color[order]
    image[v, u] = color
    image[v, u + 1] = color
    image[v + 1, u] = color
    image[v + 1, u + 1] = color


def polyline(image, pts, color, thickness) -> None:
    finite = np.isfinite(pts).all(axis=1)
    if finite.sum() < 2:
        return
    cv2.polylines(image, [pts[finite].astype(np.int32)], False, color, thickness, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a 1920x1080 side-by-side MP4 from a cached sequence.")
    parser.add_argument("--sequence", default="seq10")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = cache_dir(args.sequence)
    scene_path = folder / "scene.json"
    if not scene_path.is_file():
        raise SystemExit(f"No cache for {args.sequence}. Run viz_3d/reconstruct.py first.")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    points, colors, times = read_cloud(folder / "cloud.bin")
    positions = np.asarray(scene["position"], dtype=np.float64)
    quaternions = np.asarray(scene["quaternion"], dtype=np.float64)
    times_pose = np.asarray(scene["time_s"], dtype=np.float64)
    gt = np.asarray(scene["gt_position"], dtype=np.float64) if scene.get("gt_position") else None
    output = args.output or (folder.parent / f"demo_{args.sequence}_side_by_side.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)

    bounds = points.max(0) - points.min(0)
    center = points.mean(0)
    span = float(max(bounds.max(), 0.4))
    eye = center + np.array([0.42, 0.38, -0.85]) * max(span, 0.8) / 0.8
    right, up, forward = look_at(eye, center + np.array([0.0, 0.05, 0.12]))
    panel_w, panel_h = 960, 1080
    focal = 0.9 * panel_h * np.linalg.norm(eye - center) / max(span, 0.2)
    cx, cy = panel_w / 2, panel_h / 2 + 20

    capture = cv2.VideoCapture(str(folder / "video.mp4"))
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(scene["fps"]),
            "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ],
        stdin=subprocess.PIPE,
    )
    assert encoder.stdin is not None
    grid = np.linspace(-span, span, 9)
    total = min(int(scene["frames"]), int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or scene["frames"]))
    try:
        for index in range(total):
            ok, frame = capture.read()
            if not ok:
                break
            canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
            canvas[:] = (12, 14, 18)
            view = canvas[:, 960:]
            for axis in (0, 2):
                for value in grid:
                    a = np.array([value, 0.0, -span]) if axis == 0 else np.array([-span, 0.0, value])
                    b = np.array([value, 0.0, span]) if axis == 0 else np.array([span, 0.0, value])
                    segment = np.vstack([a, b])
                    pu, pv, depth = project(segment, eye, right, up, forward, focal, cx, cy)
                    if depth.min() > 0:
                        cv2.line(view, (int(pu[0]), int(pv[0])), (int(pu[1]), int(pv[1])), (28, 36, 48), 1, cv2.LINE_AA)

            visible = np.flatnonzero(times <= times_pose[index] + 1e-4)
            if len(visible) > 42000:
                visible = visible[:: max(1, len(visible) // 42000)]
            if len(visible):
                pu, pv, depth = project(points[visible], eye, right, up, forward, focal, cx, cy)
                paint(view, pu, pv, colors[visible][:, ::-1], depth)

            def draw_path(path, color, end):
                if end < 2:
                    return
                pu, pv, depth = project(path[:end], eye, right, up, forward, focal, cx, cy)
                keep = depth > 0.05
                polyline(view, np.column_stack([pu, pv]), color, 2 if color == (255, 214, 90) else 2)

            draw_path(positions, (255, 210, 80), index + 1)
            if gt is not None:
                gu, gv, gd = project(gt, eye, right, up, forward, focal, cx, cy)
                step = np.arange(0, len(gt) - 1, 2)
                for start in step:
                    if gd[start] > 0 and gd[start + 1] > 0:
                        cv2.line(
                            view,
                            (int(gu[start]), int(gv[start])),
                            (int(gu[start + 1]), int(gv[start + 1])),
                            (120, 190, 230),
                            1,
                            cv2.LINE_AA,
                        )

            rotation = Rotation.from_quat(quaternions[index]).as_matrix()
            origin = positions[index]
            x_extent = (scene["width"] / 2) * 0.55 / scene["fx"]
            y_extent = (scene["height"] / 2) * 0.55 / scene["fy"]
            local = np.array([
                [0, 0, 0],
                [x_extent, -y_extent, 0.55],
                [x_extent, y_extent, 0.55],
                [-x_extent, y_extent, 0.55],
                [-x_extent, -y_extent, 0.55],
                [-0.12, 0.08, -0.01],
                [0.12, 0.08, -0.01],
                [0.12, -0.06, -0.01],
                [-0.12, -0.06, -0.01],
            ], dtype=np.float64)
            world_pts = local @ rotation.T + origin
            pu, pv, depth = project(world_pts, eye, right, up, forward, focal, cx, cy)
            pix = np.column_stack([pu, pv]).astype(int)
            for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5)):
                if depth[a] > 0 and depth[b] > 0:
                    cv2.line(view, tuple(pix[a]), tuple(pix[b]), (255, 214, 120), 1, cv2.LINE_AA)

            y0 = (1080 - frame.shape[0]) // 2
            x0 = (960 - frame.shape[1]) // 2
            canvas[y0 : y0 + frame.shape[0], x0 : x0 + frame.shape[1]] = frame
            cv2.putText(canvas, "CAMERA POV", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 210, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, "3D RECONSTRUCTION", (988, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 214, 255), 1, cv2.LINE_AA)
            label = f"{scene['sequence']}  {scene['method']}   t {times_pose[index]:5.2f}s"
            if scene.get("has_gt"):
                label += f"   {scene['pos_err_mm'][index]:5.2f} mm   {scene['ori_err_deg'][index]:.3f} deg"
            cv2.putText(canvas, label, (28, 1050), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 230, 236), 1, cv2.LINE_AA)
            encoder.stdin.write(canvas.tobytes())
            if index % 60 == 0:
                print(f"rendered {index}/{total}", flush=True)
    finally:
        capture.release()
        encoder.stdin.close()
        code = encoder.wait()
    if code != 0:
        raise SystemExit(f"ffmpeg exited {code}")
    print("wrote", output)


if __name__ == "__main__":
    main()
