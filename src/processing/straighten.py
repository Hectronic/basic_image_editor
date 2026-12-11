"""
Basic Image Editor - Precision Auto-Straighten & Interactive Axis Alignment Engine
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Combines sub-pixel OpenCV Line Segment Detection (LSD), adaptive multi-threshold
Canny/Hough fallback, separated Horizontal & Vertical populations with perspective
keystoning compensation, continuous Gaussian orientation density peak finding,
and exact horizontal/vertical user-drawn reference line angle math.
"""

from __future__ import annotations

import math
import cv2
import numpy as np


def compute_angle_from_reference_line(
    p1: tuple[float, float],
    p2: tuple[float, float],
    axis: str = "horizontal",
) -> tuple[float, str]:
    """
    Computes the exact counter-clockwise rotation angle (in degrees) required to align
    the segment `p1 -> p2` (in image coordinates where +x is right, +y is down) with
    the requested target axis:
      - `axis="horizontal"`: levels the segment to 0° (horizontal)
      - `axis="vertical"`: levels the segment to 90° (vertical)
      - `axis="auto"`: picks horizontal when |dx| >= |dy|, vertical otherwise

    Returns `(delta_angle_deg, resolved_axis)`. Returns `(0.0, resolved_axis)` if the
    segment is shorter than 4 pixels.
    """
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    resolved = axis if axis in ("horizontal", "vertical") else ("horizontal" if abs(dx) >= abs(dy) else "vertical")
    if length < 4.0:
        return 0.0, resolved

    if resolved == "horizontal":
        # Orient left -> right so dx >= 0
        if dx < 0.0:
            dx, dy = -dx, -dy
        # Positive dy (sloping down left->right) requires positive CCW rotation in OpenCV
        angle = math.degrees(math.atan2(dy, dx))
        return round(float(angle), 2), "horizontal"

    # Vertical: orient top -> bottom so dy >= 0
    if dy < 0.0:
        dx, dy = -dx, -dy
    # Vector angle relative to +x is atan2(dy, dx) in [0, 180]; vertical is +90°
    # If bottom is left of top (dx < 0 -> clockwise tilt), atan2 > 90 -> positive CCW fix
    angle = math.degrees(math.atan2(dy, dx)) - 90.0
    return round(float(angle), 2), "vertical"


def _sample_segment_contrast_and_coherence(
    gx: np.ndarray,
    gy: np.ndarray,
    grad_mag: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float]:
    """
    Samples normalized edge contrast AND directional gradient coherence along a segment.
    A genuine horizon or architectural edge has consistent gradient direction perpendicular
    to the line (`coherence ~ 0.7..1.0`), whereas random noise or dense foliage cancels out.
    """
    h, w = grad_mag.shape[:2]
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) + 1e-6
    # Unit normal perpendicular to segment
    nx, ny = -dy / length, dx / length
    xs = np.linspace(x1, x2, 11)
    ys = np.linspace(y1, y2, 11)
    xi = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(ys).astype(np.int32), 0, h - 1)
    mags = grad_mag[yi, xi]
    mean_mag = float(np.mean(mags))
    signed_proj = gx[yi, xi] * nx + gy[yi, xi] * ny
    raw_mags = np.sqrt(gx[yi, xi] ** 2 + gy[yi, xi] ** 2) + 1e-6
    coherence = float(abs(np.mean(signed_proj / raw_mags)))
    return mean_mag, coherence


def _extract_candidate_segments(gray_u8: np.ndarray, max_angle: float) -> tuple[list[dict], list[dict]]:
    """
    Extracts sub-pixel near-horizontal and near-vertical line segments using OpenCV LSD
    with adaptive multi-threshold Canny + HoughLinesP complement for soft horizons.
    """
    h, w = gray_u8.shape[:2]
    min_dim = float(min(h, w))
    min_len = max(22.0, min_dim * 0.055)
    border_x = max(4.0, w * 0.02)
    border_y = max(4.0, h * 0.02)

    # Local contrast enhancement helps faint sea/sky horizons and low-contrast architecture
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_u8)
    smooth = cv2.GaussianBlur(enhanced, (3, 3), 0.75)

    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    g_norm = float(np.percentile(grad_mag, 95)) + 1e-4
    grad_mag = np.clip(grad_mag / g_norm, 0.0, 2.0)

    raw_segs: list[tuple[float, float, float, float]] = []

    # 1. Primary sub-pixel OpenCV Line Segment Detector (LSD)
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, _widths, _precs, _nfas = lsd.detect(smooth)
        if lines is not None:
            for seg in lines.reshape(-1, 4):
                raw_segs.append((float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])))
    except Exception:
        pass

    # 2. Adaptive multi-threshold Canny + HoughLinesP (catches dashed/soft continuous horizons)
    blur5 = cv2.GaussianBlur(enhanced, (5, 5), 1.0)
    med = float(np.median(blur5))
    lo_t = max(18, int(round(0.55 * med)))
    hi_t = max(55, int(round(1.35 * med)))
    hough_min_len = max(32, int(round(min_dim * 0.11)))
    for low, high in ((lo_t, hi_t), (35, 110)):
        edges = cv2.Canny(blur5, low, high)
        # Guard against dense white-noise/foliage Canny maps where Hough hallucinates lines
        if float(np.mean(edges > 0)) > 0.20:
            continue
        hlines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 720.0,
            threshold=48,
            minLineLength=hough_min_len,
            maxLineGap=max(10, int(min_dim * 0.025)),
        )
        if hlines is not None:
            for seg in hlines.reshape(-1, 4):
                raw_segs.append((float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])))

    horiz: list[dict] = []
    vert: list[dict] = []

    for x1, y1, x2, y2 in raw_segs:
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue

        # Reject frame-edge artifacts
        mx = 0.5 * (x1 + x2)
        my = 0.5 * (y1 + y2)
        if (mx < border_x or mx > w - border_x) and abs(dx) < 3.0:
            continue
        if (my < border_y or my > h - border_y) and abs(dy) < 3.0:
            continue

        ang = math.degrees(math.atan2(dy, dx))
        contrast, coherence = _sample_segment_contrast_and_coherence(gx, gy, grad_mag, x1, y1, x2, y2)
        if contrast < 0.08 or coherence < 0.45:
            continue

        # Near-horizontal classification
        if abs(ang) <= max_angle or abs(abs(ang) - 180.0) <= max_angle:
            if abs(ang) <= max_angle:
                dev = ang
            else:
                dev = ang - 180.0 if ang > 0 else ang + 180.0
            # Longer spans & middle/upper horizon bands receive higher weight
            y_norm = my / float(max(1, h))
            band_bonus = 1.25 if 0.15 <= y_norm <= 0.85 else 0.85
            weight = (length ** 1.45) * (0.35 + contrast) * band_bonus
            horiz.append(
                {
                    "dev": float(dev),
                    "weight": float(weight),
                    "length": float(length),
                    "x_mid": mx / float(max(1, w)),
                    "y_mid": y_norm,
                    "seg_norm": (x1 / w, y1 / h, x2 / w, y2 / h),
                }
            )
        # Near-vertical classification
        elif abs(abs(ang) - 90.0) <= max_angle:
            dev = ang - 90.0 if ang > 0 else ang + 90.0
            x_norm = mx / float(max(1, w))
            # Central verticals have minimal lens/pitch perspective keystoning
            center_bonus = 1.0 + 0.85 * max(0.0, 1.0 - 2.0 * abs(x_norm - 0.5))
            weight = (length ** 1.40) * (0.35 + contrast) * center_bonus
            vert.append(
                {
                    "dev": float(dev),
                    "weight": float(weight),
                    "length": float(length),
                    "x_mid": x_norm,
                    "y_mid": my / float(max(1, h)),
                    "seg_norm": (x1 / w, y1 / h, x2 / w, y2 / h),
                }
            )

    return horiz, vert


def _find_consensus_mode(
    items: list[dict],
    max_angle: float,
    sigma_deg: float = 0.55,
    inlier_band_deg: float = 1.25,
) -> dict:
    """
    Finds the strongest orientation consensus peak via 0.1°-resolution Gaussian KDE
    and refines it with the weighted mean of inliers within `±inlier_band_deg`.
    """
    if not items:
        return {
            "angle": 0.0,
            "score": 0.0,
            "inlier_ratio": 0.0,
            "inlier_count": 0,
            "total_len": 0.0,
            "inliers": [],
        }

    devs = np.array([it["dev"] for it in items], dtype=np.float32)
    weights = np.array([it["weight"] for it in items], dtype=np.float32)
    total_w = float(np.sum(weights)) + 1e-6

    grid = np.arange(-max_angle, max_angle + 0.05, 0.1, dtype=np.float32)
    diff = grid[:, None] - devs[None, :]
    kernels = np.exp(-0.5 * (diff / float(sigma_deg)) ** 2)
    density = kernels @ weights

    peak_idx = int(np.argmax(density))
    peak_ang = float(grid[peak_idx])
    peak_score = float(density[peak_idx])
    med_density = float(np.median(density)) + 1e-6
    mean_density = float(np.mean(density)) + 1e-6
    prominence = peak_score / max(med_density, mean_density * 0.5)

    inlier_mask = np.abs(devs - peak_ang) <= inlier_band_deg
    if not np.any(inlier_mask):
        return {
            "angle": 0.0,
            "score": 0.0,
            "inlier_ratio": 0.0,
            "inlier_count": 0,
            "total_len": 0.0,
            "prominence": 0.0,
            "inliers": [],
        }

    in_devs = devs[inlier_mask]
    in_weights = weights[inlier_mask]
    in_w_sum = float(np.sum(in_weights))
    refined = float(np.sum(in_devs * in_weights) / (in_w_sum + 1e-6))
    inlier_items = [items[i] for i in range(len(items)) if bool(inlier_mask[i])]
    inlier_items.sort(key=lambda it: it["weight"], reverse=True)
    total_len = float(sum(it["length"] for it in inlier_items))

    return {
        "angle": refined,
        "score": peak_score,
        "inlier_ratio": in_w_sum / total_w,
        "inlier_count": len(inlier_items),
        "total_len": total_len,
        "prominence": float(prominence),
        "inliers": inlier_items,
    }


def _vertical_perspective_balanced_angle(vert_items: list[dict], max_angle: float) -> tuple[float, float, list[dict]] | None:
    """
    Handles architectural keystoning (camera pitched up/down): if left-side verticals and
    right-side verticals each have tight internal consensus but diverge symmetrically due to
    perspective convergence, averages their modes to recover true camera roll.
    """
    left = [it for it in vert_items if it["x_mid"] < 0.44]
    right = [it for it in vert_items if it["x_mid"] > 0.56]
    if len(left) < 2 or len(right) < 2:
        return None
    m_l = _find_consensus_mode(left, max_angle)
    m_r = _find_consensus_mode(right, max_angle)
    if m_l["inlier_count"] < 2 or m_r["inlier_count"] < 2:
        return None
    if m_l["inlier_ratio"] < 0.55 or m_r["inlier_ratio"] < 0.55:
        return None
    if m_l.get("prominence", 0.0) < 2.5 or m_r.get("prominence", 0.0) < 2.5:
        return None
    spread = abs(m_l["angle"] - m_r["angle"])
    # Genuine perspective convergence shows two sharp side modes separated by 1.5°..12°
    if 1.5 <= spread <= 12.0:
        avg_ang = 0.5 * (m_l["angle"] + m_r["angle"])
        combined_inliers = (m_l["inliers"][:4] + m_r["inliers"][:4])
        conf = min(0.92, 0.55 * min(m_l["inlier_ratio"], m_r["inlier_ratio"]) + 0.37)
        return float(avg_ang), float(conf), combined_inliers
    return None


def detect_straighten_angle_detailed(
    img_float: np.ndarray,
    max_angle: float = 12.0,
    axis_mode: str = "auto",
) -> dict:
    """
    Estimates a high-precision counter-clockwise straightening angle (in degrees) along with
    confidence, dominant axis ('horizontal' | 'vertical' | 'both' | 'none'), contributing
    line count, and normalized top consensus reference segments for visual feedback.

    Parameters
    ----------
    img_float : np.ndarray
        RGB float32 array in [0, 1].
    max_angle : float
        Maximum absolute tilt angle to consider (default: 12.0°).
    axis_mode : str
        'auto' (uses best consensus across horizontal & vertical), 'horizontal', or 'vertical'.
    """
    empty = {
        "angle": 0.0,
        "confidence": 0.0,
        "axis": "none",
        "line_count": 0,
        "reference_lines": [],
    }
    if img_float is None or img_float.size == 0:
        return empty

    h, w = img_float.shape[:2]
    if min(h, w) < 32:
        return empty

    max_ang = float(np.clip(max_angle, 1.0, 15.0))
    scale = min(1.0, 1000.0 / float(max(h, w)))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(np.clip(img_float, 0.0, 1.0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    gray = np.clip((0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]) * 255.0, 0, 255).astype(
        np.uint8
    )

    horiz, vert = _extract_candidate_segments(gray, max_angle=max_ang)
    min_dim = float(min(sw, sh))

    h_mode = _find_consensus_mode(horiz, max_ang) if axis_mode in ("auto", "horizontal") else _find_consensus_mode([], max_ang)
    v_mode = _find_consensus_mode(vert, max_ang) if axis_mode in ("auto", "vertical") else _find_consensus_mode([], max_ang)

    def _calc_conf(mode: dict, dim: float) -> float:
        if mode["inlier_count"] == 0:
            return 0.0
        ratio_factor = mode["inlier_ratio"]
        prom = mode.get("prominence", 0.0)
        # Reject flat/noisy orientation distributions (random textures, foliage, noise)
        if ratio_factor < 0.26 or prom < 2.2:
            return 0.0
        len_factor = min(1.0, mode["total_len"] / (dim * 1.15))
        cnt_factor = min(1.0, mode["inlier_count"] / 6.0)
        prom_factor = min(1.0, (prom - 1.5) / 6.0)
        # Accept even 1-2 very long crisp horizon spans (e.g. clean sea/sky line)
        if mode["inlier_count"] <= 2 and mode["total_len"] >= dim * 0.65 and ratio_factor >= 0.55:
            return float(np.clip(0.55 + 0.30 * ratio_factor, 0.0, 0.92))
        return float(np.clip(0.38 * ratio_factor + 0.28 * len_factor + 0.14 * cnt_factor + 0.20 * prom_factor, 0.0, 0.98))

    h_conf = _calc_conf(h_mode, min_dim)
    v_conf = _calc_conf(v_mode, min_dim)

    # Always inspect left/right vertical perspective convergence (architectural keystoning)
    v_persp = _vertical_perspective_balanced_angle(vert, max_ang) if axis_mode in ("auto", "vertical") else None
    if v_persp is not None:
        v_eff_angle, v_eff_conf, v_eff_inliers = v_persp
    else:
        v_eff_angle, v_eff_conf, v_eff_inliers = v_mode["angle"], v_conf, v_mode["inliers"]

    chosen_angle = 0.0
    chosen_conf = 0.0
    chosen_axis = "none"
    chosen_inliers: list[dict] = []

    if axis_mode == "horizontal":
        if h_conf >= 0.38:
            chosen_angle, chosen_conf, chosen_axis, chosen_inliers = h_mode["angle"], h_conf, "horizontal", h_mode["inliers"]
    elif axis_mode == "vertical":
        if v_eff_conf >= 0.38:
            chosen_angle, chosen_conf, chosen_axis, chosen_inliers = v_eff_angle, v_eff_conf, "vertical", v_eff_inliers
    else:
        # Auto mode: combine H & V when both agree, otherwise pick the more reliable structural axis
        if h_conf >= 0.38 and v_eff_conf >= 0.38 and abs(h_mode["angle"] - v_eff_angle) <= 1.25:
            wh = h_mode["score"] * (0.5 + h_conf)
            wv = max(v_mode["score"], 1.0) * (0.5 + v_eff_conf)
            chosen_angle = (h_mode["angle"] * wh + v_eff_angle * wv) / (wh + wv + 1e-6)
            chosen_conf = min(0.99, max(h_conf, v_eff_conf) + 0.14)
            chosen_axis = "both"
            chosen_inliers = (h_mode["inliers"][:5] + v_eff_inliers[:5])
        elif h_conf >= 0.38 and h_conf >= v_eff_conf * 0.92:
            chosen_angle, chosen_conf, chosen_axis, chosen_inliers = h_mode["angle"], h_conf, "horizontal", h_mode["inliers"]
        elif v_eff_conf >= 0.42:
            chosen_angle, chosen_conf, chosen_axis, chosen_inliers = v_eff_angle, v_eff_conf, "vertical", v_eff_inliers

    if chosen_axis == "none" or abs(chosen_angle) > max_ang:
        return empty

    # Deadzone to prevent unnecessary micro-rotations on already level photos
    final_angle = 0.0 if abs(chosen_angle) < 0.15 else round(float(chosen_angle), 2)
    ref_lines = [it["seg_norm"] for it in chosen_inliers[:8]]

    return {
        "angle": final_angle,
        "confidence": round(float(chosen_conf), 2),
        "axis": chosen_axis,
        "line_count": len(chosen_inliers),
        "reference_lines": ref_lines,
    }


def detect_horizon_angle(
    img_float: np.ndarray,
    max_angle: float = 12.0,
    axis_mode: str = "auto",
) -> float:
    """
    Estimates a precision counter-clockwise straightening angle (in degrees) from
    sub-pixel LSD + adaptive Hough horizontal/vertical line consensus.
    Returns 0.0 when the image is already level or no confident structural consensus exists.
    """
    info = detect_straighten_angle_detailed(img_float, max_angle=max_angle, axis_mode=axis_mode)
    return float(info["angle"])
