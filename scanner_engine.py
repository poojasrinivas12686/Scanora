import cv2
import numpy as np


SHADE_OPTIONS = {
    "original": {
        "name": "Original",
        "description": "Unfiltered document image without shade adjustment."
    },
    "magic_color": {
        "name": "Magic Color",
        "description": "Removes shadows, brightens paper, and keeps ink & colors vivid."
    },
    "grayscale": {
        "name": "Crisp Grayscale",
        "description": "Clean shadow-free grayscale shade with sharp readable text."
    },
    "black_white": {
        "name": "Pure Black & White",
        "description": "High-clarity adaptive black ink on pure white paper."
    },
    "sepia": {
        "name": "Warm Sepia",
        "description": "Warm archival paper tone that is gentle on the eyes."
    },
    "cool_contrast": {
        "name": "Cool High-Contrast",
        "description": "Cool daylight tint with boosted ink contrast for faint text."
    },
    # Legacy aliases preserved for compatibility
    "blue": {
        "name": "Blue Tint",
        "description": "Subtle cool blue tint."
    },
    "green": {
        "name": "Green Tint",
        "description": "Subtle green tint."
    }
}

VALID_COLOR_MODES = set(SHADE_OPTIONS.keys())


def resize_image(image, max_width=1200):
    height, width = image.shape[:2]
    if width > max_width:
        new_height = max(1, int(round(height * max_width / width)))
        interp = cv2.INTER_AREA
        return cv2.resize(image, (max_width, new_height), interpolation=interp)
    return image


def resize_max_dim(image, max_dim=900):
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > max_dim:
        scale = max_dim / float(longest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image


def order_points(points):
    """Order 4 points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.array(points, dtype="float32").reshape(4, 2)
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    # Sort clockwise in image coordinates (x right, y down)
    sorted_pts = pts[np.argsort(angles)]
    # Rotate cycle so top-left (smallest x + y) is first
    tl_idx = int(np.argmin(sorted_pts.sum(axis=1)))
    ordered = np.roll(sorted_pts, -tl_idx, axis=0)
    return ordered.astype("float32")


def _quad_is_valid(quad, img_w, img_h):
    ordered = order_points(quad)
    # Side lengths must be substantial
    sides = [
        np.linalg.norm(ordered[(i + 1) % 4] - ordered[i])
        for i in range(4)
    ]
    min_side = min(sides)
    if min_side < 0.10 * min(img_w, img_h):
        return False

    # Convexity check
    if not cv2.isContourConvex(ordered.astype(np.int32)):
        return False

    # Interior angle check (avoid needle-thin collapsed quads)
    for i in range(4):
        p0 = ordered[i]
        p_prev = ordered[(i - 1) % 4]
        p_next = ordered[(i + 1) % 4]
        v1 = p_prev - p0
        v2 = p_next - p0
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        cos_a = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_a))
        if angle_deg < 30.0 or angle_deg > 150.0:
            return False

    return True


def _edge_gradient_score(quad, grad_mag):
    """Measure how strongly the 4 sides of quad align with image gradients."""
    ordered = order_points(quad)
    h, w = grad_mag.shape[:2]
    scores = []
    for i in range(4):
        p1 = ordered[i]
        p2 = ordered[(i + 1) % 4]
        samples = 24
        xs = np.clip(np.round(np.linspace(p1[0], p2[0], samples)).astype(int), 0, w - 1)
        ys = np.clip(np.round(np.linspace(p1[1], p2[1], samples)).astype(int), 0, h - 1)
        # Sample 3x3 max around each point to tolerate slight approximation offset
        side_vals = []
        for x, y in zip(xs, ys):
            x0, x1 = max(0, x - 2), min(w, x + 3)
            y0, y1 = max(0, y - 2), min(h, y + 3)
            side_vals.append(float(grad_mag[y0:y1, x0:x1].max()))
        scores.append(np.percentile(side_vals, 50))
    return float(np.mean(scores))


def _auto_canny(gray, sigma=0.33):
    median = float(np.median(gray))
    lower = int(max(15, (1.0 - sigma) * median))
    upper = int(min(255, max(lower + 30, (1.0 + sigma) * median)))
    return cv2.Canny(gray, lower, upper)


def _generate_candidate_maps(resized):
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    l_chan = lab[:, :, 0]
    s_chan = hsv[:, :, 1]

    # Morphological closing removes text/table lines inside white documents
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    morph_gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, close_kernel)
    smooth_gray = cv2.GaussianBlur(morph_gray, (5, 5), 0)

    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    morph_bi = cv2.morphologyEx(bilateral, cv2.MORPH_CLOSE, close_kernel)

    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    maps = []

    # 1. Auto-Canny + multi-threshold Canny on text-suppressed grayscale
    for base in (smooth_gray, morph_bi):
        for edges in (
            _auto_canny(base, 0.33),
            cv2.Canny(base, 40, 140),
            cv2.Canny(base, 75, 200),
        ):
            closed = cv2.morphologyEx(
                cv2.dilate(edges, dilate_kernel, iterations=1),
                cv2.MORPH_CLOSE,
                edge_kernel,
            )
            maps.append(("edge", closed))

    # 2. LAB Lightness Otsu & low-saturation bright paper mask
    l_closed = cv2.morphologyEx(l_chan, cv2.MORPH_CLOSE, close_kernel)
    _, otsu_l = cv2.threshold(l_closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_l = cv2.morphologyEx(otsu_l, cv2.MORPH_CLOSE, close_kernel)
    otsu_l = cv2.morphologyEx(otsu_l, cv2.MORPH_OPEN, edge_kernel)
    maps.append(("mask", otsu_l))

    # Paper-score map: bright L, low saturation S
    paper_score = np.clip(
        l_closed.astype(np.float32) - 0.55 * s_chan.astype(np.float32), 0, 255
    ).astype(np.uint8)
    _, otsu_paper = cv2.threshold(paper_score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_paper = cv2.morphologyEx(otsu_paper, cv2.MORPH_CLOSE, close_kernel)
    maps.append(("mask", otsu_paper))

    # 3. Adaptive threshold mask on smoothed gray
    adap = cv2.adaptiveThreshold(
        smooth_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    adap = cv2.morphologyEx(adap, cv2.MORPH_CLOSE, close_kernel)
    maps.append(("mask", adap))

    return smooth_gray, maps


def detect_document_geometry(image):
    """
    Detect document boundary corners and optional curved contour.

    Returns a dict:
        corners: np.ndarray (4, 2) float32 in original image coordinates
        contour: np.ndarray (N, 2) float32 or None (curved perimeter if detected)
        detected: bool (True if an inner page boundary was clearly found)
        is_full_frame: bool (True if image already fills the frame)
    """
    orig_h, orig_w = image.shape[:2]
    resized = resize_max_dim(image, 900)
    res_h, res_w = resized.shape[:2]
    scale_x = orig_w / float(res_w)
    scale_y = orig_h / float(res_h)
    img_area = float(res_w * res_h)

    smooth_gray, maps = _generate_candidate_maps(resized)

    gx = cv2.Sobel(smooth_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    max_grad = float(grad_mag.max()) or 1.0
    grad_norm = grad_mag / max_grad

    best_score = -1.0
    best_quad = None
    best_contour = None

    for map_type, binary in maps:
        mode = cv2.RETR_EXTERNAL if map_type == "mask" else cv2.RETR_LIST
        contours, _ = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_NONE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 0.14 * img_area or area > 0.985 * img_area:
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            if hull_area < 0.14 * img_area or hull_area > 0.985 * img_area:
                continue

            rect = cv2.minAreaRect(hull)
            rect_area = float(rect[1][0] * rect[1][1])
            if rect_area <= 1.0:
                continue
            rectangularity = min(1.0, hull_area / rect_area)

            # Skip candidates that hug nearly the entire border with no clear margin
            x, y, bw, bh = cv2.boundingRect(hull)
            border_touches = sum([
                x <= 2,
                y <= 2,
                x + bw >= res_w - 3,
                y + bh >= res_h - 3,
            ])
            if border_touches >= 4 and area > 0.92 * img_area:
                continue

            found_quad = None
            for base_c in (contour, hull):
                peri = cv2.arcLength(base_c, True)
                for eps in (0.015, 0.02, 0.03, 0.04, 0.055):
                    approx = cv2.approxPolyDP(base_c, eps * peri, True)
                    if len(approx) == 4:
                        candidate = approx.reshape(4, 2).astype("float32")
                        if _quad_is_valid(candidate, res_w, res_h):
                            found_quad = candidate
                            break
                if found_quad is not None:
                    break

            # Fallback for rounded/curved pages with >4 vertices but strong rectangularity
            if found_quad is None and rectangularity > 0.80 and area > 0.20 * img_area:
                box = cv2.boxPoints(rect).astype("float32")
                # Clamp to image bounds
                box[:, 0] = np.clip(box[:, 0], 0, res_w - 1)
                box[:, 1] = np.clip(box[:, 1], 0, res_h - 1)
                if _quad_is_valid(box, res_w, res_h):
                    found_quad = box

            if found_quad is None:
                continue

            area_ratio = hull_area / img_area
            edge_score = _edge_gradient_score(found_quad, grad_norm)

            # Reject weak false rectangles with minimal boundary gradient
            if edge_score < 0.08 and map_type == "edge":
                continue

            score = (
                2.2 * edge_score
                + 1.3 * min(area_ratio, 0.88)
                + 0.9 * rectangularity
                - 0.15 * max(0, border_touches - 1)
            )

            if score > best_score:
                best_score = score
                best_quad = order_points(found_quad)
                best_contour = contour.reshape(-1, 2).astype("float32")

    if best_quad is not None and best_score > 0.75:
        corners_orig = best_quad.copy()
        corners_orig[:, 0] *= scale_x
        corners_orig[:, 1] *= scale_y
        corners_orig[:, 0] = np.clip(corners_orig[:, 0], 0, orig_w - 1)
        corners_orig[:, 1] = np.clip(corners_orig[:, 1], 0, orig_h - 1)

        contour_orig = None
        if best_contour is not None and len(best_contour) >= 8:
            contour_orig = best_contour.copy()
            contour_orig[:, 0] *= scale_x
            contour_orig[:, 1] *= scale_y

        return {
            "corners": order_points(corners_orig),
            "contour": contour_orig,
            "detected": True,
            "is_full_frame": False,
        }

    # Full-frame fallback (e.g., tightly cropped page or screenshot without desk border)
    full_corners = np.array([
        [0, 0],
        [orig_w - 1, 0],
        [orig_w - 1, orig_h - 1],
        [0, orig_h - 1],
    ], dtype="float32")
    return {
        "corners": full_corners,
        "contour": None,
        "detected": False,
        "is_full_frame": True,
    }


def find_document_corners(image):
    """Compatibility wrapper returning ordered 4 corners (or None if not detected)."""
    geom = detect_document_geometry(image)
    if geom["detected"]:
        return geom["corners"]
    return None


def _resample_curve(points, num_samples=120):
    """Resample an ordered polyline uniformly by arc length."""
    pts = np.asarray(points, dtype="float32")
    if len(pts) < 2:
        return np.repeat(pts[:1], num_samples, axis=0)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_len[-1]
    if total_len < 1e-3:
        return np.repeat(pts[:1], num_samples, axis=0)
    target = np.linspace(0.0, total_len, num_samples)
    xs = np.interp(target, cum_len, pts[:, 0])
    ys = np.interp(target, cum_len, pts[:, 1])
    res = np.stack([xs, ys], axis=1).astype("float32")
    # Smooth interior slightly to prevent contour staircase artifacts
    if num_samples >= 15:
        kernel = np.array([1, 2, 3, 2, 1], dtype="float32")
        kernel /= kernel.sum()
        pad_x = np.pad(res[:, 0], 2, mode="edge")
        pad_y = np.pad(res[:, 1], 2, mode="edge")
        sx = np.convolve(pad_x, kernel, mode="valid")
        sy = np.convolve(pad_y, kernel, mode="valid")
        sx[0], sx[-1] = res[0, 0], res[-1, 0]
        sy[0], sy[-1] = res[0, 1], res[-1, 1]
        res = np.stack([sx, sy], axis=1).astype("float32")
    return res


def _extract_four_boundary_chains(contour, corners):
    """Split a closed contour into Top, Right, Bottom, Left chains aligned to ordered corners."""
    pts = np.asarray(contour, dtype="float32").reshape(-1, 2)
    n = len(pts)
    if n < 8:
        return None

    tl, tr, br, bl = order_points(corners)
    # Find nearest contour indices for the 4 corners
    idxs = [int(np.argmin(np.linalg.norm(pts - c, axis=1))) for c in (tl, tr, br, bl)]
    if len(set(idxs)) < 4:
        return None

    # Verify cyclic order of indices around the closed contour
    fwd_sum = sum((idxs[(k + 1) % 4] - idxs[k]) % n for k in range(4))
    if fwd_sum != n:
        # Try reversing the contour
        pts = pts[::-1].copy()
        idxs = [n - 1 - i for i in idxs]
        fwd_sum = sum((idxs[(k + 1) % 4] - idxs[k]) % n for k in range(4))
        if fwd_sum != n:
            return None

    def slice_chain(start_idx, end_idx):
        if start_idx <= end_idx:
            return pts[start_idx:end_idx + 1]
        return np.vstack([pts[start_idx:], pts[:end_idx + 1]])

    top = slice_chain(idxs[0], idxs[1])
    right = slice_chain(idxs[1], idxs[2])
    bottom = slice_chain(idxs[2], idxs[3])[::-1]  # Reverse so BL -> BR (left to right)
    left = slice_chain(idxs[3], idxs[0])[::-1]    # Reverse so TL -> BL (top to bottom)

    if min(len(top), len(right), len(bottom), len(left)) < 2:
        return None

    return top, right, bottom, left


def _max_chord_deviation(chain):
    if len(chain) < 3:
        return 0.0
    p1 = chain[0]
    p2 = chain[-1]
    vec = p2 - p1
    length = np.linalg.norm(vec)
    if length < 1e-3:
        return 0.0
    unit = vec / length
    rel = chain - p1
    cross = np.abs(rel[:, 0] * unit[1] - rel[:, 1] * unit[0])
    return float(np.max(cross))


def coons_patch_rectify(image, contour, corners, out_w, out_h):
    """Dewarp a curved-edge document using Coons patch interpolation."""
    chains = _extract_four_boundary_chains(contour, corners)
    if chains is None:
        return None

    top, right, bottom, left = chains
    max_dev = max(
        _max_chord_deviation(top),
        _max_chord_deviation(bottom),
        _max_chord_deviation(left),
        _max_chord_deviation(right),
    )

    # Only use Coons patch when borders are genuinely curved (not flat straight lines)
    if max_dev < max(4.0, 0.008 * min(out_w, out_h)) or max_dev > 0.25 * max(out_w, out_h):
        return None

    tl, tr, br, bl = order_points(corners)

    top_s = _resample_curve(top, out_w)       # shape (out_w, 2)
    bottom_s = _resample_curve(bottom, out_w) # shape (out_w, 2)
    left_s = _resample_curve(left, out_h)     # shape (out_h, 2)
    right_s = _resample_curve(right, out_h)   # shape (out_h, 2)

    u = np.linspace(0.0, 1.0, out_w, dtype="float32")[None, :, None]  # (1, W, 1)
    v = np.linspace(0.0, 1.0, out_h, dtype="float32")[:, None, None]  # (H, 1, 1)

    # Bilinear blend of top/bottom and left/right minus corner bilinear term
    tb = (1.0 - v) * top_s[None, :, :] + v * bottom_s[None, :, :]
    lr = (1.0 - u) * left_s[:, None, :] + u * right_s[:, None, :]
    corners_term = (
        (1.0 - u) * (1.0 - v) * tl[None, None, :]
        + u * (1.0 - v) * tr[None, None, :]
        + (1.0 - u) * v * bl[None, None, :]
        + u * v * br[None, None, :]
    )

    grid = tb + lr - corners_term
    map_x = grid[:, :, 0].astype("float32")
    map_y = grid[:, :, 1].astype("float32")

    return cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rectify_document(image, points, contour=None):
    """Rectify document region (using Coons patch if edges are curved, else perspective transform).
    Returns (rectified_image, curved_border_applied: bool).
    """
    rect = order_points(points)
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(round(width_a)), int(round(width_b)))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(round(height_a)), int(round(height_b)))

    if max_width < 20 or max_height < 20:
        raise ValueError("The detected document area is too small.")

    if contour is not None:
        coons_result = coons_patch_rectify(image, contour, rect, max_width, max_height)
        if coons_result is not None:
            return coons_result, True

    destination = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, destination)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, False


def four_point_transform(image, points, contour=None):
    """Compatibility wrapper returning rectified document image."""
    warped, _ = rectify_document(image, points, contour=contour)
    return warped


# -------------------- TEXT SKEW & CURVED LINE DEWARPING --------------------

def _estimate_skew_angle(image):
    """Estimate global tilt angle (in degrees, [-18, +18]) using projection profile variance."""
    small = resize_max_dim(image, 700)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Combine adaptive ink mask and vertical edge intensity (text lines create strong horizontal bands)
    adap = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sobel_norm = np.clip(sobel_y / (sobel_y.max() + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    signal = cv2.addWeighted(adap, 0.65, sobel_norm, 0.35, 0)

    h, w = signal.shape[:2]
    center = (w / 2.0, h / 2.0)

    def score_angle(angle):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(signal, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        # Ignore outer 5% border
        my, mx = max(2, int(0.05 * h)), max(2, int(0.05 * w))
        crop = rot[my:h - my, mx:w - mx]
        row_sums = crop.sum(axis=1, dtype=np.float64)
        return float(np.var(row_sums))

    zero_score = score_angle(0.0)
    if zero_score < 1e-3:
        return 0.0

    best_angle = 0.0
    best_score = zero_score

    for angle in np.arange(-18.0, 18.5, 1.0):
        s = score_angle(float(angle))
        if s > best_score:
            best_score = s
            best_angle = float(angle)

    # Fine search around best coarse angle
    for angle in np.arange(best_angle - 1.2, best_angle + 1.25, 0.15):
        s = score_angle(float(angle))
        if s > best_score:
            best_score = s
            best_angle = float(angle)

    # Require meaningful improvement over 0 deg to avoid spurious tiny rotations
    if abs(best_angle) < 0.35 or best_score < 1.035 * zero_score:
        return 0.0

    return round(best_angle, 2)


def _rotate_keep_bounds(image, angle):
    """Rotate image by angle (degrees) while expanding canvas slightly if needed and filling edges cleanly."""
    if abs(angle) < 0.25:
        return image.copy()

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Estimate dominant paper color from border medians for natural fill
    border_pixels = np.vstack([
        image[0, :, :],
        image[-1, :, :],
        image[:, 0, :],
        image[:, -1, :],
    ])
    fill_color = tuple(int(c) for c in np.median(border_pixels, axis=0))

    return cv2.warpAffine(
        image,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_color,
    )


def _dewarp_curved_text_lines(image):
    """
    Detect curved horizontal text baselines and flatten them smoothly using
    a regularized 2D bivariate displacement field + cv2.remap.
    Returns (dewarped_image, applied: bool, max_shift_px: float).
    """
    orig_h, orig_w = image.shape[:2]
    proxy = resize_max_dim(image, 1000)
    ph, pw = proxy.shape[:2]
    scale_x = orig_w / float(pw)
    scale_y = orig_h / float(ph)

    gray = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)
    # Detect dark ink on light paper
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    # Clean tiny dots
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Connect characters along horizontal text lines
    connect_w = max(15, int(round(pw * 0.03)))
    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (connect_w, 3))
    lines_mask = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, connect_kernel)

    contours, _ = cv2.findContours(lines_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    sample_x = []
    sample_y = []
    sample_dy = []
    valid_lines = 0

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 0.14 * pw or bh < 4 or bh > 0.16 * ph:
            continue
        if bw / float(bh) < 2.5:
            continue

        # Restrict ROI strictly to this single contour so adjacent lines in the bbox don't mix
        contour_mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour - np.array([[[x, y]]])], -1, 255, -1)
        roi = cv2.bitwise_and(ink[y:y + bh, x:x + bw], contour_mask)
        nbins = 28
        bin_w = bw / float(nbins)
        xs_line = []
        ys_line = []

        for b in range(nbins):
            bx0 = int(round(b * bin_w))
            bx1 = int(round((b + 1) * bin_w))
            if bx1 <= bx0:
                continue
            slice_ink = roi[:, bx0:bx1]
            ys_idx = np.where(slice_ink > 0)[0]
            if len(ys_idx) >= 2:
                xs_line.append(x + 0.5 * (bx0 + bx1))
                ys_line.append(y + float(np.median(ys_idx)))

        if len(xs_line) < 9:
            continue

        xs_arr = np.array(xs_line, dtype=np.float64)
        ys_arr = np.array(ys_line, dtype=np.float64)
        span_ratio = (xs_arr.max() - xs_arr.min()) / float(bw)
        if span_ratio < 0.55:
            continue

        # Fit quadratic/cubic baseline AND linear trend to isolate true curvature from rigid tilt
        deg = 3 if len(xs_arr) >= 14 else 2
        x_centered = (xs_arr - pw * 0.5) / (pw * 0.5)
        coeffs = np.polyfit(x_centered, ys_arr, deg)
        y_fit = np.polyval(coeffs, x_centered)
        mad = float(np.median(np.abs(ys_arr - y_fit)))
        if mad > 4.5:
            continue

        lin_coeffs = np.polyfit(x_centered, y_fit, 1)
        y_linear = np.polyval(lin_coeffs, x_centered)
        dy = y_fit - y_linear
        if np.max(np.abs(dy)) > 0.12 * ph:
            continue

        y_ref = float(np.median(y_fit))
        valid_lines += 1
        for xv, yv, dyv in zip(xs_arr, y_fit, dy):
            sample_x.append((xv / pw) * 2.0 - 1.0)
            sample_y.append((y_ref / ph) * 2.0 - 1.0)
            sample_dy.append(dyv * scale_y)

    if valid_lines < 3 or len(sample_x) < 30:
        return image.copy(), False, 0.0

    dy_arr = np.array(sample_dy, dtype=np.float64)
    if float(np.percentile(np.abs(dy_arr), 95)) < 2.0:
        return image.copy(), False, 0.0

    sx = np.array(sample_x, dtype=np.float64)
    sy = np.array(sample_y, dtype=np.float64)

    # Bivariate polynomial basis: x^i * y^j for i in 0..3, j in 0..2
    def build_design(xv, yv):
        cols = []
        penalties = []
        for i in range(4):
            for j in range(3):
                if i + j > 4:
                    continue
                cols.append((xv ** i) * (yv ** j))
                # Gentle Tikhonov penalty on higher-order terms for stable extrapolation
                penalties.append(0.01 + 0.08 * (i ** 2 + j ** 2))
        return np.column_stack(cols), np.array(penalties, dtype=np.float64)

    A, reg = build_design(sx, sy)
    lhs = A.T @ A + np.diag(reg)
    rhs = A.T @ dy_arr
    weights = np.linalg.solve(lhs, rhs)

    # Evaluate smoothly on full-res coordinate grid (via coarse grid upsampled for speed)
    grid_h = min(orig_h, 400)
    grid_w = min(orig_w, 400)
    gx_1d = np.linspace(-1.0, 1.0, grid_w, dtype=np.float64)
    gy_1d = np.linspace(-1.0, 1.0, grid_h, dtype=np.float64)
    GX, GY = np.meshgrid(gx_1d, gy_1d)
    G_flat, _ = build_design(GX.ravel(), GY.ravel())
    dy_coarse = (G_flat @ weights).reshape(grid_h, grid_w).astype(np.float32)

    # Clamp displacement and verify monotonic vertical mapping (no image folding)
    max_allowed_shift = 0.14 * orig_h
    dy_coarse = np.clip(dy_coarse, -max_allowed_shift, max_allowed_shift)
    dy_full = cv2.resize(dy_coarse, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    max_shift = float(np.max(np.abs(dy_full)))
    if max_shift < 2.0:
        return image.copy(), False, 0.0

    map_x, map_y = np.meshgrid(
        np.arange(orig_w, dtype=np.float32),
        np.arange(orig_h, dtype=np.float32),
    )
    map_y_warped = map_y + dy_full

    # Ensure strictly increasing y along columns so lines never invert/fold
    col_diffs = np.diff(map_y_warped[::max(1, orig_h // 200), :], axis=0)
    if np.min(col_diffs) <= 0.2:
        return image.copy(), False, 0.0

    dewarped = cv2.remap(
        image,
        map_x,
        map_y_warped,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return dewarped, True, round(max_shift, 1)


def dewarp_document(image, corners=None, contour=None, auto_rectify=False):
    """
    Full document dewarping pipeline:
    1. Optional curved-boundary Coons patch / perspective rectification (if corners/contour provided or auto_rectify).
    2. Global text skew angle correction.
    3. Curved text-line baseline flattening.
    """
    working = image.copy()
    curved_border_applied = False

    if auto_rectify and corners is None:
        geom = detect_document_geometry(working)
        if geom["detected"]:
            corners = geom["corners"]
            contour = geom["contour"]

    if corners is not None:
        rect = order_points(corners)
        working, curved_border_applied = rectify_document(working, rect, contour=contour)

    working, line_dewarped, max_line_shift = _dewarp_curved_text_lines(working)

    skew_angle = _estimate_skew_angle(working)
    if skew_angle != 0.0:
        working = _rotate_keep_bounds(working, skew_angle)

    return working, {
        "curved_border_applied": curved_border_applied,
        "skew_angle": skew_angle,
        "line_dewarped": line_dewarped,
        "max_line_shift": max_line_shift,
    }


def scan_and_straighten(image, corners=None, apply_dewarp=True):
    """
    Scan document: locate page boundaries (unless custom corners supplied),
    rectify perspective/curved borders, and optionally run deskew + line dewarp.
    Gracefully handles full-frame documents/screenshots without failing.
    """
    contour = None
    corners_detected = False
    is_full_frame = False
    curved_border_applied = False

    if corners is not None:
        used_corners = order_points(corners)
        corners_detected = True
        working, curved_border_applied = rectify_document(image, used_corners)
    else:
        geom = detect_document_geometry(image)
        used_corners = geom["corners"]
        contour = geom["contour"]
        corners_detected = geom["detected"]
        is_full_frame = geom["is_full_frame"]

        if corners_detected:
            working, curved_border_applied = rectify_document(image, used_corners, contour=contour)
        else:
            # Already full-frame document: do not destructively crop; straighten instead
            working = image.copy()

    dewarp_info = {
        "curved_border_applied": curved_border_applied,
        "skew_angle": 0.0,
        "line_dewarped": False,
        "max_line_shift": 0.0,
    }

    if apply_dewarp:
        working, sub_info = dewarp_document(working)
        dewarp_info = {
            "curved_border_applied": curved_border_applied or sub_info["curved_border_applied"],
            "skew_angle": sub_info["skew_angle"],
            "line_dewarped": sub_info["line_dewarped"],
            "max_line_shift": sub_info["max_line_shift"],
        }

    return working, {
        "corners": used_corners.tolist(),
        "corners_detected": corners_detected,
        "is_full_frame": is_full_frame,
        "dewarped": bool(
            dewarp_info["skew_angle"] != 0.0
            or dewarp_info["line_dewarped"]
            or dewarp_info["curved_border_applied"]
        ),
        "dewarp_info": dewarp_info,
    }


def preprocess_document(image):
    """
    Prepare document image for clean scanning:
    gentle noise reduction + uneven illumination balancing while preserving crisp text.
    """
    denoised = cv2.bilateralFilter(image, 5, 40, 40)
    normalized = _normalize_illumination(denoised, strength=0.45)
    return normalized


# -------------------- SHADOW REMOVAL & 5 SHADE OPTIONS --------------------

def _normalize_illumination(image, strength=0.85):
    """Flatten uneven shadows/lighting in LAB space while keeping paper bright and ink sharp."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    h, w = l_chan.shape[:2]
    # Kernel proportional to image size so text vanishes into paper background estimate
    k = max(21, int(round(min(h, w) * 0.045)) | 1)
    k = min(k, 81)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(l_chan, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (k, k), 0).astype(np.float32)
    bg = np.maximum(bg, 32.0)

    # Divide foreground L by estimated background illumination
    l_norm = np.clip((l_chan.astype(np.float32) / bg) * 245.0, 0, 255)
    l_blend = np.clip(
        (1.0 - strength) * l_chan.astype(np.float32) + strength * l_norm, 0, 255
    ).astype(np.uint8)

    merged = cv2.merge([l_blend, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _unsharp_mask(image, amount=0.6, sigma=1.2):
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def apply_color_mode(image, mode, intensity=3):
    """
    Apply one of the 5 document shade options (plus 'original' or legacy aliases).
    intensity: integer 1..5 (1 = softest/lightest, 3 = balanced, 5 = deepest/strongest).
    """
    if mode not in VALID_COLOR_MODES:
        raise ValueError("Invalid shade option selected.")

    try:
        level = int(intensity)
    except (TypeError, ValueError):
        level = 3
    level = max(1, min(5, level))

    if mode == "original":
        return image.copy()

    # Map level 1..5 to [-1.0, +1.0] offset around balanced level 3
    delta = (level - 3) / 2.0

    # Shade 1: Magic Color (shadow-free white paper, vivid ink & colors)
    if mode == "magic_color":
        strength = 0.72 + 0.14 * delta  # 0.58 .. 0.86
        clean = _normalize_illumination(image, strength=strength)
        # Boost contrast & local clarity in LAB
        lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB)
        l_c, a_c, b_c = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8 + 0.5 * delta, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_c)
        l_mix = cv2.addWeighted(l_c, 0.55, l_eq, 0.45, 0)
        # Gentle white-point stretch
        alpha = 1.08 + 0.08 * delta
        beta = 4.0 - 4.0 * delta
        l_out = np.clip(l_mix.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(cv2.merge([l_out, a_c, b_c]), cv2.COLOR_LAB2BGR)
        return _unsharp_mask(result, amount=0.35 + 0.15 * delta)

    # Shade 2: Crisp Grayscale (illumination-normalized clean grayscale)
    if mode == "grayscale":
        clean = _normalize_illumination(image, strength=0.75 + 0.10 * delta)
        gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        # Contrast & tone adjustment according to shade level 1..5
        alpha = 1.12 + 0.14 * delta
        beta = 10.0 - 12.0 * delta
        shaded = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        shaded = _unsharp_mask(shaded, amount=0.30 + 0.10 * delta)
        return cv2.cvtColor(shaded, cv2.COLOR_GRAY2BGR)

    # Shade 3: Pure Black & White (adaptive local thresholding — immune to shadows)
    if mode == "black_white":
        clean = _normalize_illumination(image, strength=0.90)
        gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        # Smooth noise gently before thresholding
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        # Higher C -> lighter output (less black); Lower C -> darker/bolder ink
        c_val = int(round(12 - 3.5 * delta))  # 16 (lightest) down to 8 (deepest)
        block = max(21, (int(round(min(gray.shape[:2]) * 0.035)) | 1))
        block = min(block, 55)
        bw = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block,
            c_val,
        )
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    # Shade 4: Warm Sepia (clean background + warm archival paper shade)
    if mode == "sepia":
        clean = _normalize_illumination(image, strength=0.70)
        sepia_matrix = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ], dtype=np.float32)
        sepia = cv2.transform(clean.astype(np.float32), sepia_matrix)
        alpha = 1.0 + 0.10 * delta
        beta = 8.0 - 10.0 * delta
        sepia = np.clip(sepia * alpha + beta, 0, 255).astype(np.uint8)
        return _unsharp_mask(sepia, amount=0.25)

    # Shade 5: Cool High-Contrast (cool daylight paper tint + bold sharpened ink)
    if mode == "cool_contrast":
        clean = _normalize_illumination(image, strength=0.82)
        lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_c, a_c, b_c = cv2.split(lab)
        # Boost ink contrast cleanly
        alpha = 1.24 + 0.15 * delta
        beta = -18.0 - 10.0 * delta
        l_c = np.clip((l_c - 128.0) * alpha + 134.0 + beta * 0.3, 0, 255)
        # Shift subtly toward crisp cool daylight blue (-b in LAB)
        b_c = np.clip(b_c - (8.0 + 3.0 * delta), 0, 255)
        cool = cv2.cvtColor(cv2.merge([l_c, a_c, b_c]).astype(np.uint8), cv2.COLOR_LAB2BGR)
        return _unsharp_mask(cool, amount=0.55 + 0.15 * delta)

    # Legacy modes
    if mode == "blue":
        blue_layer = np.zeros_like(image)
        blue_layer[:, :, 0] = 45
        return cv2.addWeighted(image, 0.85, blue_layer, 0.15, 0)

    if mode == "green":
        green_layer = np.zeros_like(image)
        green_layer[:, :, 1] = 45
        return cv2.addWeighted(image, 0.85, green_layer, 0.15, 0)

    return image.copy()
