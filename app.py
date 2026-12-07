import os
import uuid
import cv2
import numpy as np
import webbrowser

from threading import Timer
from flask import (
    Flask, render_template, request, jsonify, send_from_directory
)
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

from scanner_engine import (
    SHADE_OPTIONS,
    VALID_COLOR_MODES,
    resize_image,
    order_points,
    detect_document_geometry,
    find_document_corners,
    four_point_transform,
    dewarp_document,
    scan_and_straighten,
    preprocess_document,
    apply_color_mode,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
COLOR_MODES = VALID_COLOR_MODES


# -------------------- BASIC IMAGE HELPERS --------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def read_image(path):
    image = cv2.imread(path)

    if image is None:
        raise ValueError("The image could not be opened.")

    return image


def save_output(image, prefix="scan"):
    filename = f"{prefix}_{uuid.uuid4().hex[:10]}.png"
    path = os.path.join(OUTPUT_FOLDER, filename)

    success = cv2.imwrite(path, image)

    if not success:
        raise ValueError("Could not save the processed image.")

    return filename


def get_source_image(filename, source="uploads"):
    filename = os.path.basename(filename)

    if source not in {"uploads", "outputs"}:
        raise ValueError("Invalid image source.")

    folder = UPLOAD_FOLDER if source == "uploads" else OUTPUT_FOLDER
    path = os.path.join(folder, filename)

    if not os.path.isfile(path):
        raise FileNotFoundError("The selected image was not found.")

    return read_image(path)


# -------------------- PAGE ROUTES --------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/workspace")
def workspace():
    filename = request.args.get("filename", "")

    if not filename:
        return "No image was selected. Please return to the homepage.", 400

    filename = os.path.basename(filename)
    image_path = os.path.join(UPLOAD_FOLDER, filename)

    if not os.path.isfile(image_path):
        return "The selected image could not be found.", 404

    return render_template("workspace.html", filename=filename)


# -------------------- UPLOAD ROUTE --------------------

@app.route("/upload", methods=["POST"])
def upload():
    if "document" not in request.files:
        return jsonify({"error": "No image was selected."}), 400

    file = request.files["document"]

    if file.filename == "":
        return jsonify({"error": "No image was selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Please upload a JPG, JPEG, PNG or WEBP image."}), 400

    extension = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    filename = f"document_{uuid.uuid4().hex[:12]}.{extension}"
    path = os.path.join(UPLOAD_FOLDER, filename)

    file.save(path)

    try:
        image = read_image(path)
    except ValueError as error:
        if os.path.exists(path):
            os.remove(path)

        return jsonify({"error": str(error)}), 400

    height, width = image.shape[:2]

    return jsonify({
        "success": True,
        "filename": filename,
        "width": width,
        "height": height,
        "message": "Image uploaded successfully."
    })


# -------------------- PREPROCESS ROUTE --------------------

@app.route("/preprocess", methods=["POST"])
def preprocess():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "uploads")
        )

        result = preprocess_document(image)
        output_filename = save_output(result, "preprocessed")

        return jsonify({
            "success": True,
            "output_filename": output_filename,
            "processed_url": f"/outputs/{output_filename}",
            "message": "Image denoised and lighting balanced."
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- EDGE DETECTION ROUTE --------------------

@app.route("/detect-edges", methods=["POST"])
def detect_edges():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "uploads")
        )

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, close_k)
        blurred = cv2.GaussianBlur(closed, (5, 5), 0)
        median = float(np.median(blurred))
        lower = int(max(20, 0.66 * median))
        upper = int(min(255, max(lower + 30, 1.33 * median)))
        edges = cv2.Canny(blurred, lower, upper)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

        contours, _ = cv2.findContours(
            edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        contour_image = image.copy()
        cv2.drawContours(
            contour_image, contours, -1, (0, 255, 0), 2
        )

        edge_filename = save_output(
            cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), "edges"
        )
        contour_filename = save_output(contour_image, "contours")

        return jsonify({
            "success": True,
            "edge_url": f"/outputs/{edge_filename}",
            "contour_url": f"/outputs/{contour_filename}",
            "edge_filename": edge_filename,
            "contour_filename": contour_filename,
            "edge_count": len(contours)
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- DOCUMENT CORNER DETECTION --------------------

@app.route("/detect-document", methods=["POST"])
def detect_document():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "uploads")
        )

        geom = detect_document_geometry(image)
        corners = geom["corners"]
        h, w = image.shape[:2]

        preview = image.copy()
        points = corners.astype(np.int32)
        thickness = max(3, int(round(min(h, w) / 180)))
        radius = max(7, int(round(min(h, w) / 90)))
        cv2.polylines(
            preview, [points], True, (0, 220, 110), thickness
        )
        for point in points:
            cv2.circle(
                preview, tuple(point), radius, (80, 60, 240), -1
            )

        output_filename = save_output(preview, "corners")

        message = (
            "Document corners detected. Drag any corner to refine or click Scan Selected Corners."
            if geom["detected"]
            else "Full-frame page detected. Adjust corners if needed or click Scan & Straighten."
        )

        return jsonify({
            "success": True,
            "corner_url": f"/outputs/{output_filename}",
            "output_filename": output_filename,
            "corners": corners.tolist(),
            "corners_detected": geom["detected"],
            "is_full_frame": geom["is_full_frame"],
            "image_width": w,
            "image_height": h,
            "message": message
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- AUTOMATIC SCANNING --------------------

@app.route("/scan-document", methods=["POST"])
def scan_document():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "uploads")
        )

        custom_corners = data.get("corners")
        if custom_corners is not None:
            if not isinstance(custom_corners, list) or len(custom_corners) != 4:
                return jsonify({"error": "Exactly 4 corner points are required."}), 400
            custom_corners = order_points(custom_corners)

        apply_dewarp = bool(data.get("dewarp", True))

        scanned, scan_info = scan_and_straighten(
            image,
            corners=custom_corners,
            apply_dewarp=apply_dewarp,
        )
        output_filename = save_output(scanned, "scanned")
        height, width = scanned.shape[:2]

        details = []
        if custom_corners is not None:
            details.append("Perspective rectified from selected corners")
        elif scan_info["corners_detected"]:
            details.append("Page boundaries detected and straightened")
        else:
            details.append("Full-frame document aligned")

        dw = scan_info["dewarp_info"]
        if dw.get("curved_border_applied"):
            details.append("curved edges flattened")
        if dw.get("line_dewarped"):
            details.append("curved text lines dewarped")
        if abs(dw.get("skew_angle", 0.0)) >= 0.35:
            details.append(f"skew corrected ({dw['skew_angle']}°)")

        message = "; ".join(details) + "."

        return jsonify({
            "success": True,
            "scan_url": f"/outputs/{output_filename}",
            "output_filename": output_filename,
            "width": width,
            "height": height,
            "corners": scan_info["corners"],
            "corners_detected": scan_info["corners_detected"],
            "is_full_frame": scan_info["is_full_frame"],
            "dewarped": scan_info["dewarped"],
            "dewarp_info": dw,
            "message": message
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- PAGE DEWARPING ROUTE --------------------

@app.route("/dewarp", methods=["POST"])
def dewarp():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "uploads")
        )

        auto_rectify = bool(data.get("auto_rectify", True))
        dewarped, info = dewarp_document(image, auto_rectify=auto_rectify)
        output_filename = save_output(dewarped, "dewarped")
        height, width = dewarped.shape[:2]

        fixes = []
        if info["curved_border_applied"]:
            fixes.append("curved page borders flattened")
        if info["line_dewarped"]:
            fixes.append("curved text lines straightened")
        if abs(info["skew_angle"]) >= 0.35:
            fixes.append(f"tilt corrected ({info['skew_angle']}°)")

        if fixes:
            message = "Page dewarped: " + ", ".join(fixes) + "."
        else:
            message = "Page checked — text lines and borders are already straight."

        return jsonify({
            "success": True,
            "image_url": f"/outputs/{output_filename}",
            "output_filename": output_filename,
            "width": width,
            "height": height,
            "dewarp_info": info,
            "message": message
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- COLOUR / 5 SHADES ROUTE --------------------

@app.route("/color-mode", methods=["POST"])
def color_mode():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "outputs")
        )

        mode = data.get("mode", "original")
        intensity = data.get("intensity", 3)
        result = apply_color_mode(image, mode, intensity=intensity)

        output_filename = save_output(result, mode)
        shade_label = SHADE_OPTIONS.get(mode, {}).get("name", mode)

        return jsonify({
            "success": True,
            "image_url": f"/outputs/{output_filename}",
            "output_filename": output_filename,
            "mode": mode,
            "intensity": int(max(1, min(5, int(intensity)))),
            "message": f"Applied {shade_label} shade (Depth {int(max(1, min(5, int(intensity))))}/5)."
            if mode != "original"
            else "Restored original unshaded document."
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- BRIGHTNESS AND CONTRAST --------------------

@app.route("/enhance", methods=["POST"])
def enhance():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "outputs")
        )

        brightness = float(data.get("brightness", 0))
        contrast = float(data.get("contrast", 1))

        brightness = max(-100, min(100, brightness))
        contrast = max(0.5, min(2.0, contrast))

        result = cv2.convertScaleAbs(
            image, alpha=contrast, beta=brightness
        )

        output_filename = save_output(result, "enhanced")

        return jsonify({
            "success": True,
            "image_url": f"/outputs/{output_filename}",
            "output_filename": output_filename,
            "message": "Image enhanced successfully."
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- ROTATE ROUTE --------------------

@app.route("/rotate", methods=["POST"])
def rotate():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "outputs")
        )

        direction = data.get("direction", "clockwise")

        if direction == "clockwise":
            result = cv2.rotate(
                image, cv2.ROTATE_90_CLOCKWISE
            )
        elif direction == "anticlockwise":
            result = cv2.rotate(
                image, cv2.ROTATE_90_COUNTERCLOCKWISE
            )
        else:
            return jsonify({"error": "Invalid rotation direction."}), 400

        output_filename = save_output(result, "rotated")

        return jsonify({
            "success": True,
            "output_filename": output_filename,
            "image_url": f"/outputs/{output_filename}",
            "message": "Document rotated successfully."
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- MANUAL CROP ROUTE --------------------

@app.route("/manual-crop", methods=["POST"])
def manual_crop():
    data = request.get_json(silent=True) or {}

    try:
        image = get_source_image(
            data.get("filename", ""),
            data.get("source", "outputs")
        )

        x = int(data.get("x", 0))
        y = int(data.get("y", 0))
        width = int(data.get("width", 0))
        height = int(data.get("height", 0))

        image_height, image_width = image.shape[:2]

        if (
            x < 0 or y < 0
            or width <= 0 or height <= 0
            or x + width > image_width
            or y + height > image_height
        ):
            return jsonify({"error": "Invalid crop area."}), 400

        cropped = image[y:y + height, x:x + width]

        if cropped.size == 0:
            return jsonify({"error": "The selected crop area is empty."}), 400

        output_filename = save_output(cropped, "cropped")

        return jsonify({
            "success": True,
            "output_filename": output_filename,
            "image_url": f"/outputs/{output_filename}",
            "width": width,
            "height": height,
            "message": "Document cropped successfully."
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


# -------------------- IMAGE FILE ROUTES --------------------

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/outputs/<filename>")
def output_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


@app.route("/download/<filename>")
def download_file(filename):
    return send_from_directory(
        OUTPUT_FOLDER,
        filename,
        as_attachment=True,
        download_name="scanned_document.png"
    )


# -------------------- ERROR HANDLING --------------------

@app.errorhandler(RequestEntityTooLarge)
def file_too_large(error):
    return jsonify({
        "error": "The image is too large. Maximum file size is 16 MB."
    }), 413


# -------------------- RUN APPLICATION --------------------

if __name__ == "__main__":
    Timer(
        1,
        lambda: webbrowser.open("http://127.0.0.1:5000")
    ).start()

    app.run(debug=True)
