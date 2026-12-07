document.addEventListener("DOMContentLoaded", () => {
    const originalImage = document.getElementById("originalImage");
    const processedImage = document.getElementById("processedImage");
    const previewPlaceholder = document.getElementById("previewPlaceholder");
    const processedPreview = document.getElementById("processedPreview");
    const status = document.getElementById("workspaceStatus");

    const originalCard = document.getElementById("originalCard");
    const processedCard = document.getElementById("processedCard");
    const compareBtn = document.getElementById("compareBtn");
    const undoBtn = document.getElementById("undoBtn");
    const resetBtn = document.getElementById("resetBtn");
    const compareMessage = document.getElementById("compareMessage");

    const scanBtn = document.getElementById("scanBtn");
    const dewarpBtn = document.getElementById("dewarpBtn");
    const preprocessBtn = document.getElementById("preprocessBtn");
    const rotateLeftBtn = document.getElementById("rotateLeftBtn");
    const rotateRightBtn = document.getElementById("rotateRightBtn");
    const startCropBtn = document.getElementById("startCropBtn");
    const applyCropBtn = document.getElementById("applyCropBtn");
    const cancelCropBtn = document.getElementById("cancelCropBtn");
    const detectEdgesBtn = document.getElementById("detectEdgesBtn");
    const detectDocumentBtn = document.getElementById("detectDocumentBtn");
    const applyCornersBtn = document.getElementById("applyCornersBtn");
    const cancelCornersBtn = document.getElementById("cancelCornersBtn");

    const shadesGrid = document.getElementById("shadesGrid");
    const shadeCards = Array.from(document.querySelectorAll(".shade-card"));
    const resetShadeBtn = document.getElementById("resetShadeBtn");
    const intensityPills = Array.from(document.querySelectorAll(".intensity-pill"));

    const brightness = document.getElementById("brightness");
    const contrast = document.getElementById("contrast");
    const brightnessValue = document.getElementById("brightnessValue");
    const contrastValue = document.getElementById("contrastValue");
    const applyEnhanceBtn = document.getElementById("applyEnhanceBtn");

    const downloadBtn = document.getElementById("downloadBtn");
    const downloadMessage = document.getElementById("downloadMessage");

    const originalFilename = document.body.dataset.filename;
    const originalUrl = "/uploads/" + encodeURIComponent(originalFilename);

    // Clean pre-shade geometry source vs currently displayed output
    let geometryFilename = originalFilename;
    let geometrySource = "uploads";
    let geometryUrl = originalUrl;

    let currentFilename = originalFilename;
    let currentSource = "uploads";
    let currentUrl = originalUrl;

    let activeShade = "original";
    let activeIntensity = 3;
    let history = [];

    // Crop state
    let cropMode = false;
    let cropOverlay = null;
    let cropStart = null;
    let cropSelection = null;

    // Interactive 4-corner state
    let cornerMode = false;
    let cornerPoints = null; // [[x, y], ...] in natural image coordinates
    let cornerSvg = null;
    let cornerPolygon = null;
    let cornerHandles = [];
    let draggingCornerIndex = -1;

    let isComparing = false;
    let isBusy = false;

    // ---------------- STATUS & HELPERS ----------------

    function setStatus(message, isError = false) {
        status.textContent = message;
        status.style.color = isError ? "#c0395a" : "#65558f";
    }

    function snapshotState() {
        return {
            geometryFilename,
            geometrySource,
            geometryUrl,
            currentFilename,
            currentSource,
            currentUrl,
            activeShade,
            activeIntensity
        };
    }

    function pushHistory() {
        history.push(snapshotState());
        if (history.length > 25) {
            history.shift();
        }
        updateActionButtons();
    }

    function updateActionButtons() {
        const hasProcessed = currentSource === "outputs" && Boolean(currentFilename);
        downloadBtn.disabled = !hasProcessed;
        compareBtn.disabled = !hasProcessed;
        undoBtn.disabled = history.length === 0;
        resetBtn.disabled = !hasProcessed && geometrySource === "uploads" && activeShade === "original";

        if (hasProcessed) {
            downloadMessage.textContent = "Your processed image is ready to download.";
            compareMessage.textContent = "Compare the original and processed images side by side.";
        } else {
            downloadMessage.textContent = "Process your image before downloading.";
            compareMessage.textContent = "Process your image to enable comparison.";
        }
    }

    function updateShadeSelectionUI() {
        if (resetShadeBtn) {
            resetShadeBtn.classList.toggle("active", activeShade === "original");
        }
        shadeCards.forEach((card) => {
            card.classList.toggle("active", card.dataset.shade === activeShade);
        });
        intensityPills.forEach((pill) => {
            pill.classList.toggle("active", Number(pill.dataset.intensity) === activeIntensity);
        });
    }

    function showProcessedImage(url, filename, options = {}) {
        const {
            source = "outputs",
            updateGeometry = true
        } = options;

        const cacheBusted = url.includes("?") ? url : url + "?t=" + Date.now();
        processedImage.src = cacheBusted;
        processedImage.hidden = false;
        previewPlaceholder.hidden = true;

        currentFilename = filename;
        currentSource = source;
        currentUrl = url;

        if (updateGeometry) {
            geometryFilename = filename;
            geometrySource = source;
            geometryUrl = url;
        }

        exitCompareMode();
        updateActionButtons();
    }

    function resetToOriginalView() {
        exitCropMode();
        exitCornerMode();
        exitCompareMode();

        geometryFilename = originalFilename;
        geometrySource = "uploads";
        geometryUrl = originalUrl;

        currentFilename = originalFilename;
        currentSource = "uploads";
        currentUrl = originalUrl;

        activeShade = "original";
        activeIntensity = 3;
        history = [];

        processedImage.src = "";
        processedImage.hidden = true;
        previewPlaceholder.hidden = false;

        brightness.value = "0";
        contrast.value = "1";
        brightnessValue.textContent = "0";
        contrastValue.textContent = "1.0";

        updateShadeSelectionUI();
        updateActionButtons();
        setStatus("Reset to the original uploaded image.");
    }

    // ---------------- API REQUEST ----------------

    async function sendRequest(url, data) {
        const response = await fetch(url, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        let result;
        try {
            result = await response.json();
        } catch {
            throw new Error("The server returned an invalid response.");
        }

        if (!response.ok || !result.success) {
            throw new Error(result.error || "Something went wrong.");
        }

        return result;
    }

    async function applyShadeRequest(mode, intensity, recordHistory = true) {
        if (mode === "original") {
            if (recordHistory) {
                pushHistory();
            }
            activeShade = "original";
            updateShadeSelectionUI();

            if (geometrySource === "outputs") {
                showProcessedImage(geometryUrl, geometryFilename, {
                    source: geometrySource,
                    updateGeometry: false
                });
                setStatus("Restored unshaded processed document.");
            } else {
                processedImage.src = "";
                processedImage.hidden = true;
                previewPlaceholder.hidden = false;
                currentFilename = originalFilename;
                currentSource = "uploads";
                currentUrl = originalUrl;
                updateActionButtons();
                setStatus("Shade removed — showing original document.");
            }
            return true;
        }

        try {
            setStatus("Applying shade...");
            const result = await sendRequest("/color-mode", {
                filename: geometryFilename,
                source: geometrySource,
                mode,
                intensity
            });

            if (recordHistory) {
                pushHistory();
            }

            activeShade = mode;
            activeIntensity = intensity;
            updateShadeSelectionUI();

            showProcessedImage(result.image_url, result.output_filename, {
                source: "outputs",
                updateGeometry: false
            });

            setStatus(result.message || "Shade applied.");
            return true;
        } catch (error) {
            setStatus(error.message, true);
            return false;
        }
    }

    async function runGeometryAction(actionName, url, extraData = {}) {
        if (isBusy) return null;
        isBusy = true;

        try {
            setStatus(actionName + "...");

            const result = await sendRequest(url, {
                filename: geometryFilename,
                source: geometrySource,
                ...extraData
            });

            const filename = result.output_filename;
            const imageUrl =
                result.image_url ||
                result.scan_url ||
                result.processed_url;

            if (imageUrl && filename) {
                pushHistory();
                showProcessedImage(imageUrl, filename, {
                    source: "outputs",
                    updateGeometry: true
                });

                if (activeShade !== "original") {
                    const baseMessage = result.message || (actionName + " completed.");
                    await applyShadeRequest(activeShade, activeIntensity, false);
                    setStatus(baseMessage);
                } else {
                    setStatus(result.message || (actionName + " completed."));
                }
            } else {
                setStatus(result.message || (actionName + " completed."));
            }

            return result;
        } catch (error) {
            setStatus(error.message, true);
            return null;
        } finally {
            isBusy = false;
        }
    }

    // ---------------- COMPARE, UNDO, RESET ----------------

    function exitCompareMode() {
        isComparing = false;
        originalCard.classList.remove("compare-highlight");
        processedCard.classList.remove("compare-highlight");
        compareBtn.textContent = "⇄ Compare Original & Processed";
    }

    compareBtn.addEventListener("click", () => {
        if (processedImage.hidden || !processedImage.src) {
            setStatus("Process your image before comparing.", true);
            return;
        }

        isComparing = !isComparing;

        if (isComparing) {
            originalCard.classList.add("compare-highlight");
            processedCard.classList.add("compare-highlight");
            compareBtn.textContent = "✕ Exit Compare Mode";
            compareMessage.textContent =
                "Compare the original image on the left with the processed image on the right.";
            setStatus("Comparison mode is active.");
            document.getElementById("previewSection").scrollIntoView({
                behavior: "smooth",
                block: "center"
            });
        } else {
            exitCompareMode();
            compareMessage.textContent =
                "Comparison mode closed. Your images are still available.";
            setStatus("Comparison mode closed.");
        }
    });

    undoBtn.addEventListener("click", () => {
        if (history.length === 0) return;

        exitCropMode();
        exitCornerMode();

        const prev = history.pop();
        geometryFilename = prev.geometryFilename;
        geometrySource = prev.geometrySource;
        geometryUrl = prev.geometryUrl;
        currentFilename = prev.currentFilename;
        currentSource = prev.currentSource;
        currentUrl = prev.currentUrl;
        activeShade = prev.activeShade;
        activeIntensity = prev.activeIntensity;

        if (currentSource === "uploads" && activeShade === "original") {
            processedImage.src = "";
            processedImage.hidden = true;
            previewPlaceholder.hidden = false;
        } else {
            processedImage.src = currentUrl + "?t=" + Date.now();
            processedImage.hidden = false;
            previewPlaceholder.hidden = true;
        }

        exitCompareMode();
        updateShadeSelectionUI();
        updateActionButtons();
        setStatus("Reverted to previous step.");
    });

    resetBtn.addEventListener("click", resetToOriginalView);

    // ---------------- AUTOMATIC SCAN & DEWARP ----------------

    scanBtn.addEventListener("click", async () => {
        exitCropMode();
        exitCornerMode();
        await runGeometryAction("Scanning & dewarping document", "/scan-document", {
            dewarp: true
        });
    });

    dewarpBtn.addEventListener("click", async () => {
        exitCropMode();
        exitCornerMode();
        await runGeometryAction("Dewarping page", "/dewarp", {
            auto_rectify: geometrySource === "uploads"
        });
    });

    preprocessBtn.addEventListener("click", async () => {
        exitCropMode();
        exitCornerMode();
        await runGeometryAction("Preprocessing image", "/preprocess");
    });

    // ---------------- ROTATE ----------------

    async function rotateDocument(direction) {
        exitCropMode();
        exitCornerMode();
        await runGeometryAction("Rotating document", "/rotate", {
            direction
        });
    }

    rotateLeftBtn.addEventListener("click", () => rotateDocument("anticlockwise"));
    rotateRightBtn.addEventListener("click", () => rotateDocument("clockwise"));

    // ---------------- INTERACTIVE CORNER ADJUSTMENT ----------------

    function clearCornerOverlay() {
        if (cornerSvg) {
            cornerSvg.remove();
            cornerSvg = null;
            cornerPolygon = null;
        }
        cornerHandles.forEach((h) => h.remove());
        cornerHandles = [];
    }

    function renderCornerOverlay() {
        if (!cornerMode || !cornerPoints || !processedImage.naturalWidth) return;

        clearCornerOverlay();

        const imgW = processedImage.clientWidth;
        const imgH = processedImage.clientHeight;
        const offsetL = processedImage.offsetLeft;
        const offsetT = processedImage.offsetTop;
        const scaleX = imgW / processedImage.naturalWidth;
        const scaleY = imgH / processedImage.naturalHeight;

        const svgNS = "http://www.w3.org/2000/svg";
        cornerSvg = document.createElementNS(svgNS, "svg");
        cornerSvg.setAttribute("class", "corner-overlay-svg");
        cornerSvg.setAttribute("width", String(imgW));
        cornerSvg.setAttribute("height", String(imgH));
        cornerSvg.style.left = offsetL + "px";
        cornerSvg.style.top = offsetT + "px";

        cornerPolygon = document.createElementNS(svgNS, "polygon");
        cornerPolygon.setAttribute("class", "corner-polygon");
        cornerSvg.appendChild(cornerPolygon);
        processedPreview.appendChild(cornerSvg);

        const updatePositions = () => {
            const ptsStr = cornerPoints
                .map((p) => `${(p[0] * scaleX).toFixed(1)},${(p[1] * scaleY).toFixed(1)}`)
                .join(" ");
            cornerPolygon.setAttribute("points", ptsStr);

            cornerHandles.forEach((handle, idx) => {
                handle.style.left = (offsetL + cornerPoints[idx][0] * scaleX) + "px";
                handle.style.top = (offsetT + cornerPoints[idx][1] * scaleY) + "px";
            });
        };

        cornerPoints.forEach((_, idx) => {
            const handle = document.createElement("div");
            handle.className = "corner-handle";
            handle.title = "Drag to adjust corner";

            handle.addEventListener("pointerdown", (e) => {
                e.preventDefault();
                draggingCornerIndex = idx;
                handle.classList.add("dragging");
                handle.setPointerCapture(e.pointerId);
            });

            handle.addEventListener("pointermove", (e) => {
                if (draggingCornerIndex !== idx) return;
                const rect = processedImage.getBoundingClientRect();
                const xDisp = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
                const yDisp = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
                cornerPoints[idx] = [
                    xDisp / (rect.width / processedImage.naturalWidth),
                    yDisp / (rect.height / processedImage.naturalHeight)
                ];
                updatePositions();
            });

            const stopDrag = () => {
                if (draggingCornerIndex === idx) {
                    draggingCornerIndex = -1;
                    handle.classList.remove("dragging");
                }
            };
            handle.addEventListener("pointerup", stopDrag);
            handle.addEventListener("pointercancel", stopDrag);

            processedPreview.appendChild(handle);
            cornerHandles.push(handle);
        });

        updatePositions();
    }

    function exitCornerMode() {
        cornerMode = false;
        cornerPoints = null;
        draggingCornerIndex = -1;
        clearCornerOverlay();

        detectDocumentBtn.disabled = false;
        applyCornersBtn.hidden = true;
        cancelCornersBtn.hidden = true;
    }

    detectDocumentBtn.addEventListener("click", async () => {
        exitCropMode();
        if (isBusy) return;
        isBusy = true;

        try {
            setStatus("Detecting document corners...");

            const result = await sendRequest("/detect-document", {
                filename: geometryFilename,
                source: geometrySource
            });

            cornerMode = true;
            cornerPoints = result.corners;

            // Show the clean geometry image underneath the draggable corner overlay
            processedImage.src = geometryUrl + (geometryUrl.includes("?") ? "&" : "?") + "t=" + Date.now();
            processedImage.hidden = false;
            previewPlaceholder.hidden = true;

            const onImgReady = () => {
                if (cornerMode) {
                    renderCornerOverlay();
                }
            };
            if (processedImage.complete && processedImage.naturalWidth) {
                onImgReady();
            } else {
                processedImage.addEventListener("load", onImgReady, { once: true });
            }

            detectDocumentBtn.disabled = true;
            applyCornersBtn.hidden = false;
            cancelCornersBtn.hidden = false;
            setStatus(result.message || "Drag corners to adjust, then click Scan Selected Corners.");
        } catch (error) {
            setStatus(error.message, true);
        } finally {
            isBusy = false;
        }
    });

    applyCornersBtn.addEventListener("click", async () => {
        if (!cornerMode || !cornerPoints) return;
        const selected = cornerPoints.map((p) => [p[0], p[1]]);
        exitCornerMode();
        await runGeometryAction("Scanning selected corners", "/scan-document", {
            corners: selected,
            dewarp: true
        });
    });

    cancelCornersBtn.addEventListener("click", () => {
        exitCornerMode();
        if (currentSource === "uploads" && activeShade === "original") {
            processedImage.hidden = true;
            previewPlaceholder.hidden = false;
        } else {
            processedImage.src = currentUrl + "?t=" + Date.now();
        }
        setStatus("Corner adjustment cancelled.");
    });

    window.addEventListener("resize", () => {
        if (cornerMode) {
            renderCornerOverlay();
        }
    });

    // ---------------- CROP SELECTION ----------------

    function createCropOverlay() {
        if (cropOverlay) {
            cropOverlay.remove();
        }

        processedPreview.style.position = "relative";

        cropOverlay = document.createElement("div");
        cropOverlay.style.position = "absolute";
        cropOverlay.style.pointerEvents = "none";
        cropOverlay.style.border = "2px dashed #8b72c8";
        cropOverlay.style.background = "rgba(139, 114, 200, 0.08)";
        cropOverlay.style.zIndex = "10";
        cropOverlay.style.display = "none";

        processedPreview.appendChild(cropOverlay);
    }

    function enterCropMode() {
        exitCornerMode();

        const setupCrop = () => {
            if (!processedImage.complete || !processedImage.naturalWidth) {
                setStatus("Please wait until the image is loaded.", true);
                return;
            }

            cropMode = true;
            cropStart = null;
            cropSelection = null;

            createCropOverlay();

            const imageRect = processedImage.getBoundingClientRect();
            const previewRect = processedPreview.getBoundingClientRect();

            cropOverlay.style.left = (imageRect.left - previewRect.left) + "px";
            cropOverlay.style.top = (imageRect.top - previewRect.top) + "px";
            cropOverlay.style.width = imageRect.width + "px";
            cropOverlay.style.height = imageRect.height + "px";

            processedImage.style.cursor = "crosshair";

            applyCropBtn.disabled = true;
            startCropBtn.disabled = true;
            cancelCropBtn.hidden = false;

            setStatus("Drag across the image to select the area you want to keep.");
        };

        if (currentSource === "uploads" && activeShade === "original") {
            processedImage.src = originalUrl;
            processedImage.hidden = false;
            previewPlaceholder.hidden = true;
            if (processedImage.complete && processedImage.naturalWidth) {
                setupCrop();
            } else {
                processedImage.addEventListener("load", setupCrop, { once: true });
            }
        } else {
            setupCrop();
        }
    }

    function updateCropRectangle(point) {
        const left = Math.min(cropStart.x, point.x);
        const top = Math.min(cropStart.y, point.y);
        const width = Math.abs(point.x - cropStart.x);
        const height = Math.abs(point.y - cropStart.y);

        cropSelection = { left, top, width, height };

        cropOverlay.style.left = (processedImage.offsetLeft + left) + "px";
        cropOverlay.style.top = (processedImage.offsetTop + top) + "px";
        cropOverlay.style.width = width + "px";
        cropOverlay.style.height = height + "px";
        cropOverlay.style.display = "block";
        cropOverlay.style.border = "2px solid #8b72c8";
        cropOverlay.style.background = "rgba(139, 114, 200, 0.18)";
    }

    processedImage.addEventListener("pointerdown", (event) => {
        if (!cropMode) return;

        event.preventDefault();

        const rect = processedImage.getBoundingClientRect();

        cropStart = {
            x: Math.max(0, Math.min(rect.width, event.clientX - rect.left)),
            y: Math.max(0, Math.min(rect.height, event.clientY - rect.top))
        };

        cropSelection = null;
        processedImage.setPointerCapture(event.pointerId);

        updateCropRectangle(cropStart);
        applyCropBtn.disabled = true;
    });

    processedImage.addEventListener("pointermove", (event) => {
        if (!cropMode || !cropStart) return;

        const rect = processedImage.getBoundingClientRect();

        const point = {
            x: Math.max(0, Math.min(rect.width, event.clientX - rect.left)),
            y: Math.max(0, Math.min(rect.height, event.clientY - rect.top))
        };

        updateCropRectangle(point);
    });

    processedImage.addEventListener("pointerup", (event) => {
        if (!cropMode || !cropStart) return;

        const rect = processedImage.getBoundingClientRect();

        const point = {
            x: Math.max(0, Math.min(rect.width, event.clientX - rect.left)),
            y: Math.max(0, Math.min(rect.height, event.clientY - rect.top))
        };

        updateCropRectangle(point);
        cropStart = null;

        if (cropSelection.width >= 10 && cropSelection.height >= 10) {
            applyCropBtn.disabled = false;
            setStatus("Crop area selected. Click Apply Crop.");
        } else {
            cropSelection = null;
            applyCropBtn.disabled = true;
            setStatus("Select a larger crop area.", true);
        }
    });

    function exitCropMode() {
        cropMode = false;
        cropStart = null;
        cropSelection = null;

        if (cropOverlay) {
            cropOverlay.remove();
            cropOverlay = null;
        }

        processedImage.style.cursor = "default";
        startCropBtn.disabled = false;
        applyCropBtn.disabled = true;
        cancelCropBtn.hidden = true;
    }

    startCropBtn.addEventListener("click", enterCropMode);

    cancelCropBtn.addEventListener("click", () => {
        exitCropMode();

        if (currentSource === "uploads" && activeShade === "original") {
            processedImage.hidden = true;
            previewPlaceholder.hidden = false;
        }

        setStatus("Crop selection cancelled.");
    });

    applyCropBtn.addEventListener("click", async () => {
        if (!cropSelection) {
            setStatus("Please select a crop area first.", true);
            return;
        }

        const scaleX = processedImage.naturalWidth / processedImage.clientWidth;
        const scaleY = processedImage.naturalHeight / processedImage.clientHeight;

        const x = Math.round(cropSelection.left * scaleX);
        const y = Math.round(cropSelection.top * scaleY);
        const width = Math.round(cropSelection.width * scaleX);
        const height = Math.round(cropSelection.height * scaleY);

        exitCropMode();

        await runGeometryAction("Cropping document", "/manual-crop", {
            x, y, width, height
        });
    });

    // ---------------- EDGE DETECTION (DIAGNOSTIC PREVIEW) ----------------

    detectEdgesBtn.addEventListener("click", async () => {
        exitCropMode();
        exitCornerMode();

        try {
            setStatus("Detecting edges...");

            const result = await sendRequest("/detect-edges", {
                filename: geometryFilename,
                source: geometrySource
            });

            pushHistory();
            // Do NOT overwrite geometryFilename with the edge map so subsequent scans/shades still work!
            showProcessedImage(result.edge_url, result.edge_filename, {
                source: "outputs",
                updateGeometry: false
            });

            setStatus(
                "Edge preview ready (" + result.edge_count + " contours found). Your clean document is preserved."
            );
        } catch (error) {
            setStatus(error.message, true);
        }
    });

    // ---------------- 5 SHADES OF DOCUMENT OPTIONS ----------------

    if (shadesGrid) {
        shadesGrid.addEventListener("click", async (event) => {
            const card = event.target.closest(".shade-card");
            if (!card) return;
            exitCropMode();
            exitCornerMode();
            await applyShadeRequest(card.dataset.shade, activeIntensity, true);
        });
    }

    if (resetShadeBtn) {
        resetShadeBtn.addEventListener("click", async () => {
            exitCropMode();
            exitCornerMode();
            await applyShadeRequest("original", activeIntensity, true);
        });
    }

    intensityPills.forEach((pill) => {
        pill.addEventListener("click", async () => {
            const level = Number(pill.dataset.intensity);
            if (!level || level === activeIntensity) return;
            activeIntensity = level;
            updateShadeSelectionUI();

            if (activeShade !== "original") {
                exitCropMode();
                exitCornerMode();
                await applyShadeRequest(activeShade, activeIntensity, true);
            } else {
                setStatus("Shade depth set to " + level + "/5. Select one of the 5 shades above to apply.");
            }
        });
    });

    // ---------------- BRIGHTNESS AND CONTRAST ----------------

    brightness.addEventListener("input", () => {
        brightnessValue.textContent = brightness.value;
    });

    contrast.addEventListener("input", () => {
        contrastValue.textContent = Number(contrast.value).toFixed(1);
    });

    applyEnhanceBtn.addEventListener("click", async () => {
        exitCropMode();
        exitCornerMode();

        try {
            setStatus("Enhancing image...");
            const result = await sendRequest("/enhance", {
                filename: currentFilename,
                source: currentSource,
                brightness: Number(brightness.value),
                contrast: Number(contrast.value)
            });

            pushHistory();
            showProcessedImage(result.image_url, result.output_filename, {
                source: "outputs",
                updateGeometry: activeShade === "original"
            });

            setStatus(result.message || "Image enhanced successfully.");
        } catch (error) {
            setStatus(error.message, true);
        }
    });

    // ---------------- DOWNLOAD FINAL IMAGE ----------------

    downloadBtn.addEventListener("click", () => {
        if (currentSource !== "outputs" || !currentFilename) {
            setStatus("Process your image before downloading.", true);
            return;
        }

        const downloadUrl = "/download/" + encodeURIComponent(currentFilename);

        downloadMessage.textContent = "Your download is starting.";
        setStatus("Preparing your final document...");

        window.location.href = downloadUrl;
    });

    // ---------------- INITIAL STATE ----------------

    updateShadeSelectionUI();
    updateActionButtons();

    if (originalImage.complete && originalImage.naturalWidth) {
        setStatus("Your image is ready for editing.");
    } else {
        originalImage.addEventListener("load", () => {
            setStatus("Your image is ready for editing.");
        });
    }
});
