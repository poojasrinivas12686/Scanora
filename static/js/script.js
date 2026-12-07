
document.addEventListener("DOMContentLoaded", () => {
    const documentInput = document.getElementById("documentInput");
    const chooseFileBtn = document.getElementById("chooseFileBtn");
    const liveBtn = document.getElementById("liveBtn");
    const fileName = document.getElementById("fileName");
    const homeStatus = document.getElementById("homeStatus");

    const cameraModal = document.getElementById("cameraModal");
    const cameraVideo = document.getElementById("cameraVideo");
    const captureBtn = document.getElementById("captureBtn");
    const closeCameraBtn = document.getElementById("closeCameraBtn");

    const cameraCanvas = document.createElement("canvas");

    let cameraStream = null;
    let isUploading = false;

    function showStatus(message, isError = false) {
        if (homeStatus) {
            homeStatus.textContent = message;
            homeStatus.style.color = isError ? "#c0392b" : "#65548f";
        }
    }

    function stopCamera() {
        if (cameraStream) {
            cameraStream.getTracks().forEach(track => track.stop());
            cameraStream = null;
        }

        if (cameraVideo) {
            cameraVideo.srcObject = null;
        }
    }

    function closeCamera() {
        stopCamera();

        if (cameraModal) {
            cameraModal.classList.remove("active");
            cameraModal.setAttribute("aria-hidden", "true");
        }
    }

    async function uploadImage(file) {
        if (isUploading) return;

        if (!file) {
            showStatus("Please select an image.", true);
            return;
        }

        const allowedTypes = [
            "image/jpeg",
            "image/png",
            "image/webp"
        ];

        if (!allowedTypes.includes(file.type)) {
            showStatus("Please choose a JPG, PNG or WEBP image.", true);
            return;
        }

        if (file.size > 16 * 1024 * 1024) {
            showStatus("Image must be smaller than 16 MB.", true);
            return;
        }

        isUploading = true;
        showStatus("Uploading your document...");

        const formData = new FormData();
        formData.append("document", file);

        try {
            const response = await fetch("/upload", {
                method: "POST",
                body: formData
            });

            const result = await response.json();

            if (!response.ok || !result.success || !result.filename) {
                throw new Error(result.error || "Upload failed.");
            }

            showStatus("Upload successful! Opening workspace...");

            stopCamera();

            window.location.href =
                `/workspace?filename=${encodeURIComponent(result.filename)}`;

        } catch (error) {
            showStatus(error.message || "Something went wrong. Please try again.", true);
            isUploading = false;
        }
    }

    if (chooseFileBtn && documentInput) {
        chooseFileBtn.addEventListener("click", () => {
            documentInput.click();
        });

        documentInput.addEventListener("change", () => {
            const file = documentInput.files[0];

            if (file) {
                if (fileName) {
                    fileName.textContent = file.name;
                }

                uploadImage(file);
            }
        });
    }

    async function openCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showStatus("Camera access is not supported by this browser.", true);
            return;
        }

        if (!cameraModal || !cameraVideo) {
            showStatus("Camera interface is missing from the homepage.", true);
            return;
        }

        try {
            cameraStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: { ideal: "environment" }
                },
                audio: false
            });

            cameraVideo.srcObject = cameraStream;

            await cameraVideo.play();

            cameraModal.classList.add("active");
            cameraModal.setAttribute("aria-hidden", "false");

            showStatus("Camera ready. Position your document and capture it.");

        } catch (error) {
            showStatus(
                "Unable to access the camera. Check your browser permissions.",
                true
            );
        }
    }

    if (liveBtn) {
        liveBtn.addEventListener("click", openCamera);
    }

    if (captureBtn) {
        captureBtn.addEventListener("click", () => {
            if (!cameraVideo || !cameraVideo.videoWidth) {
                showStatus("Camera is not ready yet.", true);
                return;
            }

            cameraCanvas.width = cameraVideo.videoWidth;
            cameraCanvas.height = cameraVideo.videoHeight;

            const context = cameraCanvas.getContext("2d");
            context.drawImage(
                cameraVideo,
                0,
                0,
                cameraCanvas.width,
                cameraCanvas.height
            );

            cameraCanvas.toBlob(blob => {
                if (!blob) {
                    showStatus("Could not capture the image. Try again.", true);
                    return;
                }

                const capturedFile = new File(
                    [blob],
                    `scanora_capture_${Date.now()}.jpg`,
                    { type: "image/jpeg" }
                );

                closeCamera();
                uploadImage(capturedFile);
            }, "image/jpeg", 0.92);
        });
    }

    if (closeCameraBtn) {
        closeCameraBtn.addEventListener("click", closeCamera);
    }

    if (cameraModal) {
        cameraModal.addEventListener("click", event => {
            if (event.target === cameraModal) {
                closeCamera();
            }
        });
    }

    window.addEventListener("beforeunload", stopCamera);
});
