
# Scanora – Smart Document Scanner & Dewarper

**Tagline:** Every Page, Perfectly Captured.

## Project Overview

Scanora is a web-based document scanning and image enhancement application. It uses Python, Flask, OpenCV and NumPy to process document images.

Users can upload a document image or capture one using a camera, detect document boundaries, straighten the page, enhance the image and download the processed result.

## Technologies Used

- Python
- Flask
- OpenCV
- NumPy
- HTML
- CSS
- JavaScript

## Main Features

1. Document image upload
2. Live camera capture
3. Image preprocessing
4. Document edge detection
5. Four-corner document detection
6. Automatic document scanning and perspective correction
7. Manual image cropping
8. Clockwise and anticlockwise rotation
9. Grayscale and black-and-white filters
10. Sepia, blue and green colour modes
11. Brightness and contrast adjustment
12. Original and processed image comparison
13. Processed image download

## Image Processing Techniques

- Image resizing
- Grayscale conversion
- Gaussian blur
- Canny edge detection
- Contour detection
- Polygon approximation
- Four-point perspective transformation
- Image thresholding
- Pixel intensity adjustment

## Project Structure

```text
Scanora/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── templates/
│   ├── index.html
│   └── workspace.html
│
├── static/
│   ├── css/
│   │   ├── style.css
│   │   ├── camera.css
│   │   └── workspace.css
│   │
│   └── js/
│       ├── script.js
│       └── workspace.js
│
├── uploads/
│
└── outputs/
```

## Installation

1. Install Python.
2. Open the project folder in VS Code.
3. Open the terminal.
4. Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

The application should open in your browser at:

http://127.0.0.1:5000

## Application Workflow

1. Open the Scanora homepage.
2. Select Browse File or Live.
3. Upload or capture a document image.
4. Open the editing workspace.
5. Scan, rotate, crop or enhance the document.
6. Compare the original and processed images.
7. Download the processed document.

## Future Enhancements

- Curved-page dewarping
- Multi-page PDF scanning
- PDF export
- Automatic document orientation detection
- Improved document detection under difficult lighting
- Cloud storage and user accounts
- Online deployment
