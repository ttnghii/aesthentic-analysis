import cv2
import numpy as np
from PIL import Image

def load_image_from_streamlit(uploaded_file):
    """
    Reads an uploaded file from Streamlit and converts it to a standard OpenCV BGR image format.
    """
    try:
        # Read file as bytes
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        # Decode to OpenCV format (BGR)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img_bgr
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

def convert_to_rgb(img_bgr):
    """
    Converts OpenCV BGR to RGB for rendering in Streamlit.
    """
    if img_bgr is None:
        return None
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def resize_with_aspect_ratio(image, width=None, height=None, inter=cv2.INTER_AREA):
    """
    Resize image fixing aspect ratio
    """
    dim = None
    (h, w) = image.shape[:2]

    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))

    return cv2.resize(image, dim, interpolation=inter)
