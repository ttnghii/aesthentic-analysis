import cv2
import numpy as np

from log_config import get_logger


logger = get_logger(__name__)

def load_image_from_streamlit(uploaded_file):
    """
    Reads an uploaded file from Streamlit and converts it to a standard OpenCV BGR image format.
    """
    try:
        if uploaded_file is None:
            logger.warning("load_image_from_streamlit called with no uploaded file")
            return None

        logger.info(
            "Loading uploaded image: name=%s type=%s size=%s",
            getattr(uploaded_file, "name", "<unknown>"),
            getattr(uploaded_file, "type", "<unknown>"),
            getattr(uploaded_file, "size", "<unknown>"),
        )

        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        file_content = uploaded_file.read()
        if not file_content:
            logger.warning("Uploaded file is empty: name=%s", getattr(uploaded_file, "name", "<unknown>"))
            return None

        # Read file as bytes
        file_bytes = np.asarray(bytearray(file_content), dtype=np.uint8)
        # Decode to OpenCV format (BGR)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            logger.error("OpenCV failed to decode uploaded image: name=%s", getattr(uploaded_file, "name", "<unknown>"))
            return None
        logger.info("Decoded uploaded image successfully: shape=%s", img_bgr.shape)
        return img_bgr
    except Exception:
        logger.exception(
            "Failed to load uploaded image: name=%s",
            getattr(uploaded_file, "name", "<unknown>"),
        )
        return None

def convert_to_rgb(img_bgr):
    """
    Converts OpenCV BGR to RGB for rendering in Streamlit.
    """
    if img_bgr is None:
        logger.warning("convert_to_rgb called with empty image")
        return None
    try:
        rgb_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        logger.debug("Converted image from BGR to RGB: shape=%s", rgb_image.shape)
        return rgb_image
    except Exception:
        logger.exception("Failed to convert image from BGR to RGB")
        return None

def resize_with_aspect_ratio(image, width=None, height=None, inter=cv2.INTER_AREA):
    """
    Resize image fixing aspect ratio
    """
    if image is None:
        logger.warning("resize_with_aspect_ratio called with empty image")
        return None

    dim = None
    (h, w) = image.shape[:2]

    if width is None and height is None:
        logger.debug("resize_with_aspect_ratio skipped because width and height are empty")
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))

    logger.debug("Resizing image with aspect ratio from %s to %s", (w, h), dim)
    return cv2.resize(image, dim, interpolation=inter)

def standardize_image_size(image, target_size=(800, 800)):
    """
    Pads image to match target aspect ratio and then resizes to target_size.
    Ensures that no part of the image is cropped and output sizes are strictly uniform.
    """
    if image is None:
        logger.warning("standardize_image_size called with empty image")
        return None

    h, w = image.shape[:2]
    tw, th = target_size
    target_aspect = tw / th
    aspect = w / h

    logger.info(
        "Standardizing image size from=%s target=%s aspect=%.4f target_aspect=%.4f",
        (w, h),
        target_size,
        aspect,
        target_aspect,
    )

    if aspect > target_aspect:
        # Image is wider than target aspect, need to pad height
        new_h = int(w / target_aspect)
        pad_y = (new_h - h) // 2
        padded = cv2.copyMakeBorder(image, pad_y, new_h - h - pad_y, 0, 0, cv2.BORDER_CONSTANT, value=[14, 17, 23]) # Streamlit darkbg color roughly
    else:
        # Image is taller than target aspect, need to pad width
        new_w = int(h * target_aspect)
        pad_x = (new_w - w) // 2
        padded = cv2.copyMakeBorder(image, 0, 0, pad_x, new_w - w - pad_x, cv2.BORDER_CONSTANT, value=[14, 17, 23])

    standardized = cv2.resize(padded, (tw, th), interpolation=cv2.INTER_AREA)
    logger.info("Image standardized successfully: new_shape=%s", standardized.shape)
    return standardized
