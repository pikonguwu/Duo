"""Decode one compressed RoboTwin HDF5 camera frame to RGB."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image


def decode_frame(buffer):
    if isinstance(buffer, str):
        buffer = buffer.encode()
    encoded = bytes(buffer)
    pixels = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError("Invalid RoboTwin camera frame")
    if encoded.startswith(b"\xff\xd8"):
        with Image.open(BytesIO(encoded)) as jpeg:
            if ("COM", b"XPL-RGB1") in jpeg.applist:
                return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    # The legacy writer passed RGB pixels directly to OpenCV's BGR encoder.
    return pixels
