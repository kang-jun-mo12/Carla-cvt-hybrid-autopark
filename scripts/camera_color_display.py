"""Visible-output color conversion for the legacy CARLA camera buffer.

The historical collector stores CARLA's BGRA sensor frame as an RGB-ordered
three-channel array while calling it BGR.  Model training and live inference
share that legacy convention, so existing model input must remain unchanged.
These helpers correct Pygame/OpenCV display and newly stored camera images.
"""

from __future__ import print_function

import numpy as np


def legacy_camera_frame_to_display_rgb(frame):
    """Return the legacy buffer in the RGB order expected by Pygame/PIL."""
    return np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))


def legacy_camera_frame_to_standard_bgr(frame):
    """Return BGR for OpenCV display/encoding without mutating model input."""
    rgb = legacy_camera_frame_to_display_rgb(frame)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def legacy_camera_frame_to_display_bgr(frame):
    """Backward-compatible name for OpenCV display conversion."""
    return legacy_camera_frame_to_standard_bgr(frame)
