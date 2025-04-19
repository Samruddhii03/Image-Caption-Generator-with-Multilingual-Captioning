"""Turns uploads into images. Nothing is kept on disk."""
import logging
import math
import os
import tempfile

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


class UploadError(ValueError):
    """The upload cannot be used. The message is shown to the user."""


def open_image(file):
    """Open an image the way it is meant to be seen. Phones store portrait photos lying down."""
    try:
        with Image.open(file) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise UploadError("This file could not be read as an image.") from error


def frame_times(duration, max_frames, interval=2):
    """One frame every `interval` seconds, or fewer, spread evenly, if that would be more than `max_frames`."""
    count = max(1, math.ceil(duration / interval))
    if count <= max_frames:
        return [float(i * interval) for i in range(count)]
    return [i * duration / max_frames for i in range(max_frames)]


def extract_frames(upload, max_frames):
    """Return the length of the video in seconds and a list of (time, image)."""
    from moviepy import VideoFileClip

    handle, path = tempfile.mkstemp(prefix="caption_")
    try:
        with os.fdopen(handle, "wb") as target:
            for chunk in upload.chunks():
                target.write(chunk)
        try:
            with VideoFileClip(path, audio=False) as clip:
                times = frame_times(clip.duration, max_frames)
                return clip.duration, [(t, Image.fromarray(clip.get_frame(t)).convert("RGB")) for t in times]
        except Exception as error:  # MoviePy raises many different types for files that are not videos
            logger.info("Unreadable video: %s", error)
            raise UploadError("This file could not be read as a video.") from error
    finally:
        os.unlink(path)
