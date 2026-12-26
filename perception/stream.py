"""Latest synchronized RGB observation from a continuously sampled rig."""
from dataclasses import replace
from threading import Lock

import numpy as np

from perception.camera import validate_pair


class FrameStream:
    """Share one timestamped RGB set between producers and consumers."""

    def __init__(self, names, *, max_age_s=.15, max_skew_s=.025):
        self.names = tuple(names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("A camera stream needs distinct configured cameras")
        self.max_age_s = max_age_s
        self.max_skew_s = max_skew_s
        self._latest = {}
        self._lock = Lock()

    def reset(self):
        with self._lock:
            self._latest.clear()

    def publish(self, frames, *, now_s):
        frames = tuple(frames)
        if tuple(frame.camera.name for frame in frames) != self.names:
            raise ValueError("Camera set does not match the stream configuration")
        validate_pair(frames, now_s=now_s, max_age_s=self.max_age_s,
                      max_skew_s=self.max_skew_s)
        self._store(frames)

    def submit(self, frame, *, now_s):
        """Accept one live camera packet from an independently timed producer."""
        if frame.camera.name not in self.names:
            raise ValueError("Camera is not configured for the stream")
        validate_pair((frame,), now_s=now_s, max_age_s=self.max_age_s)
        # Camera drivers can reuse their buffers after the callback returns.
        self._store((replace(frame, rgb=frame.rgb.copy()),))

    def _store(self, frames):
        with self._lock:
            for frame in frames:
                name = frame.camera.name
                expected = (frame.camera.height, frame.camera.width, 3)
                if frame.rgb.shape != expected or frame.rgb.dtype != np.uint8:
                    raise ValueError(f"{name} must provide calibrated uint8 RGB frames")
                previous = self._latest.get(name)
                if previous is not None and frame.captured_s <= previous.captured_s:
                    raise ValueError("Camera stream received a duplicate or out-of-order capture")
            self._latest.update((frame.camera.name, frame) for frame in frames)

    def read(self, *, now_s, names=None):
        names = self.names if names is None else tuple(names)
        with self._lock:
            if any(name not in self._latest for name in names):
                raise ValueError("Camera stream has no observation for one or more requested cameras")
            frames = tuple(self._latest[name] for name in names)
        validate_pair(frames, now_s=now_s, max_age_s=self.max_age_s,
                      max_skew_s=self.max_skew_s)
        return frames
