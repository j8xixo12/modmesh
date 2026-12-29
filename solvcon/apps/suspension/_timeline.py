# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The timeline of the 3D frames of a result: the time of each frame, the
frame shown, the part that plays, and the playback clock.

The clock runs in seconds of the result, so a replay plays at the speed it
was driven (times :attr:`Timeline.rate`) whatever a frame costs to draw: a
slow display skips frames instead of slowing the motion.
"""

import numpy as np

__all__ = [
    'FRAME_STEP',
    'RATES',
    'Timeline',
]

#: The time (s) between two frames of a result that has no time.
FRAME_STEP = 0.1
#: The playback rates offered.
RATES = (0.25, 0.5, 1.0, 2.0, 4.0)


class Timeline(object):
    """The frames of a result over time.

    :ivar times: The time (s) of each frame, increasing.
    :ivar time: The time shown (s).
    :ivar rate: The playback rate (result seconds per second).
    :ivar first: The first frame of the part that plays.
    :ivar last: The last frame of the part that plays.
    """

    def __init__(self, times=()):
        self.rate = 1.0
        self.set_times(times)

    def set_times(self, times):
        """Take the frames at ``times``; the whole of it plays, from the
        first frame."""
        self.times = np.asarray(times, dtype='float64').reshape(-1)
        self.first = 0
        self.last = max(0, len(self.times) - 1)
        self.time = float(self.times[0]) if len(self.times) else 0.0

    @staticmethod
    def untimed(count):
        """The times of ``count`` frames without a time."""
        return np.arange(count, dtype='float64') * FRAME_STEP

    @property
    def count(self):
        return len(self.times)

    def nearest(self, time):
        """The frame nearest to ``time`` (0 without frames)."""
        if not len(self.times):
            return 0
        at = int(np.searchsorted(self.times, time))
        if at <= 0:
            return 0
        if at >= len(self.times):
            return len(self.times) - 1
        before, after = self.times[at - 1], self.times[at]
        return at - 1 if time - before <= after - time else at

    @property
    def index(self):
        """The frame shown."""
        return self.nearest(self.time)

    def sample_label(self, can_start_us=None):
        """Show both clocks at the displayed sample, even during playback."""
        if not self.count:
            return "-- s"
        index = self.index
        seconds = self.times[index]
        stamp = (f"CAN {can_start_us / 1e6 + seconds:.6f} s  |  "
                 if can_start_us is not None else "")
        return (f"{stamp}{seconds:.3f} / {self.times[-1]:.3f} s   "
                f"({index + 1}/{self.count})")

    def interval(self):
        """``(start, end)`` (s) of the part that plays."""
        if not len(self.times):
            return (0.0, 0.0)
        return (float(self.times[self.first]), float(self.times[self.last]))

    def whole(self):
        """Whether every frame plays."""
        return 0 == self.first and self.last == max(0, self.count - 1)

    def set_interval(self, start, end):
        """Play the frames from ``start`` to ``end`` (s) only; fewer than
        two frames there means all of them.  The time shown moves into the
        part."""
        lo, hi = sorted((self.nearest(start), self.nearest(end)))
        if lo == hi:
            lo, hi = 0, max(0, self.count - 1)
        self.first, self.last = lo, hi
        self.seek(self.time)

    def clear_interval(self):
        self.first, self.last = 0, max(0, self.count - 1)

    def seek(self, time):
        """Show ``time`` (s), kept inside the part that plays.

        :return: the frame shown
        """
        start, end = self.interval()
        self.time = min(max(float(time), start), end)
        return self.index

    def seek_index(self, index):
        """Show frame ``index``, kept inside the part that plays.

        :return: the frame shown
        """
        if not len(self.times):
            return 0
        index = min(max(int(index), self.first), self.last)
        self.time = float(self.times[index])
        return index

    def advance(self, seconds):
        """Let ``seconds`` of the clock pass: the time shown moves on by
        ``seconds`` times :attr:`rate` and starts again at the start of the
        part that plays when it passes its end.

        :return: the frame shown
        """
        start, end = self.interval()
        span = end - start
        if span <= 0.0:
            self.time = start
            return self.index
        time = self.time + float(seconds) * self.rate
        if time > end:
            time = start + (time - start) % span
        self.time = max(time, start)
        return self.index

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
