# 3f, step 2: the Sun's spin seen from below, one frame at a time, using only past frames
#
# From the ground, looking straight up the spin axis, the Sun turns like a wheel. Every circle of latitude lands on a
# circle around the same image point, so the picture of the underside turns by the same angle as the Sun, at any
# depth. No sphere model and no camera matrix are needed (the side view needs both).
#
# For every new frame: find corner points on the Sun in the frame about 1 s earlier, follow them to the new frame
# with Lucas-Kanade optical flow (same settings as the side view), and fit a turn plus a shift to their movement:
#     dx = -angle * (y - cy) + shift_x        dy = angle * (x - cx) + shift_y
# The angle over the look-back gives the spin rate omega, so one rotation takes 2 pi / omega seconds. The shift takes
# up the swing (seen from below it moves the whole disc sideways), and it also takes up any error in the centre, so
# the angle does not depend on where the centre is placed.
#
# Run from the repo root to test it on one minute of the synced bottom video:
#     python task3_rotation/optical_flow/bottom_flow.py
from collections import deque

import cv2
import numpy as np

LOOK_BACK = 3.0      # seconds: compare with the frame this far back
INNER = 0.8          # only use points inside 80 % of the Sun's size (the rim is seen at a slant and goes dark)
MAX_POINTS = 300     # corner points per frame
FB_LIMIT = 0.5       # px: drop a point if tracking it forward then back misses its start by more than this
MARGIN = 64          # px around the Sun kept in the working box (the 3d speed-up)


class BottomSpinEstimator:
    """Feed frames in time order with update(); each call returns the spin from the frames seen so far."""

    def __init__(self, centre, a, b, frame_shape):

        # Work only on a box around the Sun, with its corner on a multiple of 4 px (as in the side view)
        cx, cy = centre
        H, W = frame_shape[:2]
        x0, y0 = max(0, int(cx - a) - MARGIN) // 4 * 4, max(0, int(cy - b) - MARGIN) // 4 * 4
        x1, y1 = min(W, int(cx + a) + MARGIN), min(H, int(cy + b) + MARGIN)
        self.box = (slice(y0, y1), slice(x0, x1))

        # The Sun's centre inside the box
        self.centre = np.array([cx - x0, cy - y0])

        # Points are only looked for inside a smaller ellipse, so they stay away from the Sun's rim
        self.inner = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.ellipse(self.inner, (int(cx - x0), int(cy - y0)), (int(INNER * a), int(INNER * b)), 0, 0, 360, 255, -1)

        # The last ~1 s of frames (time, grey image): the only memory, so no future frame is ever used
        self.past = deque()

        # Results of the last frame, kept for the CSV and the figure: signed spin (rad/s, + = clockwise on screen),
        # swing speed (px/s), and the tracked points before and after (box coordinates)
        self.omega = None
        self.shift = (np.nan, np.nan)
        self.tracks = None

    def update(self, frame, t):
        """Add the frame taken at time t (s). Return (seconds per rotation, points used), or (None, 0) if not yet."""

        # Grey image, lightly blurred so the video's compression blocks do not look like corners
        grey = cv2.GaussianBlur(cv2.cvtColor(frame[self.box], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        self.past.append((t, grey))

        # Keep only the frames needed: drop the oldest while the next one is still at least LOOK_BACK old
        while len(self.past) > 1 and t - self.past[1][0] >= LOOK_BACK:
            self.past.popleft()
        t0, old = self.past[0]
        dt = t - t0
        if dt < 0.5 * LOOK_BACK:
            return None, 0

        # Corner points on the Sun in the older frame
        p0 = cv2.goodFeaturesToTrack(old, MAX_POINTS, 0.01, 7, mask=self.inner)
        if p0 is None or len(p0) < 10:
            return None, 0

        # Follow each point to the new frame, then back again; keep the points that return to where they started
        p1, ok1, _ = cv2.calcOpticalFlowPyrLK(old, grey, p0, None, winSize=(21, 21), maxLevel=2)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(grey, old, p1, None, winSize=(21, 21), maxLevel=2)
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - p0, axis=2).ravel() < FB_LIMIT)
        p0, p1 = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)
        n = len(p0)
        if n < 10:
            return None, 0

        # Each point's position from the centre (halfway between its two positions) and its movement
        x, y = ((p0 + p1) / 2 - self.centre).T
        move = np.concatenate([p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]])

        # One row per movement: x movements first, then y movements. Unknowns: angle, shift_x, shift_y
        design = np.zeros((2 * n, 3))
        design[:n, 0], design[n:, 0] = -y, x
        design[:n, 1], design[n:, 2] = 1, 1

        # Fit by least squares, then refit twice without movements far off the fit
        keep = np.ones(2 * n, bool)
        for _ in range(3):
            (angle, sx, sy), *_ = np.linalg.lstsq(design[keep], move[keep], rcond=None)
            residual = np.abs(move - design @ [angle, sx, sy])
            keep = residual < 3 * np.median(residual[keep]) + 1e-6

        # Spin rate and swing speed per second, the points for the figure, and seconds per rotation
        self.omega = angle / dt
        self.shift = (sx / dt, sy / dt)
        self.tracks = (p0, p1)
        return 2 * np.pi / abs(self.omega), n


if __name__ == "__main__":
    import csv
    import sys
    import time
    from bisect import bisect_left
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
    from settings import SYNCED_BOTTOM_TIMES, SYNCED_BOTTOM_VIDEO
    from sun_mask import find_sun

    # Real time of every frame, from the recorder's CSV
    with open(SYNCED_BOTTOM_TIMES) as f:
        times = [float(r["seconds"]) for r in csv.DictReader(f)]

    # Find the Sun once, at the first frame used
    start, stop = bisect_left(times, 100), bisect_left(times, 160)
    cap = cv2.VideoCapture(str(SYNCED_BOTTOM_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    centre, a, b, _ = find_sun(frame)
    spin = BottomSpinEstimator(centre, a, b, frame.shape)

    # Feed one minute of frames (100-160 s) in order; print every 90th frame (about 3 s)
    omegas, costs = [], []
    for i in range(start, stop):
        if i > start:
            ok, frame = cap.read()
        tic = time.perf_counter()
        period, n = spin.update(frame, times[i])
        costs.append(time.perf_counter() - tic)
        if period is not None:
            omegas.append(spin.omega)
        if period is not None and (i - start) % 90 == 0:
            print(f"t {times[i]:7.2f} s   {period:6.1f} s per rotation   ({n} points)   "
                  f"swing {spin.shift[0]:+.2f}, {spin.shift[1]:+.2f} px/s")
    cap.release()

    # Summary: the period from the average spin rate, the turning direction, and the time each frame took
    omegas = np.array(omegas)
    print(f"\naverage over the minute: {2 * np.pi / abs(omegas.mean()):.1f} s per rotation ({len(omegas)} frames)")
    print(f"turning clockwise on screen in {np.mean(omegas > 0) * 100:.1f} % of frames")
    print(f"processing time per frame: mean {np.mean(costs) * 1000:.1f} ms, max {np.max(costs) * 1000:.1f} ms")