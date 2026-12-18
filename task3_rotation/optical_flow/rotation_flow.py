# 3c, step 2: the Sun's spin from optical flow, one frame at a time, using only past frames
#
# For every new frame: find corner points on the Sun in the frame about 1 s earlier, follow them to the new frame
# with Lucas-Kanade optical flow, and compare their sideways movement with what a spinning sphere would give.
#
# Model (pinhole camera, lecture 6A): the Sun is a sphere spinning about a vertical axis. Each tracked point is put
# on the sphere's near surface in 3D, and the camera model predicts how many pixels it moves sideways per unit of
# spin. Fitting  measured movement = spin * predicted movement + swing  over all points gives the spin rate omega
# (radians per second), so one rotation takes 2 pi / omega seconds. Sizes are in Sun radii, so no metres are needed.
#
# Run from the repo root to test it on one minute of the synced side video:
#     python task3_rotation/optical_flow/rotation_flow.py
from collections import deque

import cv2
import numpy as np

LOOK_BACK = 1.0      # seconds: compare with the frame this far back (the surface moves only ~0.1 px per frame)
INNER = 0.8          # only use points inside 80 % of the Sun's size (near the edge the surface is squashed)
MAX_POINTS = 300     # corner points per frame
FB_LIMIT = 0.5       # px: drop a point if tracking it forward then back misses its start by more than this
MARGIN = 64          # px around the Sun kept in the working box (3d speed-up)


class SpinEstimator:
    """Feed frames in time order with update(); each call returns the spin from the frames seen so far."""

    def __init__(self, centre, a, b, frame_shape, K):

        # Camera matrix K (focal lengths and image centre in pixels) and its inverse, to turn pixels into rays
        self.K = K
        self.K_inv = np.linalg.inv(K)
        cx, cy = centre

        # The Sun as a sphere of radius 1: the rays to its left and right edge are 2 alpha apart, its centre lies
        # between them, at distance 1 / sin(alpha) (the edge rays just touch the sphere)
        left, right = self.rays(np.array([cx - a, cx + a]), np.array([cy, cy])).T
        alpha = np.arccos(left @ right) / 2
        self.C = (left + right) / np.linalg.norm(left + right) / np.sin(alpha)

        # Points are only looked for inside a smaller ellipse, so they stay away from the Sun's edge
        self.inner = np.zeros(frame_shape[:2], np.uint8)
        cv2.ellipse(self.inner, (int(cx), int(cy)), (int(INNER * a), int(INNER * b)), 0, 0, 360, 255, -1)

        # Work only on a box around the Sun: every point comes from inside it, and the rest of the frame was
        # processed and thrown away (3d speed-up). The margin covers the blur and the tracking windows; the box's
        # corner sits on a multiple of 4 px so the 2-level image pyramid lines up with the full frame's
        H, W = frame_shape[:2]
        x0, y0 = max(0, int(cx - a) - MARGIN) // 4 * 4, max(0, int(cy - b) - MARGIN) // 4 * 4
        x1, y1 = min(W, int(cx + a) + MARGIN), min(H, int(cy + b) + MARGIN)
        self.box = (slice(y0, y1), slice(x0, x1))
        self.offset = np.array([x0, y0], np.float32)
        self.inner = self.inner[self.box]

        # The last ~1 s of frames (time, grey image): the only memory, so no future frame is ever used
        self.past = deque()

    def rays(self, u, v):
        """Unit-length viewing rays (3 x n) through the pixels (u, v)."""
        r = self.K_inv @ np.vstack([u, v, np.ones_like(u)])
        return r / np.linalg.norm(r, axis=0)

    def predicted_dx(self, u, v):
        """Pixels per second each point moves sideways for a spin of 1 rad/s, and which points hit the Sun."""

        # Where each pixel's ray first meets the sphere (its near surface)
        r = self.rays(u, v)
        along = self.C @ r
        disc = along ** 2 - (self.C @ self.C - 1)
        P = r * (along - np.sqrt(np.clip(disc, 0, None)))

        # A spin about the vertical axis through the centre moves each surface point around that axis
        Q = P - self.C[:, None]
        V = np.vstack([Q[2], np.zeros_like(Q[0]), -Q[0]])

        # Pinhole camera: sideways image speed of a point at P moving at V
        du = self.K[0, 0] * (V[0] * P[2] - P[0] * V[2]) / P[2] ** 2
        return du, disc > 0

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

        # Corner points on the Sun in the older frame (Shi-Tomasi: both eigenvalues of the gradient matrix large)
        p0 = cv2.goodFeaturesToTrack(old, MAX_POINTS, 0.01, 7, mask=self.inner)
        if p0 is None or len(p0) < 10:
            return None, 0

        # Follow each point to the new frame, then back again; keep the points that return to where they started
        p1, ok1, _ = cv2.calcOpticalFlowPyrLK(old, grey, p0, None, winSize=(21, 21), maxLevel=2)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(grey, old, p1, None, winSize=(21, 21), maxLevel=2)
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - p0, axis=2).ravel() < FB_LIMIT)
        p0, p1 = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)

        # Predicted sideways movement per unit spin at each point (halfway position), and the measured movement
        mid = (p0 + p1) / 2 + self.offset
        du, hits = self.predicted_dx(mid[:, 0], mid[:, 1])
        dx = (p1[:, 0] - p0[:, 0])[hits]
        du = du[hits]
        if len(dx) < 10:
            return None, 0

        # Fit  dx = omega * dt * du + swing  by least squares, then refit twice without points far off the line
        design = np.column_stack([dt * du, np.ones_like(du)])
        keep = np.ones(len(dx), bool)
        for _ in range(3):
            (omega, swing), *_ = np.linalg.lstsq(design[keep], dx[keep], rcond=None)
            residual = np.abs(dx - design @ [omega, swing])
            keep = residual < 3 * np.median(residual[keep]) + 1e-6

        # Swing speed (px/s, + = right), kept for the 3f clock check
        self.swing = swing / dt

        # Seconds per rotation from the spin rate (its sign only says which way the Sun turns)
        return 2 * np.pi / abs(omega), int(keep.sum())


if __name__ == "__main__":
    import csv
    import sys
    import time
    from bisect import bisect_left
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
    from settings import REPO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO
    from sun_mask import find_sun

    # Camera matrix from our stereo calibration (9 Dec, left Arducam; both Arducams agree within about 2 %)
    K = np.load(REPO / "data" / "stereo" / "long_stereo" / "calibration" / "stereo_calibration.npz")["K1"]

    # Real time of every frame, from the recorder's CSV
    with open(SYNCED_SIDE_TIMES) as f:
        times = [float(r["seconds"]) for r in csv.DictReader(f)]

    # Find the Sun once, at the first frame used
    start, stop = bisect_left(times, 100), bisect_left(times, 160)
    cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    centre, a, b, _ = find_sun(frame)
    spin = SpinEstimator(centre, a, b, frame.shape, K)

    # Feed one minute of frames (100-160 s) in order; print every 90th frame (about 3 s)
    periods, costs = [], []
    for i in range(start, stop):
        if i > start:
            ok, frame = cap.read()
        tic = time.perf_counter()
        period, n = spin.update(frame, times[i])
        costs.append(time.perf_counter() - tic)
        if period is not None:
            periods.append(period)
        if period is not None and (i - start) % 90 == 0:
            print(f"t {times[i]:7.2f} s   {period:6.1f} s per rotation   ({n} points)")
    cap.release()

    # Summary: the period from the average spin rate over the minute, and the time each frame took
    mean_period = 2 * np.pi / np.mean(2 * np.pi / np.array(periods))
    print(f"\naverage over the minute: {mean_period:.1f} s per rotation ({len(periods)} frames)")
    print(f"processing time per frame: mean {np.mean(costs) * 1000:.1f} ms, max {np.max(costs) * 1000:.1f} ms")