#!/usr/bin/env python3
"""Gazebo overlay for robocar_sim_bundle_20261222. Positive y is left."""
import numpy as np
import perception_base as base


def paired_midpoint(circle, yellow, white, valid, blocked, x0, half_y, ppm, width):
    """Estimate a lateral translation along normals of the tracked lane."""
    stations = [base.arc_at(circle, d) for d in np.arange(0.30, 0.79, 0.025)]
    points = np.array([p for p in stations if p is not None])
    if len(points) < 6:
        return None
    # Search away from the estimated centre on both sides. Sample the inner
    # boundary of paint, not the centroid of the bright floor beyond it.
    dist = np.arange(0.005, 0.50, 1.0 / ppm)
    offsets = np.array([1., -1.])[:, None, None] * dist
    x = points[:, 0, None] + offsets * points[:, 4, None]
    y = points[:, 1, None] + offsets * points[:, 5, None]
    row = np.rint((x - x0) * ppm).astype(int)
    col = np.rint((half_y - y) * ppm).astype(int)
    h, w = valid.shape
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    idx = (row.clip(0, h - 1), col.clip(0, w - 1))
    visible = inside & valid[idx]
    if blocked is not None:
        visible &= ~blocked[idx]
    visible = np.logical_and.accumulate(visible, axis=2)

    def edges(mask):
        samples = mask[idx] & visible
        # Require a run of paint, rejecting isolated pixels.
        runs = samples[:, :, :-2] & samples[:, :, 1:-1] & samples[:, :, 2:]
        start = runs.argmax(axis=2)
        return np.where(runs.any(axis=2), dist[start], np.nan)

    yl, yr = edges(yellow)
    wl, wr = edges(white)
    # A continuous yellow braking patch across the centre or a white
    # cross-line must not count as a pair of longitudinal boundaries.
    # Sometimes the yellow tape is laid just outside an inner white line.
    # Measure both sides at the inner line, not at different edges of the tape.
    def inner(tape, paint):
        return np.where((paint < tape) & (tape - paint <= 0.055), paint, tape)

    yl_inner, yr_inner = inner(yl, wl), inner(yr, wr)
    choices = []
    for left, right, order in ((yl_inner, wr, 'YW'), (wl, yr_inner, 'WY')):
        span = left + right
        ok = ((left >= 0.14) & (right >= 0.14) & (span >= 0.46)
              & (span <= 0.75) & (np.abs(span - width) <= 0.09))
        ok &= np.minimum(np.nan_to_num(yl, nan=1.), np.nan_to_num(yr, nan=1.)) > 0.12
        ok &= np.minimum(np.nan_to_num(wl, nan=1.), np.nan_to_num(wr, nan=1.)) > 0.12
        if ok.sum() < 6:
            continue
        mid = (left - right) * 0.5
        keep = (ok & (np.abs(mid - np.median(mid[ok])) <= 0.025)
                & (np.abs(span - np.median(span[ok])) <= 0.035))
        if keep.sum() < 6 or np.ptp(points[keep, 0]) < 0.11:
            continue
        delta = float(np.median(mid[keep]))
        if abs(delta) <= 0.075:
            choices.append((int(keep.sum()), delta, float(np.median(span[keep])), order))
    if len(choices) != 1:
        return None
    return choices[0]


class PairedPerception(base.Perception):
    def masks(self, bev):
        result = super().masks(bev)
        self.pair_masks = result[1], result[2], result[7]
        return result

    def analyze_bev(self, bev, bw, bh, xs, ys):
        lane, land, dbg = super().analyze_bev(bev, bw, bh, xs, ys)
        # A missing or held detection cannot be revived by a colour patch.
        if not lane[0] or lane[5] < 0.5 or abs(lane[4]) > 1.2:
            return lane, land, dbg
        pair = paired_midpoint(lane[9:12], *self.pair_masks, self.obs_corridor_full,
                               xs[0], ys[0], float(self.gp('bev_ppm')), lane[6])
        if pair is None:
            return lane, land, dbg
        count, delta, width, order = pair
        # Keep the original tangent and curvature. Limit how far the current
        # frame can move the target. No correction is carried into a dropout.
        # A long, straight pair also supports an earlier steering response.
        # Move the far target slightly towards the observed centre if the
        # closest point is still well to one side. Never amplify a bend.
        adjust = 0.70 * delta
        error = lane[2] + delta
        if (count >= 9 and abs(lane[4]) < 0.30 and abs(lane[3]) < 0.18
                and 0.035 < abs(error) < 0.15 and abs(delta) < 0.04):
            # Stop adding steering when the present heading would already
            # carry the car across the centre within the look-ahead.
            ahead = error + 0.45 * np.sin(lane[3])
            if ahead * error > 0:
                adjust += 0.28 * np.sign(error) * min(abs(error), abs(ahead))
        adjust = float(np.clip(adjust, -0.035, 0.035))
        circle = base.shift_circle(lane[9:12], -adjust)
        lane[2:5] = base.arc_state(circle)
        lane[9:12] = circle
        dbg = (*dbg[:8], circle, dbg[9])
        self.get_logger().debug(
            f'pair {order} n={count} width={width:.3f} correction={adjust:+.3f}')
        return lane, land, dbg


if __name__ == '__main__':
    base.Perception = PairedPerception
    base.main()
