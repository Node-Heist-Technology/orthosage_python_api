"""
Mandibular tangent construction (WebCeph-style mandibular plane and ramus plane).

The HRNet places the *anatomical* gonion (Go) on the jaw angle. WebCeph does not
draw its mandibular plane through that point: it uses the line through Menton
that is tangent to the lower border of the mandible, and the ramus plane is the
line through Articulare tangent to the posterior border of the ramus. FMA, ODI,
A-B to mandibular plane, IMPA and the gonial angle are measured on those
tangents, which is why Go -> Me reads ~4 degrees steeper.

This module traces the two borders on the X-ray near the predicted Ar, Go and
Me and returns the tangent points:

    mp_point      lower-border point the Me tangent touches (near the angle)
    ramus_point   posterior-ramus point the Ar tangent touches (just above the
                  angle) -- this is the clinical "Ramus Down (RD)" point
    gonion_c      constructed gonion: where the two tangents cross

How a border is traced: for evenly spaced stations along the predicted line
(Me -> Go, or Ar -> Go) the image is sampled across the line, and the border
is the strongest bright-to-dark step going out of the bone. The tangent from
the fixed end is then the border point that turns the line furthest outward.
Each border point is only searched within a small band around the predicted
line, so other edges (hyoid, vertebrae, the opposite side of the mandible) are
not picked up. If too few border points are found, None is returned and the
caller keeps the model's own points.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


# Tangent points are looked for only on the part of each border near the jaw
# angle (fraction of Me->Go / Ar->Go), where the clinical tangents touch.
MP_MIN_FRAC = 0.6
RAMUS_MIN_FRAC = 0.5


def _unit(v):
    n = float(np.hypot(*v))
    return v / n if n > 0 else v


def _trace_border(img, origin, end, outward, t_range, band, n_stations=40):
    """Border points along origin->end, searched across the line (+/- band px)
    for the strongest drop in brightness when moving `outward`."""
    d = end - origin
    length = float(np.hypot(*d))
    u = d / length
    offsets = np.linspace(-band, band, int(2 * band) + 1)
    pts, strength = [], []
    for t in np.linspace(t_range[0], t_range[1], n_stations):
        base = origin + t * length * u
        xy = base[None, :] + offsets[:, None] * outward[None, :]
        prof = map_coordinates(img, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")
        grad = np.gradient(prof)          # along +outward
        k = int(np.argmin(grad))          # bright (bone) -> dark (outside)
        if 0 < k < len(offsets) - 1 and grad[k] < 0:
            pts.append(xy[k]); strength.append(-grad[k])
    if len(pts) < n_stations // 3:
        return None, None
    return np.array(pts), np.array(strength)


def _tangent_point(fixed, along, outward, pts, strength, min_frac, length):
    """Border point the line from `fixed` touches: the one at the largest
    outward angle. Only points at least `min_frac` of the way along are
    candidates (close to `fixed` a tiny bump gives a huge angle), weak edges
    (bottom 30%) are ignored, and the result is the median of the 3 best so a
    single stray edge pixel cannot win."""
    far = (pts - fixed) @ along >= min_frac * length
    pts, strength = pts[far], strength[far]
    if len(pts) < 3:
        return None
    keep = strength >= np.percentile(strength, 30)
    pts = pts[keep]
    rel = pts - fixed
    angle = np.arctan2(rel @ outward, rel @ along)
    best = np.argsort(-angle)[:3]
    return np.median(pts[best], axis=0)


def _intersect(p1, d1, p2, d2):
    a = np.array([d1, -d2]).T
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    s = np.linalg.solve(a, p2 - p1)
    return p1 + s[0] * d1


def mandibular_tangents(gray: np.ndarray, Ar, Go, Me, debug: bool = False):
    """gray: HxW image (any range); Ar, Go, Me: (x, y) in the same pixels.
    Returns dict(mp_point, ramus_point, gonion_c) as np arrays, or None."""
    Ar, Go, Me = (np.asarray(p, np.float64) for p in (Ar, Go, Me))
    body = float(np.hypot(*(Go - Me)))
    ramus = float(np.hypot(*(Go - Ar)))
    if body < 10 or ramus < 10:
        return None
    img = gaussian_filter(gray.astype(np.float32), sigma=max(1.0, body / 120))

    # Lower border, from Me back past Go. Outward = away from the ramus/teeth,
    # i.e. the side of Me->Go that Ar is NOT on.
    u_mp = _unit(Go - Me)
    n_mp = np.array([-u_mp[1], u_mp[0]])
    if np.dot(Ar - Me, n_mp) > 0:
        n_mp = -n_mp
    pts, st = _trace_border(img, Me, Go, n_mp, (0.35, 1.08), band=0.08 * body)
    if pts is None:
        return None
    mp_point = _tangent_point(Me, u_mp, n_mp, pts, st, MP_MIN_FRAC, body)

    # Posterior ramus border, from Ar down past Go. Outward = away from Me.
    u_r = _unit(Go - Ar)
    n_r = np.array([-u_r[1], u_r[0]])
    if np.dot(Me - Ar, n_r) > 0:
        n_r = -n_r
    pts_r, st_r = _trace_border(img, Ar, Go, n_r, (0.25, 1.0), band=0.10 * ramus)
    if pts_r is None:
        return None
    ramus_point = _tangent_point(Ar, u_r, n_r, pts_r, st_r, RAMUS_MIN_FRAC, ramus)

    if mp_point is None or ramus_point is None:
        return None
    gonion_c = _intersect(Me, mp_point - Me, Ar, ramus_point - Ar)
    out = dict(mp_point=mp_point, ramus_point=ramus_point, gonion_c=gonion_c)
    if debug:
        out.update(border_mp=pts, border_ramus=pts_r)
    return out
