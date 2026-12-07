"""Photo-elevation pitch of the module chosen to ship (pipeline.fitted_last): no model calls, renders and arithmetic only.

When the prompt photo shows a low object from above, the whole object is pitched toward the camera by a small angle:
one statement, `root.rotation.set(<deg> * Math.PI / 180, 0, 0);`, inserted in the wrapper's generate() before its bake
and unit-box fit, so the bake folds the turn into the geometry and the fit then centres the object, scales it uniformly
and fills the unit box exactly as before.

Steps (pitch):
1. Photo mask: the photo at 256 px; a quadratic background per channel, fitted on a 12-px edge band (robust refits);
   pixels close to that background and without a strong edge are background when they connect to the border; the rest,
   opened by one pixel, its small parts dropped and its holes filled, is the object. The mask is used only if it passes
   the quality gate: at least 2% of the image, at most 5% of the image border, and at least 90% of its pixels off the
   background model by a quarter of the background threshold or more (a mask that takes in background-coloured areas,
   as a white object on a white ground gives, is not trusted).
2. Two renders of the chosen module (white and black background; azimuth 0, elevations 0, 10, 20, 30 and 40 degrees
   above): exact coverage from the pair; the module's mask at each elevation.
3. Fit: each mask and the photo mask, cropped to their boxes, scaled to a 120-px long side and centred in 128 x 128;
   score = IoU of the silhouettes + 1/2 IoU of the dark interiors (darker than the median inside the mask). The pitch
   fires when the best elevation is 10 or more, its score at least 1/2 and at least 3/100 above elevation 0 (ties go to
   the lower elevation); pitch = min(22, round(3/4 of that elevation)): 8, 15, 22, 22 degrees.
3b. Second chance, only when the fit of step 3 does not fire (where it fires, nothing below marked "second chance" runs
   and every decision is the one above): the same photo mask and the same five module masks, each sampled into a
   128 x 128 frame centred on the mask's centroid, with the spacing that makes the mask fill 18% of the frame (nearest
   pixel; no box crop, so a long body or a thin part that sets the box no longer sets the scale and the place); dark
   interiors and score as in step 3. It fires when the best elevation is 10 or more, the silhouette IoU there at least
   1/2 and the score at least 3/100 above elevation 0 (ties to the lower elevation); same pitch table. This catches the
   side views of vehicles and boats with a slightly raised camera, which the box frame scores almost level.
   A second-chance pitch goes through steps 4 and 5 like any other, and through two guards of its own:
   - long thin: none when the photo shows a long thin object slanting across it (photo.slanted_long_object, the
     pipeline's own SLANT check), or when the far-camera width and depth of step 4 differ more than 4:1;
   - edge-on: none when a FRONT_JUDGE view from below the object keeps under 3/5 of its silhouette area after the pitch
     (a thin flat face turned edge-on to that camera).
4. Size: two renders with a far camera (near orthographic), front and side: the pitch is kept only for a low module,
   height <= 0.65 x max(width, depth).
5. The pitched module, rendered once with the shipped-module check's own options (pipeline.FRONT_JUDGE): kept only if it
   renders and the mean silhouette area of those four views grows at most x1.20 over the module before the pitch.
6. Looser fit, only when steps 1-5 keep the module unpitched after scoring the fit (every pitch of steps 1-5 stays
   exactly as it is): the scores of step 3 read again with a lower bar, the best score at least 1/100 above elevation 0
   (best elevation, fit gate and pitch table as in step 3). The pitch goes through step 4, and through step 5 with a
   mean area growth of at most x1.25. A pitch outside the gates of steps 3 and 5 (gain under 3/100, or area over x1.20)
   is then dropped when the module is long and thin: min(width, depth) < 1/4 x max(width, depth) from the far-camera
   masks of step 4. Steps 1-6 read their renders through one cache, so step 6 repeats no render of steps 2-5.
7. Level photo, only on a pitch of the second chance (3b) or of step 6: the pitch is dropped when the module is long and
   low and the photo shows it level, that is when the module's mask at elevation 0 (step 2) has a box less than 1/2 as
   high as wide, and the photo mask (step 1) has a box less than 106/100 times as high for its width as that module
   mask. A camera raised even a few degrees over a long low object shows its top and adds that much height to its
   outline; a level side view does not, and a pitch there would only turn the module away from the photo. Step 7 adds
   no render.

At most 5 renders (6 when step 5 drops a second-chance pitch and step 6 pitches by another angle), never a model call;
the second chance and its guards add no render (they reuse those of steps 2, 4 and 5), and step 6 renders only what
steps 4 and 5 did not. Every number that decides is an exact integer or fraction (numpy integer arrays, Python ints,
fractions.Fraction; photo.py's SLANT check is exact too), so every machine reaches the same decision from the same photo
and render bytes and a replay repeats it. A rejected render (pipeline.PatientRenderer's verdicts: renderer rejection, render timeout, render cap)
or any failure of this module's own code returns the module as it was; transport failures that a replay would not see
(RenderUnavailable, WitnessError, ExchangePending) propagate exactly as from every other render of the pipeline.
"""
from __future__ import annotations

import io
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from PIL import Image
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

from .photo import slanted_long_object

WORK = 256  # photo working size, and the fit renders' tile size
BAND = 12  # edge band (px at WORK) the background is fitted on
FRAME = 128  # normalised frame
FIT_SIDE = 120  # long side of the mask box in the frame
# The rule: every constant that decides whether and how far the module is pitched is in this block, so another rule is a
# change of these values only (for example a fixed pitch for every module lower than 1:2, with no photo fit and no area
# cap: PHOTO_FIT = False, FIXED_PITCH = 15, LOW = Fraction(1, 2), LOW_STRICT = True, AREA_CAP = None).
PHOTO_FIT = True  # fit the module to the photo at ELEVATIONS; False: no photo and no fit renders, the pitch is FIXED_PITCH
FIXED_PITCH = 15  # degrees; used only when PHOTO_FIT is False
ELEVATIONS = (0, 10, 20, 30, 40)  # camera elevations above the object, degrees (renderer phi = -elevation); 0 first
PITCH = {10: 8, 20: 15, 30: 22, 40: 22}  # best elevation -> pitch in degrees: min(22, round(3/4 x elevation))
MIN_ELEVATION = 10  # the best elevation must be at least this, and listed in PITCH
FIT_MIN = Fraction(1, 2)  # best score (None: no fit gate)
GAIN_MIN = Fraction(3, 100)  # best score over the score at elevation 0 (None: no gain gate)
LOW = Fraction(65, 100)  # low module: height <= LOW x max(width, depth) (None: no size renders, no size check)
LOW_STRICT = False  # True: low is height < LOW x max(width, depth)
AREA_CAP = Fraction(6, 5)  # mean silhouette area of the four FRONT_JUDGE views, pitched over unpitched (None: no cap)
# photo-mask quality gate (on top of the segmentation's own drops: border share > 15%, area < 0.5% or > 95%)
MASK_MIN_AREA = Fraction(2, 100)  # share of the image
MASK_MAX_BORDER = Fraction(5, 100)  # share of the image border
MASK_MIN_CONTRAST = Fraction(9, 10)  # share of the mask whose colour is off the background model by t_r / 4 or more
OBJECT_LEVEL = 250  # FRONT_JUDGE views (white background): a pixel with a channel below this is the object (images.zoomed_views)
MAX_PHOTO_PIXELS = 4096 * 4096  # larger photos are left alone (memory)
# second chance (step 3b): runs only when the fit above does not fire; False gives the rule above exactly
SECOND_CHANCE = True
SC_SHARE = Fraction(18, 100)  # the mask fills this share of the FRAME x FRAME frame
SC_STEP_BITS = 16  # the sample spacing is exact to 2^-16 pixel (floor)
SC_MIN_PIXELS = 30  # a smaller mask has no second-chance frame
SC_MIN_ELEVATION = 10  # the best elevation must be at least this, and listed in PITCH
SC_FIT_MIN = Fraction(1, 2)  # silhouette IoU at the best elevation
SC_GAIN_MIN = Fraction(3, 100)  # best score over the score at elevation 0
SC_THIN = Fraction(1, 4)  # long thin: min(width, depth) < SC_THIN x max(width, depth) (far-camera masks of step 4)
SC_MIN_BELOW = Fraction(3, 5)  # edge-on: each FRONT_JUDGE view from below keeps at least this share of its area
# looser fit (step 6): runs only when the steps above keep the module unpitched after scoring the fit; False gives the
# steps above exactly
LOOSE_FIT = True
LOOSE_GAIN_MIN = Fraction(1, 100)  # best score over the score at elevation 0 (best elevation and FIT_MIN as in step 3)
LOOSE_AREA_CAP = Fraction(5, 4)  # AREA_CAP of a step-6 pitch (None: no cap)
LOOSE_THIN = Fraction(1, 4)  # a step-6 pitch with gain under GAIN_MIN or area over AREA_CAP is dropped when the module
#                              is long and thin: min(width, depth) < LOOSE_THIN x max(width, depth) (None: no guard)
# the outcomes of steps 1-5 after which step 6 runs: the module is kept unpitched and its fit was scored
UNPITCHED_AFTER_FIT = ("kept: rule does not fire", "kept: long thin (photo slant)", "kept: not low",
                       "kept: long thin (width:depth)", "kept: empty front view", "kept: area cap", "kept: edge-on")
# level photo (step 7): a pitch of the second chance or of step 6 is dropped when the module's elevation-0 mask box is
# under LEVEL_LONG as high as wide and the photo mask box is under LEVEL_TALLER times as high for its width as that box
# (either None: no check)
LEVEL_LONG = Fraction(1, 2)
LEVEL_TALLER = Fraction(106, 100)

FIT_WHITE = RenderOptions(thetas=(0.0,) * len(ELEVATIONS), phis=tuple(-float(e) for e in ELEVATIONS), img_size=WORK,
                          gap=0, bg_color="ffffff", lighting="neutral")
FIT_BLACK = RenderOptions(thetas=(0.0,) * len(ELEVATIONS), phis=tuple(-float(e) for e in ELEVATIONS), img_size=WORK,
                          gap=0, bg_color="000000", lighting="neutral")
# front (+Z) and side (+X) at radius 80 with a 0.93-degree field: about 1.30 units across, scale varies by under 0.7%
SIZE_WHITE = RenderOptions(thetas=(0.0, 90.0), phis=(0.0, 0.0), img_size=WORK, cam_radius=80.0, cam_fov_deg=0.93, gap=0,
                           bg_color="ffffff", lighting="neutral")
SIZE_BLACK = RenderOptions(thetas=(0.0, 90.0), phis=(0.0, 0.0), img_size=WORK, cam_radius=80.0, cam_fov_deg=0.93, gap=0,
                           bg_color="000000", lighting="neutral")
ANCHOR = "  __bake404(THREE, root);\n"
GENERATE = "\nexport default function generate(THREE) {\n"
PASS_THROUGH = (RenderUnavailable, WitnessError, ExchangePending)  # never turned into "keep the module": see the docstring


def pitch_statement(degrees: int) -> str:
    return f"  root.rotation.set({degrees} * Math.PI / 180, 0, 0);\n"


def pitched_source(source: str, degrees: int) -> str | None:
    """The module with the pitch statement before the bake of its wrapper's generate() (the last generate in the text),
    or None when that generate() has no single bake line."""
    head = source.rfind(GENERATE)
    if head < 0:
        return None
    tail = source[head:]
    if tail.count(ANCHOR) != 1:
        return None
    at = head + tail.index(ANCHOR)
    return source[:at] + pitch_statement(degrees) + source[at:]


# ---------------------------------------------------------------- integer helpers
def _median2(values: np.ndarray) -> int:
    """Twice the median of integer values (the sum of the two middle values; twice the middle one for an odd count)."""
    v = np.sort(values.astype(np.int64), kind="stable")
    n = int(v.size)
    return int(v[(n - 1) // 2]) + int(v[n // 2])


def _dilate(m: np.ndarray) -> np.ndarray:
    d = m.copy()
    d[1:, :] |= m[:-1, :]
    d[:-1, :] |= m[1:, :]
    d[:, 1:] |= m[:, :-1]
    d[:, :-1] |= m[:, 1:]
    return d


def _erode(m: np.ndarray) -> np.ndarray:
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    e[0, :] = e[-1, :] = False
    e[:, 0] = e[:, -1] = False
    return e


def _ring(shape: tuple[int, int]) -> np.ndarray:
    r = np.zeros(shape, bool)
    r[0, :] = r[-1, :] = True
    r[:, 0] = r[:, -1] = True
    return r


def _from_border(passable: np.ndarray) -> np.ndarray:
    """Pixels of `passable` 4-connected to the image border through passable pixels."""
    reach = passable & _ring(passable.shape)
    for _ in range(passable.size + 1):
        grown = _dilate(reach) & passable
        if np.array_equal(grown, reach):
            return reach
        reach = grown
    raise RuntimeError("flood fill did not settle")


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    return mask | ~_from_border(~mask)


def _component_sizes(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected labels (0 = background) and each label's size (index 0 unused), in raster order of first pixel."""
    h, w = mask.shape
    flat = mask.ravel().tolist()
    labels = [0] * (h * w)
    sizes = [0]
    for start in range(h * w):
        if not flat[start] or labels[start]:
            continue
        current = len(sizes)
        labels[start] = current
        stack = [start]
        count = 0
        while stack:
            at = stack.pop()
            count += 1
            y, x = divmod(at, w)
            for nb, ok in ((at - w, y > 0), (at + w, y < h - 1), (at - 1, x > 0), (at + 1, x < w - 1)):
                if ok and flat[nb] and not labels[nb]:
                    labels[nb] = current
                    stack.append(nb)
        sizes.append(count)
    return np.asarray(labels, np.int64).reshape(h, w), sizes


def _area_axis(values: np.ndarray, out: int, axis: int) -> np.ndarray:
    """Area (box) resampling of an integer array along one axis to `out` samples, exact: the result is the weighted sum
    with total weight `size` per output sample (size = the input length along the axis)."""
    v = np.moveaxis(values.astype(np.int64), axis, 0)
    size = v.shape[0]
    if size % out == 0:
        res = v.reshape(out, size // out, *v.shape[1:]).sum(axis=1) * out
    else:
        # input sample s spans [s*out, (s+1)*out) and output sample o spans [o*size, (o+1)*size), in units of 1/out
        csum = np.concatenate([np.zeros((1, *v.shape[1:]), np.int64), np.cumsum(v, axis=0)], axis=0)
        padded = np.concatenate([v, np.zeros((1, *v.shape[1:]), np.int64)], axis=0)
        edges = np.arange(out + 1, dtype=np.int64) * size
        whole, part = edges // out, edges % out
        prefix = csum[whole] * out + part.reshape(-1, *([1] * (v.ndim - 1))) * padded[whole]
        res = prefix[1:] - prefix[:-1]
    return np.moveaxis(res, 0, axis)


def _resize_rgb(rgb: np.ndarray, side: int) -> np.ndarray:
    """Exact area resampling of an 8-bit RGB image to side x side, rounded half up to integers 0-255 (one channel at a
    time, to keep the integer copies small)."""
    h, w = rgb.shape[:2]
    out = np.empty((side, side, 3), np.int64)
    for c in range(3):
        summed = _area_axis(_area_axis(rgb[..., c], side, 0), side, 1)  # total weight h * w per output pixel
        out[..., c] = (2 * summed + h * w) // (2 * h * w)
    return out


def _resize_mask(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Area resampling of a boolean mask; an output pixel is set when at least half of its area is covered."""
    h, w = mask.shape
    covered = _area_axis(_area_axis(mask.astype(np.int64), out_h, 0), out_w, 1)  # total weight h * w per output pixel
    return 2 * covered >= h * w


def _lum1000(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.int64)
    return 299 * rgb[..., 0] + 587 * rgb[..., 1] + 114 * rgb[..., 2]


# ---------------------------------------------------------------- photo mask
@dataclass
class PhotoMask:
    ok: bool
    reason: str
    mask: np.ndarray | None = None
    lum: np.ndarray | None = None
    diag: dict = field(default_factory=dict)


def _design(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Quadratic background terms on integer coordinates u = 2x - 255, v = 2y - 255 (the same span as [-1, 1]^2)."""
    u = 2 * xs.astype(np.int64) - (WORK - 1)
    v = 2 * ys.astype(np.int64) - (WORK - 1)
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)


def _solve(normal: list[list[int]], rights: list[list[int]]) -> list[list[Fraction]] | None:
    """Exact solution of normal x = right for each right-hand side (Gauss-Jordan on fractions); None when singular."""
    n = len(normal)
    rows = [[Fraction(x) for x in normal[i]] + [Fraction(r[i]) for r in rights] for i in range(n)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if rows[r][col] != 0), None)
        if pivot is None:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        p = rows[col][col]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col] / p
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[col], strict=True)]
    return [[rows[i][n + k] / rows[i][i] for i in range(n)] for k in range(len(rights))]


FP = 32  # background model in units of 2^-32
DESIGN_MAX = (1, WORK - 1, WORK - 1, (WORK - 1) ** 2, (WORK - 1) ** 2, (WORK - 1) ** 2)


def _background(design: np.ndarray, values: np.ndarray) -> list[np.ndarray] | None:
    """Least-squares quadratic per channel, solved exactly and rounded to 2^-32: integer coefficient columns."""
    normal = [[int(x) for x in row] for row in (design.T @ design)]
    rights = [[int(x) for x in design.T @ values[:, c]] for c in range(values.shape[1])]
    solved = _solve(normal, rights)
    if solved is None:
        return None
    out = []
    for coefs in solved:
        fixed = [math.floor(c * (1 << FP) + Fraction(1, 2)) for c in coefs]
        if any(abs(f) * m > (1 << 59) for f, m in zip(fixed, DESIGN_MAX, strict=True)):
            return None  # no real background is this steep; keeps every product inside int64
        out.append(np.asarray(fixed, np.int64))
    return out


def _residual16(design: np.ndarray, values: np.ndarray, coefs: list[np.ndarray]) -> np.ndarray:
    """max over channels of |value - background|, in units of 2^-16 (floor)."""
    worst = None
    for c, coef in enumerate(coefs):
        diff = np.abs((values[:, c].astype(np.int64) << FP) - design @ coef) >> (FP - 16)
        worst = diff if worst is None else np.maximum(worst, diff)
    return worst


def photo_mask(image: bytes) -> PhotoMask:
    with Image.open(io.BytesIO(image)) as opened:
        if opened.width * opened.height > MAX_PHOTO_PIXELS or min(opened.size) < WORK // 4:
            return PhotoMask(False, "photo size")
        full = np.asarray(opened.convert("RGB"))
    rgb = _resize_rgb(full, WORK)  # int64, 0-255
    h, w = rgb.shape[:2]
    band = np.zeros((h, w), bool)
    band[:BAND, :] = band[-BAND:, :] = True
    band[:, :BAND] = band[:, -BAND:] = True
    ys, xs = np.nonzero(band)
    design = _design(ys, xs)
    values = rgb[ys, xs, :]
    keep = np.ones(len(ys), bool)
    coefs = None
    for _ in range(4):  # robust refit: band pixels that do not look like the background are dropped
        coefs = _background(design[keep], values[keep])
        if coefs is None:
            return PhotoMask(False, "background fit failed")
        res = _residual16(design, values, coefs)
        med2 = _median2(res[keep])
        # res <= max(3 x 1.4826 x median, 6), with the median = med2 / 2, in units of 2^-16
        new_keep = 10000 * res <= max(22239 * med2, 60000 << 16)
        if 10 * int(new_keep.sum()) < 3 * len(keep) or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    yy, xx = np.mgrid[0:h, 0:w]
    full_design = _design(yy.ravel(), xx.ravel())
    resid = _residual16(full_design, rgb.reshape(-1, 3), coefs).reshape(h, w)
    lum = _lum1000(rgb)  # luminance x 1000
    # gradient: Sobel on the 3x3 box sum of the luminance; grad = sqrt(g2) / 72000 in luminance units
    p = np.pad(lum, 1, mode="edge")
    box = sum(p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3))
    q = np.pad(box, 1, mode="edge")
    gx = (q[0:h, 2:] + 2 * q[1:h + 1, 2:] + q[2:, 2:]) - (q[0:h, :w] + 2 * q[1:h + 1, :w] + q[2:, :w])
    gy = (q[2:, 0:w] + 2 * q[2:, 1:w + 1] + q[2:, 2:]) - (q[:h, 0:w] + 2 * q[:h, 1:w + 1] + q[:h, 2:])
    g2 = gx * gx + gy * gy
    band_resid = resid[band][keep]
    # thresholds as twice their value: t_r = clip(4 x median + 8, 14, 50) (units 2^-16), t_g = clip(5 x median + 10, 16, 60)
    tr2 = min(max(4 * _median2(band_resid) + (16 << 16), 28 << 16), 100 << 16)
    root = np.asarray([math.isqrt(int(v)) for v in g2[band].tolist()], np.int64)  # floor sqrt, exact
    tg2 = min(max(5 * _median2(root) + 20 * 72000, 32 * 72000), 120 * 72000)
    passable = (2 * resid < tr2) & (4 * g2 < tg2 * tg2)
    foreground = ~_from_border(passable)
    foreground = _dilate(_erode(foreground))  # 1-px opening: speckle and 1-px leaks go
    labels, sizes = _component_sizes(foreground)
    diag = {"t_resid": Fraction(tr2, 2 << 16), "t_grad": Fraction(tg2, 2 * 72000), "band_inliers": Fraction(int(keep.sum()), len(keep))}
    if len(sizes) <= 1:
        return PhotoMask(False, "empty mask", diag=diag)
    big = max(sizes[1:])
    kept = [i for i in range(1, len(sizes)) if 5 * sizes[i] >= big]  # parts of at least 1/5 of the largest
    mask = _fill_holes(np.isin(labels, kept))
    count = int(mask.sum())
    ring = _ring(mask.shape)
    on_border = int(mask[ring].sum())
    strong = int((mask & (8 * resid >= tr2)).sum())  # mask pixels off the background model by t_r / 4 or more
    area = Fraction(count, mask.size)
    border = Fraction(on_border, int(ring.sum()))
    contrast = Fraction(strong, count) if count else Fraction(0)
    diag.update(area=area, border=border, contrast=contrast, parts=len(kept))
    if border > Fraction(15, 100):
        return PhotoMask(False, "mask touches the border", mask, lum, diag)
    if area < Fraction(5, 1000) or area > Fraction(95, 100):
        return PhotoMask(False, "mask size", mask, lum, diag)
    if area < MASK_MIN_AREA:
        return PhotoMask(False, "gate: small mask", mask, lum, diag)
    if border > MASK_MAX_BORDER:
        return PhotoMask(False, "gate: border contact", mask, lum, diag)
    if contrast < MASK_MIN_CONTRAST:
        return PhotoMask(False, "gate: low contrast", mask, lum, diag)
    return PhotoMask(True, "ok", mask, lum, diag)


# ---------------------------------------------------------------- renders
def tiles(png: bytes, count: int, size: int, gap: int) -> list[np.ndarray]:
    """The views of a grid render (render-service layout: ceil(sqrt(n)) columns, row by row), as RGB arrays."""
    with Image.open(io.BytesIO(png)) as opened:
        sheet = np.asarray(opened.convert("RGB"))
    cols = math.isqrt(count - 1) + 1 if count > 1 else 1  # ceil(sqrt(count))
    rows = -(-count // cols)
    if sheet.shape[:2] != (rows * size + (rows - 1) * gap, cols * size + (cols - 1) * gap):
        raise ValueError("unexpected grid size")
    return [sheet[(i // cols) * (size + gap):(i // cols) * (size + gap) + size,
                  (i % cols) * (size + gap):(i % cols) * (size + gap) + size] for i in range(count)]


def coverage(white: np.ndarray, black: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask (coverage at least 1/2, holes filled) and luminance of a view from its white- and black-background renders:
    white = a F + (1 - a) 255 and black = a F per channel, so 765 a = 765 - sum(white - black)."""
    wv, bv = white.astype(np.int64), black.astype(np.int64)
    a765 = np.clip(765 - (wv - bv).sum(axis=2), 0, 765)
    mask = _fill_holes(2 * a765 >= 765)
    safe = np.maximum(a765, 1)
    colour = np.minimum((bv * (765 << 8)) // safe[..., None], 255 << 8)  # the object's own colour, x 256
    lum = np.where(a765 > 0, _lum1000(colour), 0)
    return mask, lum


def normalise(mask: np.ndarray, lum: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Crop to the mask box, scale the long side to FIT_SIDE (aspect kept, area resampling), centre in FRAME x FRAME.
    Returns (silhouette, dark interior); dark = darker than the median luminance inside the mask."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    med2 = _median2(lum[mask])
    dark = crop & (2 * lum[y0:y1, x0:x1] < med2)
    hh, ww = crop.shape
    long = max(hh, ww)
    nh = max(1, (2 * hh * FIT_SIDE + long) // (2 * long))  # round half up of hh x FIT_SIDE / long
    nw = max(1, (2 * ww * FIT_SIDE + long) // (2 * long))
    sil_small = _resize_mask(crop, nh, nw)
    dark_small = _resize_mask(dark, nh, nw) & sil_small
    sil = np.zeros((FRAME, FRAME), bool)
    drk = np.zeros((FRAME, FRAME), bool)
    oy, ox = (FRAME - nh) // 2, (FRAME - nw) // 2
    sil[oy:oy + nh, ox:ox + nw] = sil_small
    drk[oy:oy + nh, ox:ox + nw] = dark_small
    return sil, drk


def _iou(a: np.ndarray, b: np.ndarray) -> Fraction:
    union = int(np.logical_or(a, b).sum())
    return Fraction(int(np.logical_and(a, b).sum()), union) if union else Fraction(0)


def score(photo: tuple[np.ndarray, np.ndarray], view: tuple[np.ndarray, np.ndarray]) -> Fraction:
    return _iou(photo[0], view[0]) + _iou(photo[1], view[1]) / 2


def best_elevation(scores: dict[int, Fraction]) -> tuple[int, Fraction, Fraction, bool]:
    """(best elevation, its score, gain over elevation 0, fires) from the scores by elevation (0 must be among them)."""
    best = max(scores, key=lambda e: (scores[e], -e))  # ties go to the lower elevation
    fit, gain = scores[best], scores[best] - scores[0]
    fires = (best >= MIN_ELEVATION and best in PITCH and (FIT_MIN is None or fit >= FIT_MIN)
             and (GAIN_MIN is None or gain >= GAIN_MIN))
    return best, fit, gain, bool(fires)


def size_ratio(front: np.ndarray, side: np.ndarray) -> Fraction | None:
    """height / max(width, depth) from the far-camera front (x, y) and side (z, y) masks, in pixels."""
    extents = []
    for m in (front, side):
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            return None
        extents.append((int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1))
    height = max(extents[0][0], extents[1][0])
    return Fraction(height, max(extents[0][1], extents[1][1]))


def front_areas(png: bytes, count: int, size: int, gap: int) -> list[int]:
    """Object pixels (a channel below OBJECT_LEVEL on the white background) of each view of a white-background grid."""
    return [int((view < OBJECT_LEVEL).any(axis=2).sum()) for view in tiles(png, count, size, gap)]


# ---------------------------------------------------------------- second chance (step 3b) and its guards
def centred(mask: np.ndarray, lum: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """FRAME x FRAME samples of a mask, centred on its centroid and spaced so that the mask fills SC_SHARE of the frame;
    each sample takes the nearest pixel (pixel centres at integer coordinates), samples off the image are empty. Returns
    (silhouette, dark interior), dark as in normalise (darker than the median luminance inside the mask); None for a mask
    under SC_MIN_PIXELS pixels. Exact: the spacing is the floor of its square root in units of 2^-SC_STEP_BITS and every
    sample position is an integer floor division."""
    ys, xs = np.nonzero(mask)
    n = int(ys.size)
    if n < SC_MIN_PIXELS:
        return None
    # spacing^2 = n / (SC_SHARE x FRAME^2); the integer square root of the floor is the floor of the square root
    step = math.isqrt((n * SC_SHARE.denominator << (2 * SC_STEP_BITS)) // (SC_SHARE.numerator * FRAME * FRAME))
    unit = n << (SC_STEP_BITS + 1)

    def nearest(total: int, size: int) -> tuple[np.ndarray, np.ndarray]:
        # sample k sits at total / n + (k + 1/2 - FRAME / 2) x spacing; its pixel is floor(position + 1/2)
        at = np.asarray([((total << (SC_STEP_BITS + 1)) + (n << SC_STEP_BITS) + n * (2 * k + 1 - FRAME) * step) // unit
                         for k in range(FRAME)], np.int64)
        return np.clip(at, 0, size - 1), (at >= 0) & (at < size)

    rows, rows_in = nearest(int(ys.astype(np.int64).sum()), mask.shape[0])
    cols, cols_in = nearest(int(xs.astype(np.int64).sum()), mask.shape[1])
    dark = mask & (2 * lum < _median2(lum[mask]))
    sil = mask[np.ix_(rows, cols)] & rows_in[:, None] & cols_in[None, :]
    return sil, dark[np.ix_(rows, cols)] & sil


def second_chance(target: tuple[np.ndarray, np.ndarray],
                  views: dict[int, tuple[np.ndarray, np.ndarray]]) -> tuple[int, Fraction, Fraction, bool, dict, dict]:
    """(best elevation, silhouette IoU there, score gain over elevation 0, fires, scores, silhouette IoUs) from the
    centred photo frame and the centred module frames by elevation (0 must be among them); score as score(), ties go to
    the lower elevation."""
    scores = {e: score(target, view) for e, view in views.items()}
    fits = {e: _iou(target[0], view[0]) for e, view in views.items()}
    best = max(scores, key=lambda e: (scores[e], -e))
    fit, gain = fits[best], scores[best] - scores[0]
    fires = best >= SC_MIN_ELEVATION and best in PITCH and fit >= SC_FIT_MIN and gain >= SC_GAIN_MIN
    return best, fit, gain, bool(fires), scores, fits


def thin_ratio(front: np.ndarray, side: np.ndarray) -> Fraction | None:
    """min(width, depth) / max(width, depth) from the far-camera front (x, y) and side (z, y) masks, in pixels."""
    widths = []
    for m in (front, side):
        xs = np.nonzero(m.any(axis=0))[0]
        if xs.size == 0:
            return None
        widths.append(int(xs.max() - xs.min()) + 1)
    return Fraction(min(widths), max(widths))


# ---------------------------------------------------------------- the pass
Render = Callable[[str, RenderOptions], bytes]


def pitch(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions,
          info: dict | None = None) -> str:
    """The module to ship: `source` pitched toward the camera when the rule above holds, else `source` unchanged.
    `front` is `source` rendered with `front_options` (the shipped-module check's render). Never raises, except the
    transport failures in PASS_THROUGH. `info` (optional) receives what was measured and why."""
    info = {} if info is None else info
    try:
        return _stacked(render, image, source, front, front_options, info)
    except PASS_THROUGH:
        raise
    except RenderRejected as rejection:
        info["outcome"] = "kept: render rejected"
        info["rejection"] = str(rejection)[:300]
        return source
    except Exception as error:  # noqa: BLE001  the pass only ever turns the module; it must never cost one
        info["outcome"] = f"kept: {type(error).__name__}"
        info["error"] = str(error)[:300]
        return source


def _second(photo: PhotoMask, covered: dict[int, tuple[np.ndarray, np.ndarray]], info: dict) -> int | None:
    """Step 3b on the photo mask and the module's (mask, luminance) by elevation: the best elevation when the second
    chance fires, else None; what it measured goes to info["second"]."""
    target = centred(photo.mask, photo.lum)
    frames = {}
    for elevation, (mask, lum) in covered.items():
        frame = centred(mask, lum)
        if frame is not None:
            frames[elevation] = frame
    if target is None or 0 not in frames:
        info["second"] = {"fires": False, "frames": sorted(frames), "photo_frame": target is not None}
        return None
    best, fit, gain, fires, scores, fits = second_chance(target, frames)
    info["second"] = {"best": best, "fit": fit, "gain": gain, "fires": fires, "scores": scores, "fits": fits}
    return best if fires else None


def _pitch(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions, info: dict) -> str:
    info["renders"] = 0
    if pitched_source(source, 8) is None:
        info["outcome"] = "kept: no bake line"
        return source
    second = False  # the pitch comes from the second chance (step 3b): its two guards apply
    if PHOTO_FIT:
        photo = photo_mask(image)
        info["photo"] = {"ok": photo.ok, "reason": photo.reason, **photo.diag}
        if not photo.ok:
            info["outcome"] = "kept: photo mask " + photo.reason
            return source
        target = normalise(photo.mask, photo.lum)
        white = render(source, FIT_WHITE)
        black = render(source, FIT_BLACK)
        info["renders"] = 2
        views = zip(tiles(white, len(ELEVATIONS), WORK, 0), tiles(black, len(ELEVATIONS), WORK, 0), strict=True)
        scores = {}
        covered = {}  # the module's (mask, luminance) by elevation, kept for the second chance
        for elevation, (w, b) in zip(ELEVATIONS, views, strict=True):
            covered[elevation] = coverage(w, b)
            frame = normalise(*covered[elevation])
            if frame is not None:
                scores[elevation] = score(target, frame)
        info["scores"] = scores
        if 0 not in scores:
            info["outcome"] = "kept: no module mask at elevation 0"
            return source
        best, fit, gain, fires = best_elevation(scores)
        info.update(best=best, fit=fit, gain=gain, fires=fires)
        if not fires and SECOND_CHANCE:
            chance = _second(photo, covered, info)
            if chance is not None:
                info["via"] = "second chance"
                if slanted_long_object(image):
                    info["outcome"] = "kept: long thin (photo slant)"
                    return source
                best, fires, second = chance, True, True
        if not fires:
            info["outcome"] = "kept: rule does not fire"
            return source
        degrees = PITCH[best]
    else:
        degrees = FIXED_PITCH
    info["pitch"] = degrees
    if LOW is not None or second:
        size_white = render(source, SIZE_WHITE)
        size_black = render(source, SIZE_BLACK)
        info["renders"] += 2
        masks = [coverage(w, b)[0] for w, b in zip(tiles(size_white, 2, WORK, 0), tiles(size_black, 2, WORK, 0), strict=True)]
        if LOW is not None:
            ratio = size_ratio(*masks)
            info["height_ratio"] = ratio
            if ratio is None or (ratio >= LOW if LOW_STRICT else ratio > LOW):
                info["outcome"] = "kept: not low"
                return source
        if second:
            thin = thin_ratio(*masks)
            info["thin"] = thin
            if thin is None or thin < SC_THIN:
                info["outcome"] = "kept: long thin (width:depth)"
                return source
    turned = pitched_source(source, degrees)
    count = len(front_options.thetas)
    before = front_areas(front, count, front_options.img_size, front_options.gap)
    after_png = render(turned, front_options)
    info["renders"] += 1
    after = front_areas(after_png, count, front_options.img_size, front_options.gap)
    if min(before) == 0:
        info["outcome"] = "kept: empty front view"
        return source
    area = sum((Fraction(a, b) for a, b in zip(after, before, strict=True)), Fraction(0)) / count
    info["area_ratio"] = area
    if AREA_CAP is not None and area > AREA_CAP:
        info["outcome"] = "kept: area cap"
        return source
    if second:
        below = [i for i in range(count) if front_options.phis[i] > 0]  # renderer phi > 0: the camera is below
        info["below_ratio"] = [Fraction(after[i], before[i]) for i in below]
        if any(after[i] < SC_MIN_BELOW * before[i] for i in below):
            info["outcome"] = "kept: edge-on"
            return source
    info["outcome"] = "pitched"
    return turned


# ---------------------------------------------------------------- looser fit (step 6) and level photo (step 7)
def _stacked(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions, info: dict) -> str:
    """Steps 1-5 (_pitch), then step 6 when they keep the module unpitched after scoring the fit, and step 7 on a pitch
    of the second chance or of step 6; all read their renders through one cache, so step 6 repeats no render of steps
    2-5 and step 7 adds none. What steps 6 and 7 measured goes to info["looser"] and info["level"]."""
    made: dict[tuple[str, RenderOptions], bytes] = {}

    def once(text: str, options: RenderOptions) -> bytes:
        if (text, options) not in made:
            made[text, options] = render(text, options)
        return made[text, options]

    shipped = _pitch(once, image, source, front, front_options, info)
    if shipped != source:
        if info.get("via") == "second chance" and _level(once, image, source, info):
            info["outcome"] = "kept: level photo"  # a step-6 pitch would meet the same check: it does not run
            return source
        return shipped
    if not (LOOSE_FIT and PHOTO_FIT) or info.get("outcome") not in UNPITCHED_AFTER_FIT:
        return shipped
    looser = info["looser"] = {}
    shipped = _looser(once, source, front, front_options, info["scores"], looser)
    info["renders"] = len(made)
    if shipped != source:
        if _level(once, image, source, info):
            looser["outcome"] = "kept: level photo"
            return source
        info.update(outcome="pitched", pitch=looser["pitch"], via="looser fit")
    return shipped


def level_photo(photo: np.ndarray, flat: np.ndarray) -> tuple[bool | None, list[tuple[int, int]]]:
    """Step 7 on the photo mask and the module's mask at elevation 0: (whether the photo shows the long low module
    level, [(height, width) of the photo mask box, of the module mask box]); None for an empty mask. Exact integers."""
    boxes = []
    for m in (photo, flat):
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            return None, boxes
        boxes.append((int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1))
    (hp, wp), (h0, w0) = boxes
    long_low = h0 * LEVEL_LONG.denominator < LEVEL_LONG.numerator * w0
    not_taller = hp * w0 * LEVEL_TALLER.denominator < LEVEL_TALLER.numerator * h0 * wp
    return long_low and not_taller, boxes


def _level(render: Render, image: bytes, source: str, info: dict) -> bool:
    """Step 7: whether a pitch of the second chance or of step 6 is dropped (False when LEVEL_LONG or LEVEL_TALLER is
    None); the photo mask of step 1 and the elevation-0 mask of step 2 again (the same bytes give the same masks; the
    fit renders come from the cache). What it measured goes to info["level"]."""
    if LEVEL_LONG is None or LEVEL_TALLER is None:
        return False
    photo = photo_mask(image)
    white, black = render(source, FIT_WHITE), render(source, FIT_BLACK)
    flat = coverage(tiles(white, len(ELEVATIONS), WORK, 0)[ELEVATIONS.index(0)],
                    tiles(black, len(ELEVATIONS), WORK, 0)[ELEVATIONS.index(0)])[0]
    level, boxes = level_photo(photo.mask, flat) if photo.mask is not None else (None, [])
    info["level"] = {"level": level, "boxes": boxes}
    return bool(level)


def _size_masks(render: Render, source: str) -> list[np.ndarray]:
    """Step 4's far-camera front and side masks of `source` (two renders)."""
    size_white = render(source, SIZE_WHITE)
    size_black = render(source, SIZE_BLACK)
    return [coverage(w, b)[0] for w, b in zip(tiles(size_white, 2, WORK, 0), tiles(size_black, 2, WORK, 0), strict=True)]


def _looser(render: Render, source: str, front: bytes, front_options: RenderOptions, scores: dict[int, Fraction],
            info: dict) -> str:
    """Step 6 on the scores of step 3 by elevation (0 among them): `source` pitched when the looser fit holds, else
    `source` unchanged; what it measured goes to info."""
    best, fit, gain, _ = best_elevation(scores)
    fires = (best >= MIN_ELEVATION and best in PITCH and (FIT_MIN is None or fit >= FIT_MIN)
             and (LOOSE_GAIN_MIN is None or gain >= LOOSE_GAIN_MIN))
    info.update(best=best, fit=fit, gain=gain, fires=fires)
    if not fires:
        info["outcome"] = "kept: rule does not fire"
        return source
    degrees = PITCH[best]
    info["pitch"] = degrees
    masks = None
    if LOW is not None:
        masks = _size_masks(render, source)
        ratio = size_ratio(*masks)
        info["height_ratio"] = ratio
        if ratio is None or (ratio >= LOW if LOW_STRICT else ratio > LOW):
            info["outcome"] = "kept: not low"
            return source
    turned = pitched_source(source, degrees)
    count = len(front_options.thetas)
    before = front_areas(front, count, front_options.img_size, front_options.gap)
    after = front_areas(render(turned, front_options), count, front_options.img_size, front_options.gap)
    if min(before) == 0:
        info["outcome"] = "kept: empty front view"
        return source
    area = sum((Fraction(a, b) for a, b in zip(after, before, strict=True)), Fraction(0)) / count
    info["area_ratio"] = area
    if LOOSE_AREA_CAP is not None and area > LOOSE_AREA_CAP:
        info["outcome"] = "kept: area cap"
        return source
    added = [gate for gate, outside in (("gain", GAIN_MIN is not None and gain < GAIN_MIN),
                                        ("area", AREA_CAP is not None and area > AREA_CAP)) if outside]
    if added and LOOSE_THIN is not None:  # a pitch that the gates of steps 3 and 5 would not make
        if masks is None:  # LOW is None: no size renders yet
            masks = _size_masks(render, source)
        thin = thin_ratio(*masks)
        info.update(added=added, thin=thin)
        if thin is None or thin < LOOSE_THIN:
            info["outcome"] = "kept: long thin"
            return source
    info["outcome"] = "pitched"
    return turned
