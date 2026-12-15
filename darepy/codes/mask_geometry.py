"""Detector regions shared by interactive selection and command-line reduction.

Coordinates use the image display convention: x is column, y is row, and
integer coordinates are pixel centres. Legacy [ymin, ymax, xmin, xmax]
rectangles retain their exclusive upper bounds (NumPy slicing).
"""
from collections.abc import Mapping

import numpy as np
from matplotlib.path import Path


def region_mask(shape, region):
    """Return selected pixels for one region or a named collection of regions."""
    if isinstance(region, str):
        region = [float(v) for v in region.split(',')]
    if not isinstance(region, Mapping):
        values = np.asarray(region, dtype=float)
        if values.shape != (4,) or not np.all(np.isfinite(values)):
            raise ValueError('Rectangle needs [ymin, ymax, xmin, xmax].')
        y0, y1, x0, x1 = values.astype(int)
        mask = np.zeros(shape, dtype=bool)
        mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        return mask
    if 'shape' not in region:
        mask = np.zeros(shape, dtype=bool)
        for item in region.values():
            mask |= region_mask(shape, item)
        return mask
    kind = region['shape']
    if kind == 'rectangle':
        return region_mask(shape, region['bounds'])
    yy, xx = np.indices(shape, dtype=float)
    if kind in ('circle', 'ellipse'):
        cx, cy = region['center']
        rx, ry = ([region['radius']] * 2 if kind == 'circle' else region['radii'])
        if not np.all(np.isfinite([cx, cy, rx, ry])) or min(rx, ry) <= 0:
            raise ValueError('Circle/ellipse requires finite centre and positive radii.')
        angle = np.deg2rad(float(region.get('angle', 0)))
        dx, dy = xx - cx, yy - cy
        u = dx * np.cos(angle) + dy * np.sin(angle)
        v = -dx * np.sin(angle) + dy * np.cos(angle)
        return (u / rx)**2 + (v / ry)**2 <= 1
    if kind == 'polygon':
        vertices = np.asarray(region['vertices'], dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3 or not np.all(np.isfinite(vertices)):
            raise ValueError('Polygon needs at least three finite [x, y] vertices.')
        # Explicitly close the path without discarding the last supplied vertex.
        path = Path(np.vstack([vertices, vertices[0]]))
        return path.contains_points(np.column_stack([xx.ravel(), yy.ravel()]), radius=1e-9).reshape(shape)
    raise ValueError(f'Unknown detector region shape: {kind}')


def fit_ring_center(points):
    """Least-squares circle through three or more well-spaced ring points."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.all(np.isfinite(points)):
        raise ValueError('Select at least three points around the same ring.')
    origin = points.mean(axis=0)
    xy = points - origin
    matrix = np.column_stack([2 * xy, np.ones(len(xy))])
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, (xy**2).sum(axis=1), rcond=None)
    if rank < 3:
        raise ValueError('Ring points must not lie on one straight line.')
    from scipy.optimize import least_squares
    initial = np.r_[coefficients[:2], np.sqrt(coefficients[2] + sum(coefficients[:2]**2))]
    fitted = least_squares(lambda p: np.hypot(xy[:, 0]-p[0], xy[:, 1]-p[1])-p[2], initial).x
    center = fitted[:2] + origin
    return float(center[0]), float(center[1]), float(fitted[2])


def intensity_center(image, region):
    """Raw-count centroid inside a region, excluding non-finite pixels.

    A local median baseline is removed to limit a uniform background's pull
    towards the ROI centre. This is intended for a direct beam, not a ring.
    """
    image = np.asarray(image, dtype=float)
    valid = region_mask(image.shape, region) & np.isfinite(image)
    if not valid.any():
        raise ValueError('The selected region contains no valid pixels.')
    weights = np.where(valid, np.maximum(image - np.median(image[valid]), 0), 0)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('No beam signal above the local median in this region.')
    yy, xx = np.indices(image.shape)
    return float((xx * weights).sum() / total), float((yy * weights).sum() / total)
