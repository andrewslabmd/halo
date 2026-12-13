from __future__ import annotations


def orient_plane(xy, axis, *, radiological):
    """Render a closest-RAS voxel plane without altering its source grid."""
    # Reverse rows for anterior-up axial or superior-up coronal/sagittal views.
    pixels = xy.T[::-1]
    return pixels[:, ::-1] if radiological and axis in (1, 2) else pixels
