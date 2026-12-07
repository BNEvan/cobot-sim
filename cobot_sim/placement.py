"""Placement measurements shared by Isaac Lab, episode reports and the console."""

POLICY_SECONDS = 60


def placement_masks(offset, extent, half_width, settled):
    """Coordinate-wise checks on the tabletop, including the rotated footprint."""
    center = (offset <= half_width).all(axis=1)
    full = (offset + extent <= half_width).all(axis=1)
    return settled & center, settled & full


def placement_summary(rows):
    # Like success_rate, both rates use all attempted episodes as denominator.
    n = len(rows)
    center = sum(bool(r.get("center_success")) for r in rows)
    full = sum(bool(r.get("full_success")) for r in rows)
    return dict(attempts=n, center_successes=center, full_successes=full,
                center_success_rate=center / n if n else None,
                full_success_rate=full / n if n else None)
