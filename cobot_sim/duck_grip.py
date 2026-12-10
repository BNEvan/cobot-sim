"""Horizontal pick and compliant rubber contact parameters, in SI units."""
import numpy as np
from scipy.spatial.transform import Rotation

from .bimanual import JAW, TCP

# Effective contact parameters for a hollow rubber shell. The rigid core
# carries mass and inertia; the contact patch can compress, slip and twist.
RUBBER = dict(static_friction=1.5, dynamic_friction=1.2, stiffness=2200.,
              damping=9., patch_radius=.012, min_patch_radius=.005,
              angular_damping=2.)
GRASP_HEIGHT = .0215
HOLD_GAP = .037
GRIP_LIMITS = dict(max_slip_mm=1., max_twist_deg=2.)


# Use the open pad envelope throughout approach and closure, so that a
# changing finger gap cannot itself steer the wrist during the pinch.
_PAD = JAW + [.075 / 2, 0., 0.]
OPEN_PADS = np.vstack([_PAD, _PAD * [-1., 1., 1.]]) - TCP


def table_edge_error(actual, wrist, height):
    """Prefer a table-parallel pinch, trading rotation against wrist travel."""
    # Table near edge runs along world Y. Only compare the jaw axis projected
    # onto the tabletop. The tool can pitch and roll to reach the object.
    jaw, _, approach = actual.as_matrix().T
    yaw = np.arctan2(-jaw[0], jaw[1])
    # Near the tabletop, tilting puts one finger closer to the surface.
    low = np.clip((.10 - height) / .075, 0., 1.)
    return np.array([.075 * yaw, .020 * wrist, (.020 + .045 * low) * approach[0],
                     (.055 + .040 * low) * approach[1]])


def pad_clearance(actual, height):
    return height + actual.apply(OPEN_PADS)[:, 2].min()


def grip_failure(metrics):
    for name, limit in GRIP_LIMITS.items():
        if not np.isfinite(metrics[name]) or metrics[name] > limit:
            return "duck_" + name
    return None


def apply_rubber(root, surfaces, material):
    from pxr import Sdf, UsdPhysics

    def properties(prim, schema, prefix, **values):
        # The asset builder also runs with standalone usd-core, without Kit.
        prim.AddAppliedSchema(schema)
        for key, value in values.items():
            kind = Sdf.ValueTypeNames.Token if isinstance(value, str) else Sdf.ValueTypeNames.Float
            prim.CreateAttribute(prefix + ":" + key, kind, custom=False).Set(value)

    mat = UsdPhysics.MaterialAPI.Apply(material)
    mat.CreateStaticFrictionAttr(RUBBER["static_friction"])
    mat.CreateDynamicFrictionAttr(RUBBER["dynamic_friction"])
    mat.CreateRestitutionAttr(0.)
    properties(material, "PhysxMaterialAPI", "physxMaterial",
               compliantContactStiffness=RUBBER["stiffness"], compliantContactDamping=RUBBER["damping"],
               frictionCombineMode="max")
    for surface in surfaces:
        properties(surface, "PhysxCollisionAPI", "physxCollision",
                   torsionalPatchRadius=RUBBER["patch_radius"], minTorsionalPatchRadius=RUBBER["min_patch_radius"])
    properties(root, "PhysxRigidBodyAPI", "physxRigidBody", angularDamping=RUBBER["angular_damping"])


def grip_metrics(arm, qpos, poses, phases):
    """Measure relative motion from the start of lifting up to finger opening."""
    phases = np.asarray(phases)
    grip = np.flatnonzero(phases == "grip")
    lift = np.flatnonzero(phases == "lift")
    release = np.flatnonzero(phases == "release")
    if not len(grip) or not len(lift) or grip[-1] >= lift[0]:
        raise ValueError("Missing grip or lift")
    # Observations precede their commands. The first release observation
    # still has the gripper closed. "open" refers only to the other hand.
    stop = release[0] + 1 if len(release) else len(phases)
    ids = np.arange(grip[-1], stop)
    fk = [arm.fk(qpos[i, :6]) for i in ids]
    rot = Rotation.concatenate([r for _, r, _ in fk])
    rel = rot.inv() * Rotation.from_quat(poses[ids, 3:])
    offset = rot.inv().apply(poses[ids, :3] - np.array([p for p, _, _ in fk]))
    drift = np.linalg.norm(offset - offset[0], axis=1)
    angle = np.rad2deg((rel[0].inv() * rel).magnitude())
    axes = rot.apply([1., 0., 0.])
    yaw = np.degrees(np.arctan2(-axes[:, 0], axes[:, 1]))
    errors = abs((yaw + 90.) % 180. - 90.)
    tilt = np.degrees(np.arccos(np.clip(-rot[0].as_matrix()[2, 2], -1, 1)))
    return dict(max_slip_mm=float(drift.max() * 1000), max_twist_deg=float(angle.max()),
                wrist_yaw_deg=float(yaw[0]), grip_axis_deg=float(errors[0]), grip_tilt_deg=float(tilt), max_axis_deg=float(errors.max()))
