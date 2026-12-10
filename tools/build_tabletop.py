"""Regenerate standalone, metre-scale USD props with Isaac Python."""
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import map_coordinates

OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "tabletop"


def surface(rings, bottom, top):
    """Join circular rows from the underside to the top. Weld the seam and poles."""
    rows, n, _ = rings.shape
    vertices = np.vstack([bottom, rings.reshape(-1, 3), top])
    grid = np.arange(rows * n).reshape(rows, n) + 1
    nxt = np.roll(grid, -1, axis=1)
    triangles = np.vstack([
        np.stack([np.zeros(n, int), nxt[0], grid[0]], axis=-1),
        np.stack([grid[:-1], nxt[:-1], grid[1:]], axis=-1).reshape(-1, 3),
        np.stack([nxt[:-1], nxt[1:], grid[1:]], axis=-1).reshape(-1, 3),
        np.stack([grid[-1], nxt[-1], np.full(n, len(vertices) - 1)], axis=-1),
    ])
    return vertices, triangles


def potato():
    rng = np.random.default_rng(374)
    lat = np.linspace(-np.pi / 2, np.pi / 2, 161)[1:-1, None]
    lon = np.arange(320) * (2 * np.pi / 320)
    x, y, z = np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    points, faces = surface(np.stack([x, y, z], axis=-1), [0, 0, -1], [0, 0, 1])
    # A fuller shoulder, tapered nose and a flattened resting patch.
    points = np.sign(points) * np.abs(points) ** .87
    x, y, z = points.T
    y *= 1 + .085*x - .052*np.cos(5*x)
    y += .085*x*x + .045*x
    z += .055*np.sin(4*x + y)
    points *= [45, 32, 26]

    def noise(spacing):
        field = rng.normal(size=(32, 32, 32))
        return map_coordinates(field, points.T / spacing + 16, mode="grid-wrap", order=3)

    broad, fine = noise(13), noise(3.6)
    pits = np.zeros(len(points))
    for center in points[rng.choice(len(points), 33, replace=False)]:
        radius = rng.uniform(1.0, 2.3)
        distance = (points - center) / [1.35, 1., 1.]
        pits += np.exp(-np.sum(distance**2, axis=1) / radius**2)
    points *= (1 + .029*broad + .009*fine - .049*pits)[:, None]
    points[:, 2] = np.maximum(points[:, 2], -21.5)
    points -= (points.max(axis=0) + points.min(axis=0)) / 2
    points *= [90., 63., 50.] / np.ptp(points, axis=0)
    # Sample pigment in 3D so the skin has no UV seam at the back or poles.
    grain = rng.normal(size=len(points))
    stain = np.maximum(0., noise(1.4) - 1.2)
    shade = .09*broad + .065*fine + .055*grain - .68*pits - .27*stain
    shade -= (rng.random(len(points)) < .012) * .58
    colors = [.84, .245, .035] * np.clip(1 + shade[:, None] * [1., 1.2, 1.4], .12, 1.22)
    return points, faces, colors


def plate():
    # Radial section in mm, running from the flat underside over the rolled
    # lip and back down the inside fillet to a 3 mm floor.
    profile = np.array([
        (58, 0), (62, .1), (65, .5), (68, 1.4), (71, 3), (74, 5.6), (76.5, 9),
        (78.4, 13.2), (79.5, 17), (79.7, 18.5), (79.5, 19), (78.8, 19.3),
        (78.1, 19), (77.8, 18.5), (77.4, 16), (76.4, 12.9), (74.7, 9.6),
        (72.1, 6.6), (69, 4.5), (66, 3.4), (63, 3), (57, 3),
    ])
    r, z = profile.T[:, :, None]
    angle = np.arange(432) * (2 * np.pi / 432)
    scallop = np.cos(36 * angle) * (z / 19.3)**3
    r = r + .32 * scallop
    rings = np.stack([r*np.cos(angle), r*np.sin(angle), z + .24*scallop], axis=-1)
    points, faces = surface(rings, [0, 0, 0], [0, 0, 3])
    return points, faces, (.145, .014, .005)


def duck():
    """Horizontal sections of a moulded rubber duck, facing the -Y axis."""
    angle = np.arange(160) * (2 * np.pi / 160)
    z = np.linspace(0., 44.99, 140)[:, None]
    # Blend the neck into the back and breast without a hard seam.
    center = -8.5 * np.clip((z - 11) / 11, 0, 1)

    def field(r):
        x, y = r*np.cos(angle), center + r*np.sin(angle)

        def oval(cx, cy, cz, a, b, c):
            return (np.sqrt(((x-cx)/a)**2 + ((y-cy)/b)**2 + ((z-cz)/c)**2) - 1) * min(a, b, c)

        def blend(a, b, width):
            return np.minimum(a, b) - np.maximum(width - np.abs(a-b), 0)**2 / (4*width)

        body = oval(0, 0, 10.5, 21, 25, 13.5)
        tail = oval(0, 17, 15 + .24*(y-17), 13.8, 11, 8)
        wing = oval(16.8, 1, 12 + .13*y, 6.3, 16, 7.6)
        wing = np.minimum(wing, oval(-16.8, 1, 12 + .13*y, 6.3, 16, 7.6))
        head = oval(0, -8.5, 31, 13.7, 14.2, 14)
        return blend(blend(blend(body, tail, 4), wing, 2.5), head, 5)

    lo, hi = np.zeros((len(z), len(angle))), np.full((len(z), len(angle)), 40.)
    for _ in range(21):
        mid = (lo + hi) / 2
        inside = field(mid) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    rings = np.stack([lo*np.cos(angle), center + lo*np.sin(angle), np.broadcast_to(z, lo.shape)], -1)
    # A second ring keeps the normals level across the flat patch underneath.
    rings = np.concatenate([rings[:1] * .96, rings])
    body, faces = surface(rings, [0, 0, 0], [0, -8.5, 45])
    parts = [(body, faces, (1., .72, .002))]

    def detail(origin, size, pigment, bend=0.):
        lat = np.linspace(-np.pi/2, np.pi/2, 24)[1:-1, None]
        lon = angle[::4]
        xyz = np.stack(np.broadcast_arrays(np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                                           np.sin(lat)), axis=-1)
        p, f = surface(xyz, [0, 0, -1], [0, 0, 1])
        p *= size
        p[:, 2] += bend * p[:, 0]**2
        parts.append((p + origin, f, pigment))

    for side in (-1, 1):
        detail([side*6.15, -21., 32.6], [1.55, 1.38, 1.78], (.003, .002, .001))
        detail([side*6.15 - .48, -22.13, 33.21], [.33, .28, .33], (.96, .98, 1.))
    detail([0, -22.65, 27.2], [7.25, 5.45, 1.85], (1., .205, .001), .026)
    detail([0, -22.65, 26.1], [6.93, 5.25, .62], (.31, .035, .001), .026)
    detail([0, -22.4, 25.6], [6.8, 5.05, 1.18], (1., .135, .001), .026)
    offsets = np.cumsum([0] + [len(p) for p, _, _ in parts[:-1]])
    points = np.vstack([p for p, _, _ in parts]) - [0, 0, 22.5]
    triangles = np.vstack([f + i for i, (_, f, _) in zip(offsets, parts, strict=True)])
    colors = np.vstack([np.broadcast_to(c, p.shape) for p, _, c in parts])
    return points, triangles, colors


def cup():
    """Revolve a closed wall section, including the annular foot and drain hole."""
    section = np.array([
        (10, 2), (10.3, 1.6), (11, 1.5), (26.5, 1.5), (27, .3), (27.5, 0),
        (29.3, 0), (30, .6), (30.6, 2), (31.6, 10), (32, 10.8), (32.5, 11.4),
        (44.6, 107.5), (45.5, 108), (46, 108.7), (45.9, 109.5), (45.3, 110),
        (44.1, 110), (43.5, 109.6), (43.25, 109), (31, 12.2), (30, 11.3),
        (29, 4.7), (28.4, 4), (27.4, 3.6), (12.2, 3.6), (11.7, 4.1),
        (10.5, 4.1), (10, 3.6),
    ])
    r, z = section.T[:, :, None]
    angle = np.arange(192) * (2*np.pi / 192)
    rings = np.stack([r*np.cos(angle), r*np.sin(angle), np.broadcast_to(z, (len(r), len(angle)))], -1)
    points = rings.reshape(-1, 3)
    a = np.arange(len(points)).reshape(rings.shape[:2])
    b = np.roll(a, -1, axis=1)
    c, d = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    faces = np.stack([a, b, c, b, d, c], -1).reshape(-1, 3)
    return points, faces, (.001, .305, .67)


def cup_print():
    """Two small, opposite racing motifs conform to the taper of the wall."""
    points, faces = [], []
    for side in [0, np.pi]:
        def strip(x, low, high):
            for i, u in enumerate(x):
                for h in [low[i], high[i]]:
                    r = 32.5 + (44.6 - 32.5) * (h - 11.4) / (107.5 - 11.4) + .075
                    t = side + np.pi + u/40
                    points.append([r*np.cos(t), r*np.sin(t), h])
                if i:
                    a = len(points) - 4
                    faces.extend([[a, a+2, a+1], [a+1, a+2, a+3]])
        for row in range(3):
            for col in range(9):
                if (row+col) % 2 == 0:
                    u = np.linspace(-25 + col*5, -20 + col*5, 6) + 1.2*row
                    h = 67 + 4.8*row + .17*u
                    strip(u, h, h+4.8)
        for i in range(2):
            t = np.linspace(0., 1., 65)
            u = -31 + 58*t + 5*i
            h = 64 - 6*i + 4*t - 13*np.sin(t*np.pi)
            strip(u, h, h + .15 + (5-i)*np.sin(t*np.pi))
    return np.array(points), np.array(faces), (.003, .009, .026)


def mesh_part(stage, name, part, data, roughness):
    points, faces, color = data
    points = points * .001
    mesh = UsdGeom.Mesh.Define(stage, f"/{name}/{part}")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype("f")))
    mesh.CreateExtentAttr([Gf.Vec3f(*p) for p in (points.min(0), points.max(0))])
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.zeros_like(points)
    cross = np.cross(b - a, c - a)
    for indices in faces.T:
        np.add.at(normals, indices, cross)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
    mesh.SetNormalsInterpolation("vertex")

    mat = UsdShade.Material.Define(stage, f"/{name}/{part}Material")
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Finish"))
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("roughness", types.Float).Set(roughness)
    diffuse = shader.CreateInput("diffuseColor", types.Color3f)
    if np.ndim(color) == 2:
        mesh.CreateDisplayColorPrimvar("vertex").Set(Vt.Vec3fArray.FromNumpy(color.astype("f")))
        reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Skin"))
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", types.String).Set("displayColor")
        diffuse.ConnectToSource(reader.CreateOutput("result", types.Float3))
    else:
        diffuse.Set(Gf.Vec3f(*color))
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(mat)
    return mesh, mat, binding


def rubber_bands(stage, points, mat):
    """Separate contact patches across the belly, wings, tail and head."""
    from scipy.spatial import ConvexHull
    # Use actual horizontal rings of the moulding as shared band boundaries.
    # Separate shapes let the finger pad load several compressed patches.
    rings = np.unique(points[:, 2])
    edges = [rings[np.argmin(abs(rings - (z - 22.5)))] for z in (0, 8, 12, 16, 21, 29, 45)]
    bands = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        pts = points[(points[:, 2] >= lo) & (points[:, 2] <= hi)] * .001
        hull = ConvexHull(pts)
        vertices, indices = np.unique(hull.simplices.ravel(), return_inverse=True)
        mesh = UsdGeom.Mesh.Define(stage, f"/Duck/Patch{i}")
        mesh.CreateVisibilityAttr("invisible")
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts[vertices].astype("f")))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(hull.simplices), 3))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype("i")))
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
        bands.append(prim)
    return bands


def write(name, data, roughness, mass=None):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/" + name).GetPrim()
    stage.SetDefaultPrim(root)
    mesh, mat, binding = mesh_part(stage, name, "Surface", data, roughness)
    if name == "Cup":
        mesh_part(stage, name, "Print", cup_print(), .37)
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(.95)
    physics.CreateDynamicFrictionAttr(.78)
    physics.CreateRestitutionAttr(.02)
    binding.Bind(mat, materialPurpose="physics")
    if name != "Duck":
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        collider = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    if mass:
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
        if name == "Duck":
            from cobot_sim.duck_grip import apply_rubber
            apply_rubber(root, rubber_bands(stage, data[0], mat), mat.GetPrim())
        else:
            collider.CreateApproximationAttr("convexHull")
    else:
        # A dynamic convex hull would seal the dish across the top.
        collider.CreateApproximationAttr("none")
    stage.GetRootLayer().Export(str(OUTPUT / f"{name.lower()}.usd"))


def write_duck_scene():
    """A portable tabletop without a dependency on the robot or reconstruction."""
    from pxr import UsdLux
    from cobot_sim.workbench import DUCK_LAYOUT, LAYOUTS, PROP_PAIRS, TABLE_CENTER_M, TABLE_SIZE_M

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    x, y, z = TABLE_CENTER_M
    width, depth = TABLE_SIZE_M
    table = UsdGeom.Cube.Define(stage, "/World/Table")
    table.CreateSizeAttr(1.)
    table.AddTranslateOp().Set((x, y, z - .03))
    table.AddScaleOp().Set((width, depth, .06))
    table.CreateDisplayColorAttr([(.22, .22, .22)])
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())

    # Gingham from intersecting dark and light threads, one square per quad.
    nx, ny = round(width/.007), round(depth/.007)
    grid = np.indices((nx+1, ny+1)).reshape(2, -1).T
    xy = (grid / [nx, ny] - .5) * [width, depth] + [x, y]
    corners = np.arange(len(grid)).reshape(nx+1, ny+1)[:-1, :-1].ravel()
    indices = corners[:, None] + [0, ny+1, ny+2, 1]
    colors = np.array([.052, .265, .78])[(grid[corners] % 2).sum(axis=1)]
    cloth = UsdGeom.Mesh.Define(stage, "/World/Gingham")
    cloth.CreateSubdivisionSchemeAttr("none")
    cloth.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.column_stack([xy, np.full(len(grid), z+.00005)]).astype("f")))
    cloth.CreateFaceVertexCountsAttr(Vt.IntArray(len(corners), 4))
    cloth.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.ravel().astype("i")))
    cloth.CreateDisplayColorPrimvar("uniform").Set(Vt.Vec3fArray.FromNumpy(np.repeat(colors[:, None], 3, axis=1).astype("f")))

    duck, cup = LAYOUTS[DUCK_LAYOUT]
    for name, pos in [("Duck", (*duck, z + PROP_PAIRS[DUCK_LAYOUT].half_height)), ("Cup", (*cup, z))]:
        prop = UsdGeom.Xform.Define(stage, "/World/" + name)
        prop.GetPrim().GetReferences().AddReference(str(OUTPUT / f"{name.lower()}.usd"))
        prop.AddTranslateOp().Set(pos)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500.)
    for name, eye, aim, up, aperture in [
        ("Side", (.261, .067, 1.005), (.57, .025, .807), (0, 0, 1), 29.),
        ("Above", (.572, .04, 1.49), (.572, .04, .76), (1, 0, 0), 15.),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(eye, aim, up).GetInverse())
        cam.CreateHorizontalApertureAttr(aperture)
        cam.CreateVerticalApertureAttr(.75*aperture)
        cam.CreateFocalLengthAttr(24.)
        cam.CreateClippingRangeAttr((.01, 10.))
    stage.Flatten(addSourceFileComment=False).Export(str(OUTPUT / "duck_cup_scene.usd"))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(OUTPUT.parents[1]))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write("Potato", potato(), .69, mass=.145)
    write("Plate", plate(), .21)
    write("Duck", duck(), .41, mass=.038)
    write("Cup", cup(), .26)
    write_duck_scene()
