"""Stylized seated four-armed statue on a rock, built from signed-distance shapes.
Units: mm. Z up, figure faces -Y. Viewer's right = +X."""
import sys, numpy as np
np.seterr(all="ignore")

RES = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
OUT = sys.argv[2] if len(sys.argv) > 2 else "statue"

V = lambda *a: np.array(a, dtype=np.float32)

# ---------------- primitive SDFs (operate on (N,3) arrays) ----------------
def dot(a, b): return np.sum(a * b, axis=-1)

def sphere(c, r):
    c = V(*c)
    return (lambda p: np.linalg.norm(p - c, axis=1) - r), (c - r, c + r)

def rot(ax, ay, az):
    ax, ay, az = np.radians([ax, ay, az])
    Rx = np.array([[1,0,0],[0,np.cos(ax),-np.sin(ax)],[0,np.sin(ax),np.cos(ax)]])
    Ry = np.array([[np.cos(ay),0,np.sin(ay)],[0,1,0],[-np.sin(ay),0,np.cos(ay)]])
    Rz = np.array([[np.cos(az),-np.sin(az),0],[np.sin(az),np.cos(az),0],[0,0,1]])
    return (Rz @ Ry @ Rx).astype(np.float32)

def ellipsoid(c, r, angles=(0,0,0)):
    c = V(*c); r = V(*r); R = rot(*angles)
    def f(p):
        q = (p - c) @ R          # into local frame
        k0 = np.linalg.norm(q / r, axis=1)
        k1 = np.linalg.norm(q / (r * r), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)
    m = r.max()
    return f, (c - m, c + m)

def cone(a, b, r1, r2):
    """Tapered capsule (round cone) from a (radius r1) to b (radius r2)."""
    a = V(*a); b = V(*b)
    ba = b - a; l2 = float(ba @ ba); rr = r1 - r2; a2 = l2 - rr * rr; il2 = 1.0 / l2
    def f(p):
        pa = p - a
        y = pa @ ba; z = y - l2
        w = pa * l2 - y[:, None] * ba
        x2 = dot(w, w); y2 = y * y * l2; z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        d3 = (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + y * rr) * il2 - r1
        d1 = np.sqrt(x2 + z2) * il2 - r2
        d2 = np.sqrt(x2 + y2) * il2 - r1
        return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))
    m = max(r1, r2)
    return f, (np.minimum(a, b) - m, np.maximum(a, b) + m)

def torus(c, R, r, angles=(0,0,0)):
    c = V(*c); M = rot(*angles)
    def f(p):
        q = (p - c) @ M
        qx = np.sqrt(q[:, 0]**2 + q[:, 1]**2) - R
        return np.sqrt(qx**2 + q[:, 2]**2) - r
    m = R + r
    return f, (c - m, c + m)

def rbox(c, h, rad, angles=(0,0,0)):
    c = V(*c); h = V(*h); M = rot(*angles)
    def f(p):
        q = np.abs((p - c) @ M) - h + rad
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - rad
    m = np.linalg.norm(h)
    return f, (c - m, c + m)

def rock_tier(c, rx, ry, z0, z1, seed, n=11, jitter=0.18, bevel=2.0):
    """Faceted rock slab: polygon with random radii, extruded in z, bevelled."""
    rng = np.random.default_rng(seed)
    ang = np.sort(rng.uniform(0, 2*np.pi, n)); ang[0] = 0
    rad = 1 + rng.uniform(-jitter, jitter, n)
    ang = np.append(ang, 2*np.pi); rad = np.append(rad, rad[0])
    c = V(*c)
    def f(p):
        dx = (p[:, 0] - c[0]) / rx; dy = (p[:, 1] - c[1]) / ry
        th = np.mod(np.arctan2(dy, dx), 2*np.pi)
        Rt = np.interp(th, ang, rad)
        rho = np.sqrt(dx*dx + dy*dy)
        dr = (rho - Rt) * min(rx, ry)
        zc = (z0 + z1) / 2; hz = (z1 - z0) / 2
        dz = np.abs(p[:, 2] - zc) - hz
        q0 = np.maximum(dr + bevel, 0); q1 = np.maximum(dz + bevel, 0)
        d = np.sqrt(q0*q0 + q1*q1) + np.minimum(np.maximum(dr, dz) + bevel, 0) - bevel
        # chiselled surface noise
        n_ = (np.sin(p[:, 0]*0.55 + 1.3*np.sin(p[:, 2]*0.4)) * np.sin(p[:, 1]*0.6 + p[:, 2]*0.3)
              + 0.5*np.sin(p[:, 0]*1.3 - p[:, 1]*1.1 + p[:, 2]*0.9))
        return d + 0.55 * n_
    m = max(rx, ry) * (1 + jitter)
    return f, (V(c[0]-m, c[1]-m, z0-1), V(c[0]+m, c[1]+m, z1+1))

def rock(c, radii, seed, n=16, jit=0.12, flat_top=None, flat_bot=None, zmax=None):
    """Convex faceted boulder: intersection of random planes, scaled per axis."""
    rng = np.random.default_rng(seed)
    N = rng.normal(size=(n, 3))
    if zmax is not None: N[:, 2] = np.clip(N[:, 2], -zmax, zmax) * np.linalg.norm(N[:, :2], axis=1)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    D = 1 + rng.uniform(-jit, jit, n)
    c = V(*c); r = V(*radii); s = float(r.min())
    def f(p):
        q = (p - c) / r
        d = (q @ N.T.astype(np.float32) - D).max(axis=1) * s
        if flat_top is not None: d = np.maximum(d, p[:, 2] - flat_top)
        if flat_bot is not None: d = np.maximum(d, flat_bot - p[:, 2])
        return d
    m = r * 1.3
    return f, (c - m, c + m)

def drum_half(a, b, ra, rb):
    """Flat-capped tapered cylinder from a (radius ra) to b (radius rb)."""
    a = V(*a); b = V(*b); ax = b - a; L = float(np.linalg.norm(ax)); ax /= L
    def f(p):
        pa = p - a; t = pa @ ax
        rho = np.linalg.norm(pa - t[:, None] * ax, axis=1)
        rt = ra + (rb - ra) * np.clip(t / L, 0, 1)
        return np.maximum(rho - rt, np.abs(t - L/2) - L/2)
    m = max(ra, rb)
    return f, (np.minimum(a, b) - m, np.maximum(a, b) + m)

def curve(pts, r0, r1):
    """Chain of round cones along points, radius tapering r0->r1."""
    pts = [np.asarray(q, dtype=np.float32) for q in pts]
    rs = np.linspace(r0, r1, len(pts))
    return [cone(pts[i], pts[i+1], rs[i], rs[i+1]) for i in range(len(pts)-1)]

# ---------------- scene ----------------
parts = []   # (fn, bbox, smoothness k)
def add(prim, k=1.5):
    if isinstance(prim, list):
        for p_ in prim: parts.append((p_[0], p_[1], k))
    else:
        parts.append((prim[0], prim[1], k))

# --- rock base: stacked faceted boulders ---
add(rock((0, 0, 5), (52, 44, 14), seed=1, n=22, jit=0.05, flat_bot=0, flat_top=11, zmax=0.35), 1.5)
add(rock((-3, -1, 15), (44, 36, 14), seed=2, n=20, jit=0.06, flat_bot=6, flat_top=22, zmax=0.4), 1.5)
add(rock((-3, 2, 30), (34, 26, 20), seed=3, n=18, jit=0.06, flat_bot=18, flat_top=40, zmax=0.4), 1.5)
rng_b = np.random.default_rng(9)
for c, r in [((-32, -26, 13), (9, 7, 7)), ((18, -36, 10), (10, 6, 6)), ((40, -10, 17), (8, 10, 7)),
             ((-42, 8, 15), (8, 9, 7)), ((6, -29, 27), (11, 5, 6)), ((-20, -27, 25), (8, 5, 7)),
             ((30, 14, 24), (9, 8, 8)), ((-25, 20, 26), (10, 7, 8)), ((44, 18, 9), (8, 8, 6)),
             ((-8, -40, 6), (9, 6, 5))]:
    add(rock(c, r, seed=int(rng_b.integers(1e6)), n=12, jit=0.15), 1.2)

# --- torso ---
add(ellipsoid((0, 3, 47), (12, 9, 6)), 3)                       # pelvis
add(ellipsoid((0, 2, 56), (9.5, 6.5, 8)), 4)                    # abdomen
add(ellipsoid((0, 2.5, 67), (13, 7.5, 8), (8, 0, 0)), 4)        # chest
add(ellipsoid((-5.5, -2.8, 67), (5.5, 3, 4)), 2)                # pecs
add(ellipsoid((5.5, -2.8, 67), (5.5, 3, 4)), 2)
add(cone((-14, 3, 72), (14, 3, 72), 5.2, 5.2), 4)               # shoulder girdle
add(cone((0, 3, 74), (1, 2, 81), 4, 3.6), 2.5)                  # neck

# --- head (tilted up, turned toward his raised hand) ---
HC = (1.5, 0.5, 86)
add(ellipsoid(HC, (6.2, 7.0, 7.8), (-18, 0, 12)), 2)            # skull/face
add(ellipsoid((2.0, -2.8, 82.0), (3.8, 3.2, 2.6), (-18, 0, 12)), 1.5)  # jaw/chin
add(ellipsoid((1.8, -4.6, 89.3), (4.2, 1.4, 1.0), (-18, 0, 12)), 0.8)  # brow
add(cone((1.9, -5.6, 88.0), (2.2, -6.6, 85.6), 0.7, 1.0), 0.5)  # nose
add(ellipsoid((1.3, 3, 90.5), (6, 6.2, 4.5)), 2)                      # hair mass top
add(sphere((1, 3.2, 95.0), 3.4), 2.0)                             # top-knot bun
add(ellipsoid((1, 7, 86), (8.5, 4.5, 10)), 3)                   # hair at back
for s in (-1, 1):                                               # earrings
    add(torus((1.5 + s*5.8, 0.5, 82.5), 1.4, 0.55, (0, 90, 0)), 0.3)

# crescent moon on the left of the bun (viewer's left)
mc = V(-4.2, 0.5, 95.0)
def moon(p):
    q = p - mc
    disc = np.sqrt(q[:, 0]**2 + q[:, 2]**2) - 3.4
    cut = np.sqrt((q[:, 0] - 1.6)**2 + (q[:, 2] - 1.2)**2) - 3.0
    slab = np.abs(q[:, 1]) - 0.9
    return np.maximum(np.maximum(disc, -cut), slab)
add((moon, (mc - 4, mc + 4)), 0.4)

# flowing hair locks fanned out behind the head
rng = np.random.default_rng(5)
for i, ang in enumerate(np.linspace(-80, 85, 13)):
    a = np.radians(ang)
    d = np.array([np.sin(a), 0, np.cos(a)])       # outward in XZ plane
    n_ = np.array([np.cos(a), 0, -np.sin(a)])     # perpendicular (for wave)
    L = rng.uniform(17, 24) * (0.75 if abs(ang) > 60 else 1.0)
    start = np.array([1.3, 8.0, 89.0]) + d * 5
    pts = []
    for t in np.linspace(0, 1, 7):
        w = np.sin(t * 2.6 * np.pi + i) * 2.6 * t
        y = 8.0 + 3.0 * t + rng.uniform(-0.5, 0.5)
        q = start + d * L * t + n_ * w; q[1] = y
        pts.append(q)
    add(curve(pts, 2.6, 1.05), 1.8)

# --- cobra coiled round the neck, hood rising over his right shoulder ---
add(torus((0.8, 1.5, 76.5), 7.2, 1.9, (12, -6, 0)), 1.2)
add(curve([(-6.5, -2.5, 74.5), (-8.5, -3.5, 77.5), (-9.0, -3.0, 81.5), (-8.6, -2.5, 84)], 1.8, 1.6), 1)
add(ellipsoid((-8.7, -2.3, 85.2), (3.2, 1.3, 3.8), (0, 0, 10)), 0.8)   # hood
add(ellipsoid((-8.4, -3.6, 88.2), (1.3, 1.8, 1.0)), 0.6)               # head

# --- rudraksha bead necklaces ---
for drop, r_bead, n_b in [(10, 1.15, 23), (19, 1.2, 31)]:
    for t in np.linspace(-1, 1, n_b):
        x = t * 9.5
        z = 74 - drop * (1 - t * t)
        y = -4.2 - 3.0 * (1 - t * t) + (2.5 if drop > 12 and abs(t) < 0.45 else 0) * 0 \
            + (0.0 if z > 60 else 2.2)
        # sit on body surface: chest bulges more than belly
        y = -6.3 + 2.8 * abs(t) if z > 62 else -4.8 + 1.5 * abs(t)
        add(sphere((x, y, z), r_bead), 0.4)

# --- loin cloth / tiger skin wrap ---
add(ellipsoid((0, -1, 46), (15, 12, 5.5)), 3)
add(ellipsoid((-6, -21, 40), (9, 5, 2.5)), 2)

# --- legs ---
# his right leg (viewer's left): folded flat, crossed in front
add(curve([(-6, 1, 45), (-17, -9, 44.5), (-25, -17, 44)], 6.5, 5.0), 3)       # thigh
add(curve([(-25, -17, 43.5), (-13, -20, 42.5), (0, -19, 42)], 4.6, 3.0), 2.5)  # shin
add(ellipsoid((5, -17, 42.5), (5.5, 3.2, 2.2), (0, 0, 20)), 1.5)              # foot
add(sphere((-25.5, -17.5, 45), 5.2), 1.5)                                     # knee
# his left leg (viewer's right): knee raised, foot down on lower rock
add(curve([(7, 2, 45), (17, -6, 55), (24, -12, 63)], 6.3, 5.0), 3)            # thigh
add(sphere((24.5, -13, 63.5), 5.0), 1.5)                                      # knee
add(curve([(25, -14, 61), (26.5, -18, 42), (27, -20, 27)], 4.6, 2.9), 2.5)    # shin
add(ellipsoid((27.3, -24, 24.0), (3.6, 7, 2.4), (6, 0, -6)), 1.5)            # foot
add(torus((27.0, -19.8, 30), 3.6, 1.0, (8, 0, 0)), 0.4)                       # anklet

# --- arms ---
# lower right arm (viewer's left): hand resting on folded knee
add(curve([(-14, 3, 71), (-21, 1, 60), (-23, -4, 51)], 4.6, 3.6), 2.5)
add(curve([(-23, -4, 51), (-24, -12, 49), (-24, -17, 50.5)], 3.6, 2.7), 2)
add(ellipsoid((-24, -20, 50), (4.0, 4.6, 1.8), (-10, 0, 0)), 1.2)             # hand on knee
add(torus((-23.8, -13.5, 49.8), 3.1, 0.9, (80, 0, 0)), 0.3)                    # bracelet
add(torus((-18.5, 1.5, 63), 4.4, 0.9, (0, 30, 0)), 0.3)                        # armband

# upper right arm (viewer's left): gripping the trident
add(curve([(-13, 4, 73), (-24, 6, 70), (-31, 2, 66)], 4.6, 3.6), 2.5)
add(curve([(-31, 2, 66), (-36, -1, 70), (-39, -2.5, 75)], 3.6, 2.8), 2)
add(ellipsoid((-40, -3, 76.5), (3.4, 3.2, 4.2)), 1.2)                         # fist
add(torus((-37, -1.5, 72.5), 3.0, 0.9, (0, 55, 0)), 0.3)

# upper left arm (viewer's right): raised high, palm open
add(curve([(13, 4, 73), (21, 5, 82), (25, 4, 92)], 4.6, 3.6), 2.5)
add(curve([(25, 4, 92), (27, 3, 100), (28, 2, 106)], 3.6, 2.7), 2)
add(ellipsoid((28.5, 1.5, 110), (2.2, 4.0, 4.6), (0, -10, 0)), 1.2)          # palm
for i, dx in enumerate((-1.0, 0.0, 1.0)):                                     # fingers
    add(cone((28.5 + dx*0.6, 1.5 + dx*2.2, 113.5), (28.8 + dx*0.8, 1.2 + dx*2.6, 118.5), 1.0, 0.8), 0.4)
add(cone((28.2, -2.0, 110), (28.0, -4.5, 113), 1.0, 0.85), 0.4)               # thumb
add(torus((27.1, 3, 101.5), 3.0, 0.9, (0, -10, 0)), 0.3)
add(torus((22.5, 4.5, 86), 4.4, 0.9, (0, -25, 0)), 0.3)

# lower left arm (viewer's right): holding the damaru drum
add(curve([(13, 3, 70), (25, 1, 64), (32, -3, 63)], 4.6, 3.6), 2.5)
add(curve([(32, -3, 63), (37, -5, 68), (39, -6, 73)], 3.6, 2.7), 2)
add(ellipsoid((39.5, -6.5, 75.5), (3.2, 3.4, 3.6)), 1.2)                      # fist
add(torus((37.5, -5.5, 70), 3.0, 0.9, (0, -40, 0)), 0.3)
dc = np.array([41.5, -7.5, 80.5]); dax = np.array([0.55, -0.25, 0.8]); dax /= np.linalg.norm(dax)
add(drum_half(dc + dax*5.5, dc, 4.4, 1.7), 0.5)                                 # hourglass drum
add(drum_half(dc - dax*5.5, dc, 4.4, 1.7), 0.5)
add(torus(tuple(dc), 1.9, 0.7, (0, -40, 0)), 0.3)

# --- trident with a snake winding up the shaft ---
TX, TY = -40.5, -3.0
add(cone((TX, TY, 19), (TX, TY, 124), 1.7, 1.6), 0.6)                         # shaft
add(sphere((TX, TY, 119), 2.4), 0.8)                                          # collar
add(cone((TX, TY, 122), (TX, TY, 144), 2.4, 0.9), 0.8)                        # centre blade
for s in (-1, 1):                                                             # side prongs
    add(curve([(TX, TY, 122), (TX + s*5.5, TY, 122.5), (TX + s*8.5, TY, 127),
               (TX + s*9.0, TY, 133), (TX + s*8.0, TY, 139)], 1.8, 0.95), 0.8)
add(torus((TX, TY, 113), 2.3, 0.9, (0, 0, 0)), 0.3)                           # binding
heli = [(TX + 3.3*np.cos(t), TY + 3.3*np.sin(t), 30 + t*3.6) for t in np.linspace(0, 4*np.pi*1.05, 40)]
add(curve(heli, 1.2, 1.35), 0.5)
top = np.array(heli[-1])
add(curve([top, top + (1.5, -2.2, 3.0), top + (2.6, -3.5, 7.0)], 1.35, 1.2), 0.5)
add(ellipsoid(top + (2.8, -3.7, 8.8), (2.4, 1.0, 2.8), (0, 0, -30)), 0.5)      # hood

# ---------------- evaluate ----------------
lo = np.array([-68, -56, 0.0]); hi = np.array([68, 52, 150.0])
lo -= 2 * RES; hi += 2 * RES
lo += 0.37 * RES
nx, ny, nz = (np.ceil((hi - lo) / RES)).astype(int) + 1
xs = lo[0] + np.arange(nx) * RES; ys = lo[1] + np.arange(ny) * RES; zs = lo[2] + np.arange(nz) * RES
print(f"grid {nx}x{ny}x{nz} = {nx*ny*nz/1e6:.1f}M, {len(parts)} parts", flush=True)

def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)

field = np.full((nx, ny, nz), 50.0, dtype=np.float32)
for fn, (bl, bh), k in parts:
    pad = k + 2 * RES + 1
    i0 = np.searchsorted(xs, bl[0] - pad); i1 = np.searchsorted(xs, bh[0] + pad)
    j0 = np.searchsorted(ys, bl[1] - pad); j1 = np.searchsorted(ys, bh[1] + pad)
    k0 = np.searchsorted(zs, bl[2] - pad); k1 = np.searchsorted(zs, bh[2] + pad)
    if i1 <= i0 or j1 <= j0 or k1 <= k0: continue
    X, Y, Z = np.meshgrid(xs[i0:i1], ys[j0:j1], zs[k0:k1], indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32)
    d = fn(P).reshape(X.shape).astype(np.float32)
    sub = field[i0:i1, j0:j1, k0:k1]
    field[i0:i1, j0:j1, k0:k1] = smin(sub, d, k)

# flat bottom at z = 0
print('nan', np.isnan(field).sum())
field = np.maximum(field, -zs[None, None, :].astype(np.float32))
for sl in [(0,), (-1,)]:
    field[sl[0]] = 1.0; field[:, sl[0]] = 1.0; field[:, :, sl[0]] = 1.0

from skimage import measure
import trimesh
verts, faces, _, _ = measure.marching_cubes(field, 0.0, spacing=(RES, RES, RES))
verts += lo
mesh = trimesh.Trimesh(verts, faces, process=True)
comps = mesh.split(only_watertight=False)
for c in sorted(comps, key=lambda c: -len(c.faces))[:4]:
    print('comp', len(c.faces), c.is_watertight, np.round(c.bounds, 1).tolist())
print('raw watertight', mesh.is_watertight, 'degenerate', (mesh.area_faces < 1e-9).sum())
mesh = max(comps, key=lambda m: m.volume if m.is_watertight else len(m.faces))
mesh.fix_normals()
print(f"pieces {len(comps)}, faces {len(mesh.faces)}, watertight {mesh.is_watertight}, "
      f"volume {mesh.volume/1000:.1f} cm3, extents {np.round(mesh.extents,1)}")
mesh.export(OUT + ".stl")
np.save(OUT + "_v.npy", mesh.vertices.astype(np.float32)); np.save(OUT + "_f.npy", mesh.faces)
