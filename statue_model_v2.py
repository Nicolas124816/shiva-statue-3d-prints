"""Seated four-armed statue on a rock, v2: sculpted face, hands, layered hair, anatomy.
Built from signed-distance shapes. Model units ~ mm of a ~128 mm tall piece; Z up, figure faces -Y.

usage: statue2.py VARIANT RES OUT      VARIANT = big (20 cm detail) | small (5 cm, chunky)"""
import sys, time, numpy as np
np.seterr(all="ignore")

VAR = sys.argv[1] if len(sys.argv) > 1 else "big"
RES = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
OUT = sys.argv[3] if len(sys.argv) > 3 else "v2"
BIG = VAR == "big"
# smallest allowed radius (model units). small: 5 cm print is 0.39x -> 1.6 model ~ 1.25 mm thick.
MINR = 0.62 if BIG else 1.6
FIG_DZ = -18.0            # figure + held objects dropped onto the lower rock

V = lambda *a: np.array(a, dtype=np.float32)
def nrm(v): v = np.asarray(v, dtype=np.float32); return v / np.linalg.norm(v)
def R_(r): return max(float(r), MINR)

# ---------------------------------------------------------------- primitives
def rot(ax, ay, az):
    ax, ay, az = np.radians([ax, ay, az])
    Rx = np.array([[1,0,0],[0,np.cos(ax),-np.sin(ax)],[0,np.sin(ax),np.cos(ax)]])
    Ry = np.array([[np.cos(ay),0,np.sin(ay)],[0,1,0],[-np.sin(ay),0,np.cos(ay)]])
    Rz = np.array([[np.cos(az),-np.sin(az),0],[np.sin(az),np.cos(az),0],[0,0,1]])
    return (Rz @ Ry @ Rx).astype(np.float32)

def sphere(c, r, clamp=True):
    c = V(*c); r = R_(r) if clamp else r
    return (lambda p: np.linalg.norm(p - c, axis=1) - r), (c - r, c + r)

def ellipsoid(c, r, M=None, clamp=True):
    """M: 3x3 whose columns are the local axes in world (or None)."""
    c = V(*c); r = V(*[R_(x) if clamp else x for x in r])
    M = np.eye(3, dtype=np.float32) if M is None else np.asarray(M, np.float32)
    def f(p):
        q = (p - c) @ M
        k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / (r * r), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)
    m = r.max()
    return f, (c - m, c + m)

def cone(a, b, r1, r2, clamp=True):
    a = V(*a); b = V(*b)
    if clamp: r1, r2 = R_(r1), R_(r2)
    ba = b - a; l2 = float(ba @ ba)
    if l2 < 1e-6: return sphere(a, max(r1, r2), clamp)
    rr = r1 - r2; a2 = l2 - rr * rr; il2 = 1.0 / l2
    def f(p):
        pa = p - a; y = pa @ ba; z = y - l2
        w = pa * l2 - y[:, None] * ba
        x2 = np.sum(w * w, 1); y2 = y * y * l2; z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        d3 = (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + y * rr) * il2 - r1
        d1 = np.sqrt(x2 + z2) * il2 - r2; d2 = np.sqrt(x2 + y2) * il2 - r1
        return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))
    m = max(r1, r2)
    return f, (np.minimum(a, b) - m, np.maximum(a, b) + m)

def torus(c, R, r, axis=(0, 0, 1)):
    c = V(*c); ax = nrm(axis); r = R_(r)
    def f(p):
        q = p - c; h = q @ ax
        rad = np.linalg.norm(q - h[:, None] * ax, axis=1) - R
        return np.sqrt(rad * rad + h * h) - r
    m = R + r
    return f, (c - m, c + m)

def rock(c, radii, seed, n=16, jit=0.12, flat_top=None, flat_bot=None, zmax=None):
    rng = np.random.default_rng(seed)
    N = rng.normal(size=(n, 3))
    if zmax is not None: N[:, 2] = np.clip(N[:, 2], -zmax, zmax) * np.linalg.norm(N[:, :2], axis=1)
    N = (N / np.linalg.norm(N, axis=1, keepdims=True)).astype(np.float32)
    D = (1 + rng.uniform(-jit, jit, n)).astype(np.float32)
    c = V(*c); r = V(*radii); s = float(r.min())
    def f(p):
        d = ((p - c) / r @ N.T - D).max(axis=1) * s
        if flat_top is not None: d = np.maximum(d, p[:, 2] - flat_top)
        if flat_bot is not None: d = np.maximum(d, flat_bot - p[:, 2])
        return d
    m = r * 1.3
    return f, (c - m, c + m)

def drum_half(a, b, ra, rb):
    a = V(*a); b = V(*b); ax = b - a; L = float(np.linalg.norm(ax)); ax /= L
    def f(p):
        pa = p - a; t = pa @ ax
        rho = np.linalg.norm(pa - t[:, None] * ax, axis=1)
        rt = ra + (rb - ra) * np.clip(t / L, 0, 1)
        return np.maximum(rho - rt, np.abs(t - L/2) - L/2)
    m = max(ra, rb)
    return f, (np.minimum(a, b) - m, np.maximum(a, b) + m)

def curve(pts, r0, r1, clamp=True):
    pts = [np.asarray(q, dtype=np.float32) for q in pts]
    rs = r0 if r1 is None else np.linspace(r0, r1, len(pts))
    return [cone(pts[i], pts[i+1], rs[i], rs[i+1], clamp) for i in range(len(pts)-1)]

# ---------------------------------------------------------------- scene list
parts = []        # (fn, (lo, hi), k, op)   op: 'u' smooth union, 's' smooth subtract
SHIFT = np.zeros(3, np.float32)

def _push(prim, k, op):
    fn, (lo, hi) = prim
    if SHIFT.any():
        s = SHIFT.copy(); f0 = fn
        fn = (lambda p, f0=f0, s=s: f0(p - s)); lo = lo + s; hi = hi + s
    parts.append((fn, (np.asarray(lo, np.float32), np.asarray(hi, np.float32)), k, op))

def add(prim, k=1.5):
    for p_ in (prim if isinstance(prim, list) else [prim]): _push(p_, k, 'u')
def sub(prim, k=0.4):
    if not BIG: return                      # carved detail is below 5 cm resolution
    for p_ in (prim if isinstance(prim, list) else [prim]): _push(p_, k, 's')

def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)

def scene_at(P):
    """Evaluate everything added so far at a few points (model coords, pre-shift aware)."""
    P = np.asarray(P, np.float32).reshape(-1, 3) + SHIFT
    d = np.full(len(P), 50.0, np.float32)
    for fn, (lo, hi), k, op in parts:
        m = np.all((P > lo - k - 1) & (P < hi + k + 1), axis=1)
        if not m.any(): continue
        dd = fn(P[m])
        d[m] = smin(d[m], dd, k) if op == 'u' else smax(d[m], -dd, k)
    return d

def snap(P, off=0.0, iters=8):
    """Move points onto the current surface, then 'off' outward along the normal."""
    P = np.asarray(P, np.float32).reshape(-1, 3).copy(); e = 0.05
    for _ in range(iters):
        d = scene_at(P)
        g = np.stack([(scene_at(P + V(*ax) * e) - d) / e for ax in np.eye(3)], 1)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
        P = P - (d - off)[:, None] * g
    return P

def snap_curve(pts, off, r0, r1, k=0.5, carve=False):
    P = snap(np.array(pts, np.float32), off)
    if carve: sub(curve(P, r0, r1, clamp=False), k)
    else: add(curve(P, r0, r1), k)
    return P

# ================================================================ BASE (unshifted)
add(rock((0, 0, 3), (54, 45, 10), seed=1, n=22, jit=0.05, flat_bot=0, flat_top=6, zmax=0.3), 1.2)
add(rock((-3, -1, 8), (45, 37, 10), seed=2, n=20, jit=0.06, flat_bot=3, flat_top=11.5, zmax=0.4), 1.2)
add(rock((-3, 2, 15), (33, 25, 14), seed=3, n=18, jit=0.06, flat_bot=9, flat_top=22, zmax=0.45), 1.2)
rng_b = np.random.default_rng(9)
for c, r in [((-32, -27, 7), (8, 6, 4.5)), ((16, -37, 5), (9, 5, 4)), ((41, -9, 9), (7, 9, 5)),
             ((-42, 9, 8), (7, 8, 5)), ((8, -27, 14), (9, 4.5, 4)), ((-21, -26, 13), (7, 4.5, 5)),
             ((29, 13, 14), (8, 7, 6)), ((-25, 19, 15), (9, 6, 6)), ((45, 18, 5), (7, 7, 4)),
             ((-8, -40, 3), (8, 5, 3.5)), ((31, -28, 8), (6, 5, 4)), ((-46, -12, 5), (6, 6, 4))]:
    add(rock(c, r, seed=int(rng_b.integers(1e6)), n=12, jit=0.15), 1.0)
# chisel cracks on the rocks
if BIG:
    rng_c = np.random.default_rng(4)
    for _ in range(26):
        a = rng_c.uniform(0, 2*np.pi); rr = rng_c.uniform(0.7, 1.0)
        z = rng_c.choice([2.5, 4.5, 8, 10, 14, 18])
        R0 = {2.5: (54, 45), 4.5: (54, 45), 8: (45, 37), 10: (45, 37), 14: (33, 25), 18: (33, 25)}[z]
        cx = (-3 if z > 6 else 0); cy = (2 if z > 12 else -1 if z > 6 else 0)
        p0 = (cx + np.cos(a) * R0[0] * rr, cy + np.sin(a) * R0[1] * rr, z)
        p1 = (cx + np.cos(a + 0.12) * R0[0] * rr, cy + np.sin(a + 0.12) * R0[1] * rr, z + rng_c.uniform(-2.5, 2.5))
        snap_curve([p0, (np.array(p0) + p1) / 2, p1], 0.0, 0.45, 0.3, k=0.3, carve=True)

# ================================================================ FIGURE (shifted down)
SHIFT[:] = (0, 0, FIG_DZ)

# ---------- torso core
add(ellipsoid((0, 3, 47), (12, 9, 6)), 3)                                   # pelvis
add(ellipsoid((0, 2.2, 56), (9.3, 6.4, 8)), 4)                              # abdomen
add(ellipsoid((0, 2.5, 67), (12.6, 7.4, 8), rot(8, 0, 0)), 4)               # rib cage
add(ellipsoid((-5.6, -2.4, 67.6), (5.6, 3.0, 4.0), rot(0, 0, 10)), 1.0)     # pecs
add(ellipsoid((5.6, -2.4, 67.6), (5.6, 3.0, 4.0), rot(0, 0, -10)), 1.0)
add(cone((-14, 3, 72), (14, 3, 72), 5.0, 5.0), 3.5)                         # shoulder girdle
for s in (-1, 1):
    add(ellipsoid((s * 14.8, 2.6, 71.5), (5.2, 5.4, 5.6)), 1.5)             # deltoids
    add(ellipsoid((s * 5.8, 5.2, 75.0), (6.0, 3.2, 3.0), rot(0, s * -14, 0)), 2)  # trapezius
    add(ellipsoid((s * 9.3, 6.6, 61), (4.0, 2.6, 7.5), rot(0, s * 8, 0)), 2.5)    # lats
    add(ellipsoid((s * 6.2, 8.9, 68.0), (3.8, 1.2, 4.6), rot(0, s * 18, 0)), 2.4)  # shoulder blades
    add(ellipsoid((s * 8.6, -1.4, 53), (2.6, 3.5, 5.6), rot(0, s * 12, 0)), 1.8)   # obliques
    add(ellipsoid((s * 2.6, 7.6, 56.0), (2.0, 1.4, 6.5)), 2.0)               # spinal erectors
add(cone((0, 3, 74), (1, 2, 81), 4.0, 3.5), 2.5)                            # neck
for s in (-1, 1):                                                           # neck tendons
    add(cone((1 + s * 3.4, 2.6, 81.5), (s * 1.2, -2.4, 74.6), 1.05, 0.9), 1.0)

# abs: six pads snapped to the abdomen, plus separating grooves
for z in (61.5, 57.3, 53.2):
    for s in (-1, 1):
        c = snap([(s * 2.5, -6, z)], -0.45)[0]
        add(ellipsoid(c, (2.2, 1.25, 1.85)), 0.45)
snap_curve([(0, -6, 64.5), (0, -6, 60), (0, -6, 55), (0, -6, 50.6)], 0.32, 0.6, 0.6, 0.7, carve=True)
for z in (59.4, 55.2):
    snap_curve([(-4.4, -6, z + 0.3), (0, -6, z), (4.4, -6, z + 0.3)], 0.22, 0.5, 0.5, 0.6, carve=True)
snap_curve([(0, -7, 72), (0, -7, 67), (0, -7, 65.5)], 0.6, 0.85, 0.75, 1.1, carve=True)  # sternum line
for s in (-1, 1):                                                         # lower pec edge
    snap_curve([(s * 1.2, -7, 64.3), (s * 5.5, -7, 63.4), (s * 9.5, -6, 65.2)], 0.05, 0.38, 0.32, 0.5, carve=True)
    for z in (63.5, 60.5):                                                # serratus
        c = snap([(s * 11.5, -2, z)], -0.5)[0]
        add(ellipsoid(c, (1.0, 1.6, 1.1)), 0.5)
nav = snap([(0, -6, 50.4)], 0)[0]; sub(sphere(nav, 0.75, False), 0.3)       # navel
for s in (-1, 1):
    snap_curve([(s * 1.8, -8, 75.0), (s * 6, -8, 75.4), (s * 11, -6, 75.6)], -0.35, 0.95, 0.85, 1.0)   # collarbones
snap_curve([(0, 12, 74), (0, 12, 68), (0, 12, 62), (0, 12, 55), (0, 12, 49)], 0.0, 0.7, 0.7, 0.7, carve=True)  # spine

# ---------- head (built in a local frame: x right, -y face, z up)
HC = V(1.5, 0.5, 86.5); HR = rot(-18, 0, 12)
def H(*l): return HC + HR @ V(*l)
def HM(R=None): return HR if R is None else HR @ R
add(ellipsoid(H(0, 0.4, 0.4), (6.1, 6.9, 7.7), HM()), 2)                  # cranium
add(ellipsoid(H(0, -2.9, -3.9), (4.4, 3.8, 3.4), HM()), 2.0)              # jaw
add(ellipsoid(H(0, -5.4, -5.9), (1.9, 1.4, 1.4), HM()), 1.0)              # chin
for s in (-1, 1):
    add(ellipsoid(H(s * 3.5, -4.7, -0.6), (1.8, 1.2, 1.3), HM()), 1.0)    # cheekbones
    add(ellipsoid(H(s * 4.2, -2.0, -3.2), (1.4, 2.4, 1.9), HM()), 1.2)    # jaw angles
add(cone(H(-3.6, -5.9, 2.4), H(0, -6.5, 2.1), 0.95, 0.85), 0.8)           # brow ridge
add(cone(H(3.6, -5.9, 2.4), H(0, -6.5, 2.1), 0.95, 0.85), 0.8)
for s in (-1, 1):                                                         # eyes
    sub(ellipsoid(H(s * 2.35, -7.0, 0.9), (1.75, 1.4, 1.15), HM(), clamp=False), 0.5)
    add(ellipsoid(H(s * 2.35, -5.75, 0.85), (1.25, 0.85, 0.8), HM()), 0.15)            # eyeball
    add(cone(H(s * 1.2, -6.25, 1.25), H(s * 3.5, -5.9, 1.35), 0.38, 0.3), 0.2)          # upper lid
    sub(sphere(H(s * 2.1, -6.62, 1.05), 0.33, False), 0.12)                             # pupil (looking up)
# nose
add(cone(H(0, -6.3, 1.4), H(0, -8.2, -1.9), 0.8, 1.0), 0.6)
add(sphere(H(0, -8.15, -2.15), 1.05), 0.5)
for s in (-1, 1):
    add(ellipsoid(H(s * 1.05, -7.3, -2.35), (0.8, 0.75, 0.62), HM()), 0.4)
    sub(sphere(H(s * 0.62, -7.9, -2.85), 0.36, False), 0.15)
# mouth: smiling lips, philtrum, smile folds
add(ellipsoid(H(0, -6.95, -4.0), (2.0, 0.85, 0.6), HM()), 0.4)
add(ellipsoid(H(0, -6.75, -4.95), (1.65, 0.85, 0.62), HM()), 0.4)
if BIG:
    sub(curve([H(-2.2, -6.4, -3.95), H(-1.1, -7.2, -4.35), H(0, -7.5, -4.48), H(1.1, -7.2, -4.35), H(2.2, -6.4, -3.95)], 0.26, 0.26, False), 0.15)
    sub(cone(H(0, -7.5, -2.95), H(0, -7.4, -3.55), 0.3, 0.3, False), 0.2)
    for s in (-1, 1):
        sub(curve([H(s * 1.9, -6.95, -2.3), H(s * 2.6, -6.5, -3.4), H(s * 2.75, -6.0, -4.6)], 0.3, 0.25, False), 0.3)
        sub(curve([H(s * 3.0, -5.8, -0.1), H(s * 4.1, -5.0, -0.4)], 0.22, 0.2, False), 0.15)  # smile crinkles
# ears + earrings
for s in (-1, 1):
    add(ellipsoid(H(s * 6.0, 0.2, 0.2), (0.95, 1.9, 2.7), HM()), 0.5)
    sub(ellipsoid(H(s * 6.6, 0.4, 0.2), (0.6, 1.1, 1.6), HM(), clamp=False), 0.3)
    add(torus(H(s * 6.25, 0.0, -3.6), 1.35, 0.5, HR @ V(1, 0, 0)), 0.2)
# tilak: three lines across forehead
if BIG:
    for z in (3.6, 4.45, 5.3):
        pts = [H(x, -8, z) for x in np.linspace(-3.2, 3.2, 6)]
        snap_curve(pts, 0.05, 0.27, 0.27, 0.15, carve=True)

# ---------- hair on the head: combed strands back to the top knot
add(ellipsoid(H(0, 2.2, 3.4), (6.4, 6.0, 5.6), HM()), 2.5)                 # hair cap
add(ellipsoid(H(0, 4.6, -0.6), (7.2, 3.8, 7.2), HM()), 2.5)                # back mass
for x in np.linspace(-5.0, 5.0, 11):
    pts = [H(x, -5.2, 5.4), H(x * 0.95, -3.0, 7.4), H(x * 0.7, 0.0, 8.6), H(x * 0.35, 2.0, 9.2)]
    snap_curve(pts, -0.12, 0.5, 0.62, 0.35)
for s in (-1, 1):
    for dz in (0.0, 1.4, 2.8):
        pts = [H(s * 5.0, -3.6, 2.8 + dz), H(s * 6.1, -0.5, 3.4 + dz), H(s * 5.6, 3.0, 3.6 + dz), H(s * 4.2, 5.6, 3.0 + dz)]
        snap_curve(pts, 0.15, 0.65, 0.6, 0.4)
# top knot (jata): stacked coils
for i, (z, R, r) in enumerate([(9.3, 2.9, 1.25), (10.9, 2.3, 1.05), (12.2, 1.5, 0.95)]):
    add(torus(H(0, 2.0, z), R, r, HR @ V(0, 0.25, 1)), 0.6)
add(sphere(H(0, 2.0, 13.1), 1.2), 0.6)
if BIG:
    for i in range(10):                                                    # coil wraps
        a = i / 10 * 2 * np.pi
        add(cone(H(2.9 * np.cos(a), 2.0 + 2.9 * np.sin(a), 8.8), H(2.3 * np.cos(a + 0.5), 2.0 + 2.3 * np.sin(a + 0.5), 11.2), 0.55, 0.5), 0.3)
# crescent moon on the left side of the top knot
mc = H(-3.4, -0.6, 10.0); mR = HR
def moon(p):
    q = (p - mc) @ mR
    disc = np.sqrt(q[:, 0]**2 + q[:, 2]**2) - 3.3
    cut = np.sqrt((q[:, 0] - 1.7)**2 + (q[:, 2] - 1.1)**2) - 2.8
    return np.maximum(np.maximum(disc, -cut), np.abs(q[:, 1]) - max(0.9, MINR))
add((moon, (mc - 4, mc + 4)), 0.4)

# ---------- flowing locks fanned out behind the head (flame-like, multi-strand)
rng = np.random.default_rng(5)
CEN = np.array([1.3, 8.2, 89.5])
add(ellipsoid((1.3, 9.6, 88.5), (6.5, 3.4, 7.5)), 2.0)                     # hair mass hiding lock roots
n_strands = 5 if BIG else 1
for i, ang in enumerate(np.linspace(-100, 100, 15)):
    a = np.radians(ang + rng.uniform(-5, 5))
    d = np.array([np.sin(a), 0, np.cos(a)]); n_ = np.array([np.cos(a), 0, -np.sin(a)])
    L = rng.uniform(21, 28) * (0.78 if abs(ang) > 75 else 1.0)
    depth = 7.2 + (i % 3) * 1.6
    base = CEN + d * 4.0; base[1] = depth
    phase = rng.uniform(0, 2 * np.pi); amp = rng.uniform(2.6, 4.2); hook = 3.5 * (1 if i % 2 else -1)
    for j in range(n_strands):
        off = (j - (n_strands - 1) / 2) * 0.85
        lj = 1.0 - 0.12 * abs(j - (n_strands - 1) / 2)          # outer strands a bit shorter
        pts = []
        for t in np.linspace(0, 1, 12):
            tt = t * lj
            w = np.sin(tt * 2.0 * np.pi + phase) * amp * tt + hook * tt ** 3
            q = base + d * L * tt + n_ * (w + off * (1 - 0.8 * tt))
            q[1] = depth + 2.6 * tt + 0.45 * (j % 2)
            pts.append(q)
        if BIG: add(curve(pts, 1.25, 0.62), 0.45)
        else: add(curve(pts, 2.4, MINR), 1.4)
# locks down the upper back (leave the lower back muscles visible)
for i, x in enumerate(np.linspace(-9.0, 9.0, 14 if BIG else 5)):
    pts = []; Lz = 15 + 3.5 * np.sin(i * 2.3) ** 2
    for t in np.linspace(0, 1, 10):
        pts.append((x * (1 + 0.35 * t) + 1.4 * np.sin(t * 4 + 0.5) * t, 9.5, 87 - Lz * t))
    pts = snap(np.array(pts), 1.15 + 0.25 * (i % 2))
    add(curve(pts, 1.45 if BIG else 2.4, 0.7 if BIG else MINR), 0.55 if BIG else 1.4)
# ---------- cobra coiled round the neck, hood over his right shoulder
neck_ring = [(0.8 + 7.4 * np.cos(a), 1.5 + 6.2 * np.sin(a), 76.2 + 1.2 * np.sin(a)) for a in np.linspace(0.5, 2 * np.pi + 1.6, 26)]
add(curve(snap(np.array(neck_ring), 1.5), 1.6, 1.45), 0.5)
add(curve([(-6.0, -3.2, 75.0), (-8.2, -4.4, 78.0), (-8.9, -4.0, 82.0), (-8.6, -3.4, 84.0)], 1.45, 1.25), 0.6)
add(ellipsoid((-8.7, -3.0, 86.2), (3.9, 0.95, 4.6), rot(-6, 0, 10)), 0.5)  # hood

add(cone((-8.7, -3.9, 82.5), (-8.6, -3.9, 88.5), 0.7, 0.6), 0.4)           # hood ridge
if BIG:
    sub(cone((-8.9, -4.4, 84.4), (-8.6, -4.4, 87.6), 0.3, 0.3, False), 0.2)  # hood marking
add(ellipsoid((-8.5, -4.9, 89.4), (1.5, 2.6, 1.15), rot(-12, 0, 10)), 0.5)  # head
add(cone((-8.6, -6.8, 89.0), (-8.6, -8.4, 88.6), 0.45, 0.3), 0.15)          # tongue
if BIG:
    for s in (-1, 1): sub(sphere((-8.4 + s * 0.9, -5.6, 89.3), 0.3, False), 0.1)

# ---------- rudraksha bead necklaces (snapped onto the chest)
for drop, r_b, n_b, wid in [(9.5, 1.1, 25, 9.0), (14.5, 1.2, 33, 12.0)]:
    raw = [(t * wid, -8, 74.5 - drop * (1 - t * t) ** 0.8) for t in np.linspace(-1, 1, 60)]
    P = snap(np.array(raw), r_b * 0.7)
    if BIG:
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
        for u in np.arange(0, cum[-1], r_b * 2.15):
            c = np.array([np.interp(u, cum, P[:, k]) for k in range(3)])
            add(sphere(snap([c], r_b * 0.6)[0], r_b), 0.2)
    else:
        add(curve(P, 1.6, 1.6), 0.6)

# ---------- loin cloth (tiger skin) with belt, folds and stripes
add(ellipsoid((0, -1, 46.2), (15, 12, 5.6)), 3)
add(ellipsoid((13, -5, 51), (6.0, 7.5, 5.0), rot(0, -38, 35)), 2.5)        # over raised thigh
add(ellipsoid((-11, -7, 46.5), (7.0, 7.5, 3.8), rot(0, 0, 40)), 2.5)        # over folded thigh
belt = [(10.5 * np.cos(a), 2.2 + 8.6 * np.sin(a), 50.6) for a in np.linspace(0, 2 * np.pi, 30)]
snap_curve(belt, 0.5, 0.85, 0.85, 0.5)
add(ellipsoid(snap([(-3, -9, 50.3)], 0.6)[0], (2.0, 1.2, 1.5)), 0.5)     # knot

# ---------- legs
def limb(a, b, c, ra, rmid, rb, rmid2, rc, bul1=(0, 0, 0), bul2=(0, 0, 0), t2=0.35, k=2.2):
    a, b, c = (np.asarray(x, np.float32) for x in (a, b, c))
    m1 = (a + b) / 2 + V(*bul1); m2 = b + (c - b) * t2 + V(*bul2)
    add(curve([a, m1, b], [ra, rmid, rb], None), k)
    add(curve([b, m2, c], [rb, rmid2, rc], None), k)

# his right leg (viewer's left): folded flat across the seat
limb((-6, 1, 45.5), (-25.5, -17, 44.6), (1, -19.5, 42.2), 5.9, 5.5, 4.2, 4.4, 2.8, bul1=(0, 0, 0.6), bul2=(0, 1.2, 0), t2=0.3)
add(sphere((-25.8, -17.4, 45.2), 4.5), 1.2)                               # knee
add(ellipsoid((5.4, -18, 42.4), (5.5, 3.3, 2.2), rot(0, -10, 18)), 1.2)   # foot (sole up)
add(ellipsoid((2.0, -19.6, 41.8), (2.0, 1.8, 1.8)), 0.8)                  # heel
for i in range(5):
    add(sphere((10.2 + 0.4 * i, -20.4 + 1.05 * i, 43.2 - 0.12 * i), 0.85 - 0.06 * i), 0.3)
# his left leg (viewer's right): knee up, foot on the lower rock
limb((7, 2, 45.5), (24.5, -13, 63.5), (27.0, -18.8, 34.5), 5.8, 5.3, 4.2, 4.5, 2.7, bul1=(0, -0.6, 0.8), bul2=(0, 2.2, 0), t2=0.3)
add(sphere((24.8, -13.4, 64.0), 4.4), 1.2)                               # knee
add(ellipsoid((24.0, -16.0, 62.0), (2.6, 1.2, 2.4)), 0.8)                 # kneecap
add(ellipsoid((27.1, -21.8, 31.4), (3.4, 6.6, 2.1), rot(4, 0, -6)), 1.2)  # foot
add(sphere((27.0, -17.4, 31.6), 2.4), 0.8)                                # heel/ankle
for i, (dx, rr) in enumerate([(-1.9, 1.0), (-0.7, 0.85), (0.4, 0.8), (1.4, 0.75), (2.3, 0.7)]):
    add(sphere((27.4 + dx, -27.8 + abs(dx) * 0.35, 30.4), rr), 0.3)       # toes
def bead_ring(c, axis, R, n, rb):
    if BIG:
        ax = nrm(axis); u = nrm(np.cross(ax, [0.3, 0.2, 1.0])); v = np.cross(ax, u)
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            add(sphere(np.asarray(c) + R * (np.cos(a) * u + np.sin(a) * v), rb), 0.2)
    else:
        add(torus(c, R, MINR, axis), 0.4)
bead_ring((27.0, -18.6, 36.0), (0.08, -0.15, 1), 3.4, 11, 0.85)          # anklet

# ---------- hands
def hand(wrist, f, n, curl=(15, 20, 15), spread=6, thumb_side=1, thumb=(40, 30), size=1.12, splay_n=0.0):
    """f: wrist->fingers, n: palm normal (fingers curl toward n)."""
    w = np.asarray(wrist, np.float32); f = nrm(f); n = nrm(n); n = nrm(n - (n @ f) * f); s = np.cross(n, f)
    M = np.stack([s, f, n], 1)
    add(ellipsoid(w + f * 2.7 * size, (2.55 * size, 2.9 * size, 1.05 * size), M), 0.9)   # palm
    add(ellipsoid(w + f * 1.0 * size + s * thumb_side * 1.6 * size + n * 0.5, (1.5, 1.9, 1.2), M), 0.8)  # thenar
    lens = [(2.1, 1.35, 1.05), (2.35, 1.5, 1.15), (2.2, 1.4, 1.1), (1.75, 1.1, 0.9)]
    for i, off in enumerate((1.45, 0.5, -0.47, -1.4)):
        off *= thumb_side
        base = w + f * (5.1 - 0.18 * abs(i - 1.2)) * size + s * off * size
        sp = np.radians(spread * (off * thumb_side) / 1.45)
        d0 = nrm(np.cos(sp) * f + np.sin(sp) * s * thumb_side)
        p = base; ang = 0.0; pts = [p]
        for j, L in enumerate(lens[i]):
            ang += np.radians(curl[j])
            d = nrm(np.cos(ang) * d0 + np.sin(ang) * n)
            p = p + d * L * size; pts.append(p)
        add(curve(pts, 0.8 * size, 0.6 * size), 0.35)
        if BIG: add(sphere(base - n * 0.15, 0.8 * size), 0.3)             # knuckle
    tb = w + f * 1.5 * size + s * thumb_side * 2.4 * size + n * 0.4
    a1, a2 = np.radians(thumb[0]), np.radians(thumb[1])
    d1 = nrm(f * 0.55 + s * thumb_side * 0.75 * np.cos(a1) + n * np.sin(a1))
    p1 = tb + d1 * 2.4 * size
    d2 = nrm(d1 * np.cos(a2) + n * np.sin(a2) - s * thumb_side * 0.25)
    p2 = p1 + d2 * 1.9 * size
    add(curve([tb, p1, p2], 1.0 * size, 0.72 * size), 0.4)

def arm(sh, el, wr, k=2.0):
    sh, el, wr = (np.asarray(x, np.float32) for x in (sh, el, wr))
    up = nrm(el - sh); fo = nrm(wr - el)
    add(curve([sh, sh + (el - sh) * 0.45, el], [4.4, 4.3, 3.1], None), k)          # upper arm
    add(ellipsoid(sh + (el - sh) * 0.5 + nrm(np.cross(up, [0, 0, 1]) + V(0, -0.5, 0)) * 1.0, (2.6, 2.6, 6.0),
                  np.stack([nrm(np.cross(up, [0.1, 0.2, 1])), np.cross(up, nrm(np.cross(up, [0.1, 0.2, 1]))), up], 1)), 1.2)  # biceps
    add(curve([el, el + (wr - el) * 0.3, wr], [3.2, 3.5, 2.2], None), k)            # forearm
    return up, fo

# lower right arm (viewer's left): hand resting on the folded knee
sh, el, wr = (-14, 3, 71), (-22.5, 4.0, 56.0), (-24.5, -10.5, 52.6)
arm(sh, el, wr)
hand(wr, (-0.05, -1, -0.5), (0, -0.45, -1), curl=(28, 34, 20), spread=9, thumb_side=1, thumb=(25, 20))
bead_ring(np.array(el) + (np.array(wr) - el) * 0.86, np.array(wr) - el, 2.8, 12, 0.8)
bead_ring(np.array(sh) + (np.array(el) - sh) * 0.42, np.array(el) - sh, 4.6, 15, 0.9)

# upper right arm (viewer's left): gripping the trident
sh, el, wr = V(-13, 4, 73), V(-28, 7, 63), V(-35.2, 1.4, 74.2)
arm(sh, el, wr)
fH = nrm(V(-0.84, -0.54, 0)); nH = nrm(np.cross(fH, V(0, 0, 1)))
TR = 2.3 if BIG else 3.0                                                   # trident shaft radius
TX, TY, _ = wr + fH * 3.2 + nH * (TR + 1.0)
hand(wr, fH, nH, curl=(55, 80, 70), spread=0, thumb_side=-1, thumb=(70, 60))
bead_ring(el + (wr - el) * 0.8, wr - el, 2.8, 12, 0.8)
bead_ring(sh + (el - sh) * 0.42, el - sh, 4.6, 15, 0.9)

# upper left arm (viewer's right): raised high, open palm
sh, el, wr = V(13, 4, 73), V(22.5, 5, 88.5), V(27.5, 2.5, 104)
arm(sh, el, wr)
hand(wr, (0.12, -0.05, 1), (-0.15, -1, 0.15), curl=(8, 10, 8), spread=10, thumb_side=-1, thumb=(10, 10))
bead_ring(el + (wr - el) * 0.82, wr - el, 2.8, 12, 0.8)
bead_ring(sh + (el - sh) * 0.42, el - sh, 4.6, 15, 0.9)

# lower left arm (viewer's right): holding the damaru by its waist
sh, el, wr = V(13, 3, 70), V(29, 3.5, 61), V(36.5, -4, 70.5)
arm(sh, el, wr)
fD = nrm(wr - el); sD = nrm(V(0.25, -0.35, 1) - (V(0.25, -0.35, 1) @ fD) * fD)
nD = nrm(np.cross(sD, fD))
hand(wr, fD, nD, curl=(55, 80, 70), spread=0, thumb_side=1, thumb=(70, 60))
bead_ring(el + (wr - el) * 0.8, wr - el, 2.8, 12, 0.8)
bead_ring(sh + (el - sh) * 0.42, el - sh, 4.6, 15, 0.9)
dc = wr + fD * 3.3 + nD * 2.4
dax = sD
add(drum_half(dc + dax * 8.0, dc + dax * 3.0, 4.6, 1.7), 0.4)
add(drum_half(dc - dax * 8.0, dc - dax * 3.0, 4.6, 1.7), 0.4)
add(cone(dc + dax * 3.2, dc - dax * 3.2, 1.6, 1.6), 0.3)
if BIG:
    for sgn in (-1, 1):                                                   # drum skins rim + lacing
        add(torus(dc + sgn * dax * 7.8, 4.6, 0.45, dax), 0.15)
        for i in range(8):
            a = i / 8 * 2 * np.pi
            u = nrm(np.cross(dax, [1, 0, 0])); v = np.cross(dax, u)
            add(cone(dc + sgn * dax * 7.6 + 4.4 * (np.cos(a) * u + np.sin(a) * v),
                     dc + sgn * dax * 3.6 + 1.8 * (np.cos(a + 0.6) * u + np.sin(a + 0.6) * v), 0.32, 0.32), 0.1)
# two beater beads on short cords
for sgn in (-1, 1):
    cA = dc + sgn * dax * 2.9; cB = cA + nrm(V(sgn * 0.6, -1.0, -0.6)) * 4.5
    add(cone(cA, cB, 0.6, 0.6), 0.3); add(sphere(cB, 1.1), 0.3)

# ---------- trident (thicker), with ribbon and snake
add(cone((TX, TY, 19), (TX, TY, 124), TR, TR * 0.95), 0.6)               # shaft
add(sphere((TX, TY, 119.5), TR + 1.0), 0.6)                              # collar
add(torus((TX, TY, 121.8), TR + 0.4, 0.7), 0.3)
add(torus((TX, TY, 116.8), TR + 0.3, 0.7), 0.3)
add(cone((TX, TY, 122), (TX, TY, 136), TR + 0.8, 1.5), 0.6)               # centre blade
add(cone((TX, TY, 136), (TX, TY, 145.5), 1.5, MINR), 0.3)
add(ellipsoid((TX, TY, 133), (2.6, 1.0, 6.0)), 0.8)                       # blade flat
for s in (-1, 1):                                                         # curved side prongs
    pr = [(TX, TY, 121.5), (TX + s * 4.5, TY, 121.0), (TX + s * 8.0, TY, 123.5), (TX + s * 9.6, TY, 128.5),
          (TX + s * 9.0, TY, 134.5), (TX + s * 7.2, TY, 139.5)]
    add(curve(pr, 2.2 if BIG else 2.6, 1.1 if BIG else MINR), 0.8)
    add(ellipsoid((TX + s * 9.4, TY, 130), (1.5, 0.9, 3.5), rot(0, s * -8, 0)), 0.6)
add(sphere((TX, TY, 19.5), TR + 0.6), 0.6)                                # butt cap
# wrapped binding + ribbon below the head
for i in range(6 if BIG else 2):
    add(torus((TX, TY, 108 + i * 1.3), TR + 0.25, 0.55 if BIG else MINR), 0.2)
for j in range(3 if BIG else 1):                                          # flat fluttering ribbon
    o = (j - 1) * 0.8 if BIG else 0
    rib = [(TX - 1.2 + o * 0.3, TY - 1.2, 108.5 + o), (TX - 4.0, TY - 1.5 + 0.3 * o, 102 + o), (TX - 6.2, TY - 0.6, 95.5 + o * 0.8),
           (TX - 5.4, TY - 1.2 + 0.3 * o, 89 + o * 0.6), (TX - 7.2, TY - 0.6, 83 + o * 0.4)]
    add(curve(rib, 1.0 if BIG else 1.6, 0.8 if BIG else 1.6), 0.5)
# snake spiralling up the shaft
heli = [(TX + (TR + 1.4) * np.cos(t), TY + (TR + 1.4) * np.sin(t), 26 + t * 3.6) for t in np.linspace(0, 3.3 * np.pi, 40)]
add(curve(heli, 1.3, 1.5), 0.4)
top = np.array(heli[-1])
neck = [top, top + (-1.2, -2.0, 2.6), top + (-2.6, -3.0, 6.0)]
add(curve(neck, 1.5, 1.4), 0.5)
add(ellipsoid(top + (-2.9, -3.3, 8.3), (2.6, 1.0, 3.0), rot(-10, 0, 30)), 0.4)
add(ellipsoid(top + (-2.9, -4.3, 10.8), (1.1, 1.6, 0.85), rot(-25, 0, 30)), 0.4)

print(f"{len(parts)} parts", flush=True)

# ================================================================ EVALUATE
SHIFT[:] = 0
lo = np.array([-62, -50, 0.0]); hi = np.array([60, 48, 132.0])
lo -= 2 * RES; hi += 2 * RES; lo += 0.37 * RES
nx, ny, nz = (np.ceil((hi - lo) / RES)).astype(int) + 1
xs = (lo[0] + np.arange(nx) * RES).astype(np.float32)
ys = (lo[1] + np.arange(ny) * RES).astype(np.float32)
zs = (lo[2] + np.arange(nz) * RES).astype(np.float32)
print(f"grid {nx}x{ny}x{nz} = {nx*ny*nz/1e6:.1f}M", flush=True)
t0 = time.time()
field = np.full((nx, ny, nz), 50.0, dtype=np.float32)
for fn, (bl, bh), k, op in parts:
    pad = k + 2 * RES + 0.5
    i0 = np.searchsorted(xs, bl[0] - pad); i1 = np.searchsorted(xs, bh[0] + pad)
    j0 = np.searchsorted(ys, bl[1] - pad); j1 = np.searchsorted(ys, bh[1] + pad)
    k0 = np.searchsorted(zs, bl[2] - pad); k1 = np.searchsorted(zs, bh[2] + pad)
    if i1 <= i0 or j1 <= j0 or k1 <= k0: continue
    step = max(1, int(3e6 // max(1, (j1 - j0) * (k1 - k0))))
    for a in range(i0, i1, step):
        b = min(i1, a + step)
        X, Y, Z = np.meshgrid(xs[a:b], ys[j0:j1], zs[k0:k1], indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        d = fn(P).reshape(X.shape).astype(np.float32)
        sl = field[a:b, j0:j1, k0:k1]
        field[a:b, j0:j1, k0:k1] = smin(sl, d, k) if op == 'u' else smax(sl, -d, k)
print(f"field {time.time()-t0:.0f}s", flush=True)
field = np.maximum(field, -zs[None, None, :])
field[0] = field[-1] = 1.0; field[:, 0] = field[:, -1] = 1.0; field[:, :, 0] = field[:, :, -1] = 1.0

from skimage import measure
import trimesh
verts, faces, _, _ = measure.marching_cubes(field, 0.0, spacing=(RES, RES, RES))
del field
verts += lo
mesh = trimesh.Trimesh(verts, faces, process=True)
comps = mesh.split(only_watertight=False)
comps = sorted(comps, key=lambda m: -len(m.faces))
for c in comps[1:]: print('  dropped', len(c.faces), np.round(c.centroid - np.array([0,0,FIG_DZ]), 1))
mesh = comps[0]
mesh.fix_normals()
print(f"pieces {len(comps)}, faces {len(mesh.faces)}, watertight {mesh.is_watertight}, extents {np.round(mesh.extents, 1)}", flush=True)
np.save(OUT + "_v.npy", mesh.vertices.astype(np.float32)); np.save(OUT + "_f.npy", mesh.faces.astype(np.int32))
