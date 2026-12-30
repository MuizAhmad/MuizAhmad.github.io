"""Turns the local head scan and photo into particle data for the portrait: the front of the head only.

Usage: python3 tools/build-portrait.py content/face-scan.glb content/face-daylight.jpg [small|large] [preview-dir]
Leave out the size to build both. The two are independent, so they can also be built at the same time.
Only the dots are written to the site. The scan and the photo are never copied.
Needs numpy and opencv-python. The outlines, landmarks and trims fit this scan and this photo; re-measure for new ones.

Where things come from
  the picture    the photo. Seen from the front, the portrait is the photo's dots and nothing else.
  the depth      the scan. Every photo dot is given its distance and facing direction from the scan, seen through the
                 photo's own camera. Curls scan badly, so the hair is a smoothed volume with the photo's curls in relief.
  the sides      extra dots from the scan, for what the photo cannot see. The page shows them only as the head turns.

Each dot is 8 bytes, two little-endian 32-bit words, lowest bits first:
  x 12, y 12, tone 8  |  z 10, normal 6 + 6 (octahedral), plain tone 4, rim 4, feature 2
"Plain" is the skin underneath, shown when the hair is off or the eyes are shut.
"Rim" is how close a photo dot is to the outline of the head, 1 to 15. Zero marks an extra dot for the sides.
Units are the enlarged photo pixels below: x right, y down, z toward the viewer.
"""
import json
import struct
import sys
import cv2
import numpy as np

scan, photo, *rest = sys.argv[1:]
SIZES = {'small': (30000, 8000), 'large': (90000, 24000)}      # photo dots at most, side dots
only = rest.pop(0) if rest and rest[0] in SIZES else None
preview = rest[0] if rest else None
BASE, HAIR, EYES, HAIRLINE = range(4)

# ---------------------------------------------------------------- the photo

raw = cv2.imread(photo)
assert raw.shape[:2] == (874, 941), 'The outlines were measured on a 941 x 874 photo.'
# Work on an enlarged crop around the head. Outlines below are in photo pixels.
X0, Y0, X1, Y1, K = 200, 90, 760, 740, 1.72
W, H = round((X1 - X0) * K), round((Y1 - Y0) * K)
img = cv2.resize(raw[Y0:Y1, X0:X1], (W, H), interpolation=cv2.INTER_CUBIC)
grey = cv2.cvtColor(cv2.bilateralFilter(img, 7, 14, 4), cv2.COLOR_BGR2GRAY).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
px, py = xx / K + X0, yy / K + Y0         # photo coordinates of every pixel
blur = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)

def blob(cx, cy, rx, ry):
    return np.hypot((px - cx) / rx, (py - cy) / ry)

def poly(*points):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round((np.array(points, float) - (X0, Y0)) * K).astype(np.int32)], 1)
    return m > 0

def grow(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(r) + 1,) * 2)
    return (cv2.dilate if r > 0 else cv2.erode)(m.astype(np.uint8), k) > 0

def distance(m):
    """How far each pixel is from the nearest True pixel."""
    return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)

# The lower edge follows the jaw, so the neck and shirt are left out.
face = poly((314, 385), (326, 350), (340, 315), (350, 285), (366, 268), (400, 256), (440, 254), (485, 252), (525, 260),
            (552, 280), (564, 310), (580, 335), (592, 370), (606, 398), (622, 428), (628, 460), (627, 500), (621, 550),
            (615, 578), (600, 608), (584, 636), (561, 659), (537, 682), (508, 703), (483, 713), (452, 717), (428, 711),
            (402, 698), (380, 679), (357, 650), (338, 625), (324, 600), (320, 572), (314, 550), (307, 515), (304, 480),
            (306, 440))
ear = poly((632, 470), (642, 450), (652, 442), (660, 446), (664, 466), (660, 500), (656, 530), (651, 552), (640, 563),
           (627, 560), (620, 550), (626, 500))
crown = poly((303, 492), (298, 465), (285, 432), (270, 406), (254, 380), (240, 352), (234, 322), (238, 285), (250, 240),
             (262, 215), (280, 200), (300, 178), (320, 155), (346, 140), (380, 142), (420, 132), (450, 121), (490, 122),
             (520, 122), (550, 131), (580, 138), (605, 162), (625, 190), (645, 215), (680, 235), (700, 265), (717, 298),
             (724, 320), (719, 346), (704, 376), (688, 398), (670, 425), (656, 440), (643, 448), (634, 490), (624, 480),
             (622, 430), (450, 300), (306, 440))
# Loose curls at the edge: anything clearly darker than what is behind it, close to the outline.
wisps = grow(crown, 12) & (grey < 92) & (py < 440) & ~((px > 640) & (py < 235))
hair = (grow(crown, -45) | (crown & (blur(grey, 1) < 112)) | wisps) & ~face & ~ear
hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0
# Leave out slivers of the bright background along the edges of the skin.
skin = face | ear
skin &= ~((distance(~(skin | hair)) < 14) & (blur(grey, 1) > 168))
face, ear = face & skin, ear & skin
_, parts, stats, _ = cv2.connectedComponentsWithStats(hair.astype(np.uint8))
hair = (parts == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()) & ~face & ~ear
over = face & (blur(grey, 2) < 74) & ((py < 345) | (px > 588) | (px < 322)) & (py < 430)   # curls over the forehead
hair |= over
mask = cv2.morphologyEx((face | ear | hair).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0
hair |= mask & ~face & ~ear & (py < 500)
mask = face | ear | hair

eye_r = np.minimum(blob(379, 425, 52, 23), blob(535, 421, 53, 23))
eyes = eye_r < 1
brows = poly((318, 392), (330, 376), (360, 366), (395, 370), (426, 384), (424, 404), (380, 402), (318, 408)) \
      | poly((470, 372), (500, 360), (545, 360), (590, 374), (604, 398), (545, 402), (480, 398))
# Skin shaded by the curls belongs to the hair, or a bald head keeps the outline of a hairline.
beside_ear = hair & (px > 606) & (px < 646) & (py > 430 + 0.8 * np.maximum(px - 622, 0))   # stays as skin when bald, so the ear is still attached
hairline = beside_ear | face & ~hair & (distance(hair) < 55) & ~brows & ~eyes & (py < 480)

feature = np.full((H, W), BASE, np.uint8)
for region, idn in ((eyes, EYES), (hair, HAIR), (hairline, HAIRLINE)):
    feature[region & mask] = idn

# Tone: even out the light a little and sharpen fine detail.
even = cv2.createCLAHE(1.6, (4, 4)).apply(grey.clip(0, 255).astype(np.uint8)).astype(np.float32) / 255
even += 0.8 * (even - blur(even, 6))
lo, hi = np.percentile(even[face & ~hair], (0.8, 99.3))
tone = np.clip((even - lo) / (hi - lo), 0, 1) * 0.87 + 0.03
# Curls: the real highlights, lifted enough to read in dark mode.
edge = distance(~mask)
curls = np.clip((grey - 56) / 90, 0, 1)
curls = np.clip(curls + 1.1 * (curls - blur(curls, 7)), 0, 1)
soft = blur(hair, 4)   # no hard line where the curls meet the forehead
soft = np.where(hair, np.maximum(soft, 0.5), np.minimum(soft, 0.5))
tone = (tone * (1 - soft) + (0.05 + 0.8 * curls) * soft).clip(0, 1).astype(np.float32)

# Fill in the skin under the features from the skin right beside them, like a stretched sheet.
known = face & (eye_r > 1.06) & ~grow(brows, 5) & ~hairline & ~hair
S = 4
small = lambda a: cv2.resize(a.astype(np.float32), (W // S, H // S), interpolation=cv2.INTER_AREA)
have = small(known)
around = small(blur(tone * known, 4) / (blur(known, 4) + 1e-4) * known) / np.maximum(have, 0.05)
fixed = have > 0.5
sheet = np.where(fixed, around, around[fixed].mean()).astype(np.float32)
for _ in range(6000):
    sheet = np.where(fixed, around, cv2.blur(sheet, (3, 3)))
sheet = cv2.resize(sheet, (W, H), interpolation=cv2.INTER_CUBIC)
bald = 0.84 - 0.42 * np.hypot((px - 470) / 205, (py - 350) / 195) ** 2
far = np.clip(distance(face & ~hairline & ~hair) / 170, 0, 1)
far = far * far * (3 - 2 * far)
plain = np.where(hair | hairline, sheet * (1 - far) + bald * far, sheet).clip(0.05, 1).astype(np.float32)

# The jaw ends in a few loose dots instead of a hard cut.
fade = np.where(face & (py > 600), np.clip(edge / 14, 0.12, 1), 1)
rim = np.exp(-((edge - 1) / 9).clip(0))
detail = np.abs(tone - blur(tone, 5))
weight = 1 + 0.6 * np.clip(detail / 0.15, 0, 1) + 1.4 * np.exp(-(eye_r / 1.1) ** 4)

FINE = 4  # dots are placed on a grid finer than the photo
def photo_dots(target):
    """Evenly spaced dots, packed slightly tighter where there is detail."""
    rng = np.random.default_rng(target)
    ys, xs = np.nonzero(mask)
    keep = rng.random(len(ys)) <= fade[ys, xs]
    order = rng.permutation(np.nonzero(keep)[0])
    ys, xs = ys[order], xs[order]
    fy, fx = ys + rng.random(len(ys)), xs + rng.random(len(xs))
    radius = np.round(0.76 * FINE * np.sqrt((weight * mask).sum() / target) / np.sqrt(weight))[ys, xs].astype(int)
    gy, gx = (fy * FINE).astype(int), (fx * FINE).astype(int)
    taken = np.zeros((H * FINE, W * FINE), np.uint8)
    kept = []
    for i, (y, x, r) in enumerate(zip(gy.tolist(), gx.tolist(), radius.tolist())):
        if not taken[y, x]:
            cv2.circle(taken, (x, y), r, 1, -1)
            kept.append(i)
    kept = np.array(kept)[:target]
    return fx[kept], fy[kept]


# Take the photo's lighting out, so the shape can be lit afresh: keep only how each spot differs from the skin around it.
skin_only = (face & ~hair & ~hairline).astype(np.float32)
light = blur(plain * skin_only, 40) / (blur(skin_only, 40) + 1e-3)
albedo = np.where(hair, curls, np.clip(0.5 + 0.95 * (tone - light), 0, 1)).astype(np.float32)
under = np.clip(0.5 + 0.6 * (plain - light), 0, 1).astype(np.float32)
under[hair | hairline] = 0.5

# ---------------------------------------------------------------- the scan

def load(path):
    """Vertices, triangles, texture coordinates and the colour texture of a one-mesh GLB."""
    data = open(path, 'rb').read()
    size = struct.unpack('<I', data[12:16])[0]
    info, body = json.loads(data[20:20 + size]), data[28 + size:]
    def view(i):
        v = info['bufferViews'][i]
        return body[v.get('byteOffset', 0):][:v['byteLength']]
    def accessor(i, kind, n):
        a = info['accessors'][i]
        return np.frombuffer(view(a['bufferView']), kind)[:a['count'] * n].reshape(-1, n)
    part = info['meshes'][0]['primitives'][0]
    colour = info['materials'][part['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
    image = view(info['images'][info['textures'][colour]['source']]['bufferView'])
    return (accessor(part['attributes']['POSITION'], '<f4', 3).astype(float),
            accessor(part['indices'], '<u2', 1).reshape(-1, 3).astype(int),
            accessor(part['attributes']['TEXCOORD_0'], '<f4', 2).astype(float),
            cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR))

unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
V, F, UV, texture = load(scan)

# The same points on the scan (metres) and in the photo (pixels): eyes, nose, mouth, brows.
marks3 = np.array([(-.059, .245, .092), (-.048, .244, .089), (.014, .244, .077), (.025, .242, .071), (-.030, .205, .106),
                   (.007, .203, .096), (-.007, .198, .114), (-.037, .176, .106), (.011, .173, .097), (-.011, .184, .112),
                   (-.012, .164, .109), (-.075, .255, .090), (-.023, .258, .104), (-.006, .258, .101), (.036, .255, .066)])
marks2 = np.array([(349, 422), (381, 425), (535, 421), (568, 426), (410, 530), (504, 529), (458, 549), (399, 600),
                   (518, 599), (456, 586), (457, 637), (315, 390), (421, 390), (474, 384), (600, 392)], float)
FLIP = np.diag([1., -1., -1.])            # the scan's axes to the camera's: y down, z away
camera = np.array([[1300., 0, 470], [0, 1300, 437], [0, 0, 1]])
_, r, t = cv2.solvePnP(marks3 @ FLIP, marks2, camera, None, flags=cv2.SOLVEPNP_SQPNP)
r, t = cv2.solvePnPRefineLM(marks3 @ FLIP, marks2, camera, None, r, t)
turn = FLIP @ cv2.Rodrigues(r)[0].T       # row vectors: scan to camera
SQUARE = np.radians(5)                    # the photo was taken from slightly to one side; face forward
c, s = np.cos(SQUARE), np.sin(SQUARE)
turn2 = turn @ np.diag([1., 1, -1]) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
eye_mid = marks3[1:3].mean(0) @ turn2
SCALE = 154 * K / np.linalg.norm(marks3[2] - marks3[1])
ORIGIN = np.array([452., 573, 0])
G = (V @ turn2 - eye_mid) * SCALE + ORIGIN

def to_photo(p):
    """Where a point on the head appears in the photo, nudged so the landmarks land exactly."""
    q = ((p - ORIGIN) / SCALE + eye_mid) @ turn2.T @ turn + t.ravel()
    return q[:, :2] / q[:, 2:] * camera[0, 0] + camera[:2, 2]
def nudged(p):
    q = to_photo(p)
    w = np.exp(-((q[:, None] - at_marks[None]) ** 2).sum(2) / (2 * 28 ** 2))
    return q + (w @ off_marks) / (w.sum(1, keepdims=True) + 0.15)
at_marks = to_photo((marks3 @ turn2 - eye_mid) * SCALE + ORIGIN)
off_marks = marks2 - at_marks
print('landmarks, average miss before nudging: %.1f px' % np.linalg.norm(off_marks, axis=1).mean())

def read(image, x, y):
    """Read an image between its pixels at any number of points."""
    n, wide = len(x), 1024
    table = lambda a: np.pad(a, (0, -n % wide)).reshape(-1, wide).astype(np.float32)
    return cv2.remap(image.astype(np.float32), table(x), table(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:n]
def look(image, q):
    """Read one of the photo maps at photo positions."""
    return read(image, (q[:, 0] - X0) * K, (q[:, 1] - Y0) * K)

# Smooth normals. Vertices along texture seams are duplicated, so join them first.
_, join = np.unique(np.round(V, 6), axis=0, return_inverse=True)
join = join.ravel()
flat = np.cross(G[F[:, 1]] - G[F[:, 0]], G[F[:, 2]] - G[F[:, 0]])
if (flat[:, 2] * (G[F].mean(1)[:, 2] > 0)).sum() < 0: flat = -flat
N = np.zeros((join.max() + 1, 3))
for k in range(3): np.add.at(N, join[F[:, k]], flat)
N = unit(N[join])

rng = np.random.default_rng(7)
def sprinkle(P, tri, n):
    """n random points spread evenly over triangles: triangle index and corner weights."""
    area = np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)
    f = rng.choice(len(tri), n, p=area / area.sum())
    a, b = rng.random(n), rng.random(n)
    over = a + b > 1
    a[over], b[over] = 1 - a[over], 1 - b[over]
    return f, np.stack([1 - a - b, a, b], 1)
def mix(values, tri, f, w):
    return (values[tri[f]] * w[..., None]).sum(1)

texture_grey = cv2.GaussianBlur(cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY), (0, 0), 0.8).astype(np.float32)
def texel(uv):
    h, w = texture_grey.shape
    return read(texture_grey, uv[:, 0] * w - .5, uv[:, 1] * h - .5)

# The skull: an ellipsoid through the forehead. It carries the forehead up under the curls, and is the bald head.
SKULL, RADII = np.array([452., 462, -262]), np.array([300., 292, 350])
def on_skull(p):
    d = (p - SKULL) / RADII
    e = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    return SKULL + e * RADII, unit(e / RADII)

# Where hair ends along the side of the head: over the temple, down the sideburn, over the ear.
side_z = [-600, -480, -400, -300, -235, -200, -140, -60, 0]
side_y = [660, 620, 598, 612, 660, 600, 520, 450, 400]
deep, deeper = distance(~hair) > 42, distance(~hair) > 110
def is_hair(p, mask=hair, under=0):
    """True where a point is covered by hair. Skin runs on a little way under it, so no gap shows as the head turns."""
    front = (look(mask, nudged(p)) > 0.5) & (p[:, 1] < np.interp(p[:, 2], side_z, side_y) + 60 - under)   # not the sideburns
    beside = p[:, 1] < np.interp(p[:, 2], side_z, side_y) - under
    return np.where(p[:, 2] > -75, front, beside) & (p[:, 1] < 670)

# ---------------------------------------------------------------- the hair volume

# Distance from the skull's middle to the scanned hair in every direction, smoothed, then stretched to the photo's outline.
AZ, EL = 144, 73                           # 2.5 degree steps around the viewing axis and away from it
def polar(d):
    d = unit(d)
    return np.arctan2(d[:, 1], d[:, 0]), np.arccos(np.clip(d[:, 2], -1, 1))
def lookup(grid, th, ph):
    x, y = (th + np.pi) / (2 * np.pi) * AZ, ph / np.pi * (EL - 1)
    wrapped = np.hstack([grid, grid[:, :2]]).astype(np.float32)
    return read(wrapped, x, y)
def smooth_grid(value, weight, sigma):
    pad = lambda a: np.hstack([a[:, -36:], a, a[:, :36]])
    g = lambda a: cv2.GaussianBlur(pad(a).astype(np.float32), (0, 0), sigma)[:, 36:-36]
    return g(value * weight) / (g(weight) + 1e-6)
th_g, ph_g = np.meshgrid(np.arange(AZ) / AZ * 2 * np.pi - np.pi, np.arange(EL) / (EL - 1) * np.pi)
dirs = np.stack([np.sin(ph_g) * np.cos(th_g), np.sin(ph_g) * np.sin(th_g), np.cos(ph_g)], -1).reshape(-1, 3)
skull_r = (1 / np.linalg.norm(dirs / RADII, axis=1)).reshape(EL, AZ)

f, w = sprinkle(G, F, 400000)
p, shade = mix(G, F, f, w), texel(mix(UV, F, f, w))
d = p - SKULL
dist = np.linalg.norm(d, axis=1)
ok = (shade < 70) & (p[:, 1] < 560) & (p[:, 2] > -480) & (dist < 560) & (dist > 290)
ok &= (p[:, 1] < 440) | (p[:, 2] < -130)     # not the brows
th, ph = polar(d[ok])
cell = np.round(ph / np.pi * (EL - 1)).astype(int) * AZ + np.round((th + np.pi) / (2 * np.pi) * AZ).astype(int) % AZ
total, number = np.bincount(cell, dist[ok], EL * AZ), np.bincount(cell, minlength=EL * AZ)
found = (total / np.maximum(number, 1)).reshape(EL, AZ)
known = (number.reshape(EL, AZ) > 0).astype(float)
puff = smooth_grid(np.where(known > 0, found / skull_r, 1.3), known + 0.03, 3.2)
hair_r = skull_r * np.clip(puff, 1.08, 1.6)

# The photo's outline of the hair, and the outline this volume would have in the photo.
def outline_of(points):
    a = np.arctan2(points[:, 1] - centre2[1], points[:, 0] - centre2[0])
    b = np.hypot(*(points - centre2).T)
    k = np.floor((a + np.pi) / (2 * np.pi) * AZ).astype(int) % AZ
    best = np.zeros(AZ)
    np.maximum.at(best, k, b)
    return best
centre2 = to_photo(SKULL[None])[0]
hy, hx = np.nonzero(cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9))))
target = outline_of(np.stack([hx / K + X0, hy / K + Y0], 1))
now = outline_of(to_photo(SKULL + dirs * hair_r.reshape(-1, 1)))
above = (np.sin(th_g[0]) < 0.12) & (target > 100)
ratio = np.where(above, target / np.maximum(now, 1), 1.0).clip(0.8, 1.25)
ratio = smooth_grid(np.tile(ratio, (EL, 1)), np.tile(np.where(above, 1, 0.05), (EL, 1)), 2.2)
hair_r = hair_r * (1 + (ratio - 1) * np.sin(np.minimum(ph_g, np.pi / 2)) ** 2)

# Texture for the hair: straight through the camera in front. The sides use a patch of the photo's curls, mirrored to fill.
photo_hair = (hair & (grey < 150)).astype(np.float32)
inner = cv2.erode(photo_hair, np.ones((5, 5)))
curl_mask = blur(inner, 1.5)
curl_map = blur(curls * inner, 1.0) / (blur(inner, 1.0) + 1e-3)
def band(fine, wide):
    a = blur(curl_map, fine) - blur(curl_map, wide)
    return np.clip(a / (2.5 * a[hair].std()), -1, 1)
loops = blur((0.3 * band(2, 8) + 0.8 * band(5, 22)) * curl_mask, 1.2)      # relief: strands within locks
PATCH = (592, 212, 700, 384)
def fold(a, lo, hi):
    a = np.mod(a, 2 * (hi - lo))
    return lo + np.minimum(a, 2 * (hi - lo) - a)
def hair_photo(p):
    _, ph = polar(p - SKULL)
    k = smooth(np.radians(56), np.radians(68), ph)[:, None]
    patch = np.stack([fold(p[:, 2] / K + 2000, PATCH[0], PATCH[2]), fold(p[:, 1] / K + 2000, PATCH[1], PATCH[3])], 1)
    return to_photo(p), patch, k[:, 0]
def look2(image, q):
    front, patch, k = q
    return look(image, front) * (1 - k) + look(image, patch) * k
def strands(q):
    read_at = look2 if isinstance(q, tuple) else look
    return np.clip(0.45 * read_at(curl_map, q) + 0.5 * (0.5 + 0.6 * read_at(loops, q)), 0, 1)
RELIEF = 24
def hair_surface(d):
    th, ph = polar(d)
    base = SKULL + d * lookup(hair_r, th, ph)[:, None]
    q = hair_photo(base)
    return base, q, SKULL + d * (lookup(hair_r, th, ph) + RELIEF * look2(loops, q))[:, None]

# ---------------------------------------------------------------- the dots

middle = G[F].mean(1)
near = (middle[:, 0] > 40) & (middle[:, 0] < 900) & (middle[:, 1] > 310) & (middle[:, 1] < 1100) & (middle[:, 2] > -520)
HEAD = F[near]

def candidates(n):
    """Far more points than needed, each with everything a dot stores, plus how tightly to pack it."""
    # Skin, from the scan.
    f, w = sprinkle(G, HEAD, int(n * 8))
    p = mix(G, HEAD, f, w)
    near = (p[:, 0] > 60) & (p[:, 0] < 880) & (p[:, 1] > 330) & (p[:, 1] < 1080) & (p[:, 2] > -500)
    f, w, p = f[near], w[near], p[near]
    m, shade = unit(mix(N, HEAD, f, w)), texel(mix(UV, HEAD, f, w))
    x, y, z = p.T
    jaw = np.interp(z, [-480, -400, -340, -290, -200, -60, 60], [800, 845, 850, 905, 985, 1062, 1075])
    temple = (np.abs(x - 452) > 235) & (y > 428 + 16 * np.sin(x / 13)) & (z < np.where(x > 840, -20, 40))     # the scan's side hair runs on under the hair volume
    keep = (y < jaw) & (~is_hair(p, deep, 75) | temple & (z > -230))
    keep &= ~((y < 470) & (z > -60) & fringe(p) & ~temple)   # the scan's own fringe
    keep &= ~((z < -250) & (np.abs(x - 452) < 262))                     # inside or behind the head
    keep &= ~((shade > 165) & (z < -200)) & ~((z < -400) & (y < 610))   # wall
    keep &= ~((x > 452) & (y < np.interp(z, [-480, -400, -330, -300, -290], [700, 665, 625, 590, 0])))   # a scrap behind one ear
    loose = np.clip((jaw - y) / 45, 0.0, 1)
    keep &= rng.random(len(p)) < 0.15 + 0.85 * loose
    scanned = (p[keep], m[keep], shade[keep])
    # Skin the scan's fringe covered but the photo shows, from the skull.
    f, w = sprinkle(ball, ball_faces, int(n * 4))
    q, _ = on_skull(mix(ball, ball_faces, f, w))
    q, qn = brow_line(q)
    keep = (q[:, 1] < 480) & (q[:, 2] > -170) & ~is_hair(q, deeper, 100) & (fringe(q) | (q[:, 2] < -20))
    q, qn = q[keep], qn[keep]
    p = np.vstack([scanned[0], q]); m = np.vstack([scanned[1], qn]); shade = np.r_[scanned[2], np.full(len(q), -1.)]
    s2 = nudged(p)
    facing = m @ np.array([0, 0, 1.])
    seen = smooth(0.25, 0.55, facing) * smooth(0.6, 1.0, look(blur(face & ~hair, 3), s2)) * smooth(-230, -120, p[:, 2])
    seen[shade < 0] = 1
    side = np.clip(0.5 + (shade - 98) / 190, 0.06, 0.8)
    skin_tone = look(albedo, s2) * seen + side * (1 - seen)
    plain_tone = look(under, s2) * seen + side * (1 - seen)
    covered = smooth(0.05, 0.6, look(blur(hair, 5), s2)) * (p[:, 1] < 480)
    skin_tone = skin_tone * (1 - covered) + 0.3 * covered      # the shadow under the curls
    plain_tone = plain_tone * (1 - covered) + 0.5 * covered
    kind = np.full(len(p), BASE)
    kind[(look(eyes, s2) > 0.5) & (seen > 0.5)] = EYES
    kind[((look(hairline, s2) > 0.5) | (covered > 0.2)) & (seen > 0.5)] = HAIRLINE
    # The sideburns stay on the scan's own surface, and turn to skin on a bald head.
    burn = (shade >= 0) & (shade < 60) & (p[:, 1] < 660) & (p[:, 2] < -40) & (p[:, 2] > -270) & (kind != EYES)
    tucked = (p[:, 2] < -60) & (p[:, 1] < np.interp(p[:, 2], side_z, side_y) + 25) & (kind != EYES) & ((p[:, 2] > -285) | (p[:, 1] < 590))
    off_skull = np.linalg.norm((p - SKULL) / RADII, axis=1)
    tucked |= (off_skull > 1.05) & (np.abs(p[:, 0] - 452) > 235) & (p[:, 1] < 420 + 2.2 * (np.abs(p[:, 0] - 452) - 235) + 12 * np.sin(p[:, 2] / 9))
    skin_tone[burn] = np.minimum(skin_tone, side)[burn]
    skin_tone[tucked] = strands(hair_photo(p[tucked])[1])
    burn |= tucked
    kind[burn], plain_tone[burn] = HAIRLINE, 0.5
    kind[burn & (off_skull > 1.03) & (p[:, 1] < 600)] = HAIR     # scanned hair draws in when bald
    r2 = np.minimum(np.hypot((s2[:, 0] - 379) / 52, (s2[:, 1] - 425) / 23), np.hypot((s2[:, 0] - 535) / 53, (s2[:, 1] - 421) / 23))
    pack = 1 + 0.6 * look(np.clip(detail / 0.15, 0, 1), s2) * seen * (1 - covered) + 1.4 * np.exp(-(r2 / 1.1) ** 4) * seen
    # Hair.
    f, w = sprinkle(shell, ball_faces, int(n * 9))
    d = unit(mix(shell, ball_faces, f, w) - SKULL)
    outer = SKULL + d * lookup(hair_r, *polar(d))[:, None]
    front = look(cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))), to_photo(outer)) > 0.5
    front &= outer[:, 1] < np.interp(outer[:, 2], side_z, side_y) + 60 + 25 * np.sin(outer[:, 2] / 9)
    beside = outer[:, 1] < np.interp(outer[:, 2], side_z, side_y) + 42 + 14 * np.sin(outer[:, 2] / 9) + 40 * np.exp(-((outer[:, 2] + 165) / 40) ** 2)
    wide = np.abs(outer[:, 0] - 452) > 235                 # the front and side hair overlap here, so no slit opens between them
    d = d[np.where(outer[:, 2] > -75, front | (((outer[:, 2] < -20) | (wide & (outer[:, 2] < 60))) & beside) | (outer[:, 1] < 200), beside) & (outer[:, 2] > -500)]
    base, s2, h = hair_surface(d)
    a = unit(np.cross(d, [0.31, 0.17, 0.93])); b = np.cross(d, a)
    e = 0.011
    ta = hair_surface(unit(d + a * e))[2] - hair_surface(unit(d - a * e))[2]
    tb = hair_surface(unit(d + b * e))[2] - hair_surface(unit(d - b * e))[2]
    hn = unit(np.cross(ta, tb)); hn *= np.sign((hn * d).sum(1, keepdims=True))
    back = smooth(-500, -400, base[:, 2])
    stay = rng.random(len(h)) < back
    h, hn, s2 = h[stay], hn[stay], tuple(a[stay] for a in s2)
    strand = strands(s2)
    P = np.vstack([p, h]); M = np.vstack([m, hn])
    # Dots are spaced for the front view, with enough on the sides to turn the head.
    pack = np.r_[pack, np.full(len(h), 0.75)] * (0.42 + 0.58 * np.clip(M[:, 2], 0, 1))
    return (P, M, np.r_[skin_tone, strand], np.r_[plain_tone, np.full(len(h), 0.5)], np.r_[kind, np.full(len(h), HAIR)], pack)

ball = SKULL + dirs * skull_r.reshape(-1, 1)
shell = SKULL + dirs * hair_r.reshape(-1, 1)
rows = np.arange((EL - 1) * AZ).reshape(EL - 1, AZ)
quad = np.stack([rows, np.roll(rows, -1, 1), rows + AZ, np.roll(rows, -1, 1) + AZ], -1).reshape(-1, 4)
ball_faces = np.vstack([quad[:, :3], quad[:, 1:]])
# Where the scan has usable forehead, seen from the front.
f, w = sprinkle(G, F, 900000)
p, shade = mix(G, F, f, w), texel(mix(UV, F, f, w))
have = np.zeros((1200, 1000), np.uint8)
good = (p[:, 2] > -60) & (p[:, 1] > 330) & (p[:, 1] < 520) & (p[:, 0] > 0) & (p[:, 0] < 1000) & ((shade >= 52) | (p[:, 1] >= 470))
have[p[good, 1].astype(int), p[good, 0].astype(int)] = 1
have = cv2.morphologyEx(have, cv2.MORPH_CLOSE, np.ones((9, 9)))
have[:330] = 0
have = cv2.erode(have, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))     # its edge curls up into the fringe
have[455:520, 120:780] = 1
def fringe(q):
    return have[q[:, 1].astype(int).clip(0, 1199), q[:, 0].astype(int).clip(0, 999)] == 0
# How far the scanned forehead sits in front of the skull, carried on upward so that the two join smoothly.
def skull_z(x, y):
    return SKULL[2] + RADII[2] * np.sqrt(np.clip(1 - ((x - SKULL[0]) / RADII[0]) ** 2 - ((y - SKULL[1]) / RADII[1]) ** 2, 0.02, 1))
use = good & ~fringe(p) & (p[:, 1] < 480)
gap, hits = np.zeros((1200, 1000)), np.zeros((1200, 1000))
np.add.at(gap, (p[use, 1].astype(int), p[use, 0].astype(int)), p[use, 2] - skull_z(p[use, 0], p[use, 1]))
np.add.at(hits, (p[use, 1].astype(int), p[use, 0].astype(int)), 1)
lift, much = np.zeros((1200, 1000)), np.zeros((1200, 1000))
for sigma, share in ((9, 1), (22, 1e-2), (50, 1e-4)):
    lift += share * blur(gap, sigma); much += share * blur(hits, sigma)
lift = blur(lift / (much + 1e-7), 8)
yf, xf = np.mgrid[0:1200, 0:1000].astype(float)
front_z = skull_z(xf, yf) + lift
slope_y, slope_x = np.gradient(blur(front_z, 3))
def brow_line(q):
    x, y = q[:, 0], q[:, 1]
    q = np.stack([x, y, read(front_z, x, y)], 1)
    return q, unit(np.stack([-read(slope_x, x, y), -read(slope_y, x, y), np.ones(len(q))], 1))

SPACING = 862                              # a first guess; a good one saves a pass
def spread(P, pack, target):
    """Pick evenly spaced points, closer together where pack is higher. Finds the spacing that gives the target."""
    def pick(gap):
        radius = gap / np.sqrt(pack)
        size = radius.max()
        cells, kept = {}, []
        keys = np.floor(P / size).astype(int)
        for i, (x, y, z, r2, a, b, c) in enumerate(zip(*P.T.tolist(), (radius ** 2).tolist(), *keys.T.tolist())):
            clash = False
            for u in (a - 1, a, a + 1):
                for v in (b - 1, b, b + 1):
                    for w in (c - 1, c, c + 1):
                        for (x1, y1, z1) in cells.get((u, v, w), ()):
                            if (x - x1) ** 2 + (y - y1) ** 2 + (z - z1) ** 2 < r2:
                                clash = True; break
                        if clash: break
                    if clash: break
                if clash: break
            if not clash:
                cells.setdefault((a, b, c), []).append((x, y, z))
                kept.append(i)
        return kept
    gap = SPACING / np.sqrt(target)
    for _ in range(4):
        kept = pick(gap)
        if target <= len(kept) < 1.02 * target: break
        print('  spacing', round(gap * np.sqrt(target)), 'gave', len(kept))
        gap *= np.sqrt(len(kept) / (1.01 * target))
    return np.array(kept)

# ---------------------------------------------------------------- the photo's dots, given depth

PIVOT, FAR = np.array([456., 580, -210]), 4500     # must match the page: the head turns about PIVOT, seen from FAR away
LOW, SPAN = np.array([-80., -60, -620]), np.array([1200., 1200, 820])
back_turn = turn2.T @ turn
eye_far = (eye_mid @ back_turn + t.ravel())[2]
def as_seen(P, M, is_curl):
    """Scan points and directions as the photo's camera sees them: photo x and y, and depth toward the viewer."""
    q = np.where(is_curl[:, None], to_photo(P), nudged(P))
    far = (((P - ORIGIN) / SCALE + eye_mid) @ back_turn + t.ravel())[:, 2]
    return np.stack([(q[:, 0] - X0) * K, (q[:, 1] - Y0) * K, (eye_far - far) * SCALE], 1), M @ back_turn * [1, 1, -1]
def place(P):
    """Undo the page's perspective, so that a dot at any depth lands exactly on its photo pixel."""
    k = 1 - (P[:, 2:] - PIVOT[2]) / FAR
    return np.hstack([PIVOT[:2] + (P[:, :2] - PIVOT[:2]) * k, P[:, 2:]])

def depth_maps(P, M):
    """Depth and direction of the nearest surface at every photo pixel, with the gaps filled in smoothly."""
    ok = (M[:, 2] > 0.05) & (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
    P, M = P[ok], M[ok]
    P, M = (a[np.argsort(P[:, 2])] for a in (P, M))
    iy, ix = P[:, 1].astype(int), P[:, 0].astype(int)
    near = np.full((H, W), -1e4, np.float32)
    near[iy, ix] = P[:, 2]                          # sorted, so the nearest is written last
    front = P[:, 2] > cv2.dilate(near, np.ones((9, 9)))[iy, ix] - 45
    P, M, iy, ix = P[front], M[front], iy[front], ix[front]
    layers = []
    for value in (P[:, 2], *M.T):
        total, hits = np.zeros((H, W)), np.zeros((H, W))
        np.add.at(total, (iy, ix), value)
        np.add.at(hits, (iy, ix), 1)
        a, b = 0, 0
        for sigma, share in ((2.5, 1), (8, 1e-3), (25, 1e-6), (80, 1e-9)):
            a = a + share * cv2.GaussianBlur(total, (0, 0), sigma); b = b + share * cv2.GaussianBlur(hits, (0, 0), sigma)
        layers.append(a / (b + 1e-30))
    return layers

# The shade of the skin just inside the face, carried outward past the photo's edge, whose outline is darkened by the background.
inner = face & ~hair & (distance(~mask) > 16) & (distance(hair) > 7) & ~grow(brows, 5) & (eye_r > 1.25)
soft_skin = blur(tone * inner, 5) / (blur(inner, 5) + 1e-3)
_, nearest = cv2.distanceTransformWithLabels((~inner).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
by_label = np.zeros(nearest.max() + 1, np.float32)
by_label[nearest[inner]] = soft_skin[inner]
level = blur(by_label[nearest], 6)

YAW, PITCH = 0.38, 0.22                            # how far the page turns the head
def comes_into_view(P, M, solid):
    """Which points can be seen at some allowed turn of the head. solid: everything that can hide them."""
    seen = np.zeros(len(P), bool)
    for yaw in (-YAW, -YAW / 2, 0, YAW / 2, YAW):
        for pitch in (-PITCH, 0, PITCH):
            c, s, c2, s2 = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
            turned = np.array([[c, 0, s], [-s * s2, c2, c * s2], [-s * c2, -s2, c * c2]]).T
            def cells(p):
                q = (p - PIVOT) @ turned
                xy = PIVOT[:2] + q[:, :2] * (FAR / (FAR - q[:, 2:]))
                i = np.floor(xy / 6).astype(int) + 60
                return i[:, 1].clip(0, 319) * 320 + i[:, 0].clip(0, 319), q[:, 2]
            facing = M @ turned[:, 2]
            cell, z = cells(solid)
            front = np.full(320 * 320, -1e9)
            np.maximum.at(front, cell, z)
            cell, z = cells(P)
            seen |= (facing > 0.03) & (z > front[cell] - 28)
    return seen

def scatter(name, photo_target, side_target):
    P, M, scan_tone, _, kind, _ = candidates(88000)
    curl = kind == HAIR
    P, M = as_seen(P, M, curl)
    skin_maps, hair_maps = depth_maps(P[~curl], M[~curl]), depth_maps(P[curl], M[curl])
    ear = lambda p: (np.abs(p[:, 0] - 442) > 240) & (p[:, 1] > 530) & (p[:, 2] < -170)
    # The picture.
    x, y = photo_dots(photo_target)
    iy, ix = y.astype(int), x.astype(int)
    is_curl = feature[iy, ix] == HAIR
    z, nx, ny, nz = (np.where(is_curl, read(h, x, y), read(k, x, y)) for h, k in zip(hair_maps, skin_maps))
    n = unit(np.stack([nx, ny, np.maximum(nz, 0.16)], 1))
    # Near the outline, plain skin remembers the shade further in, for when the head turns and it is no longer an outline.
    calm = np.where((feature[iy, ix] == BASE) & face[iy, ix], level[iy, ix], plain[iy, ix])
    picture = (np.stack([x, y, z], 1), n, tone[iy, ix], calm, feature[iy, ix], np.maximum(rim[iy, ix] * 15, 1))
    # The sides: whatever faces away from the photo, or lies behind something in it.
    inside = (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
    px_, py_ = P[:, 0].clip(0, W - 1).astype(int), P[:, 1].clip(0, H - 1).astype(int)
    shown = inside & grow(mask, 2)[py_, px_]
    depth = np.where(hair, hair_maps[0], skin_maps[0])[py_, px_]
    step = distance(cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0)      # only near the hairline can it come into view
    behind = shown & (P[:, 2] < depth - np.where(curl, 24, 9)) & (step[py_, px_] < 100)
    under_hair = shown & ~curl & hair[py_, px_] & (step[py_, px_] < 100)      # skin the photo shows as hair
    P[under_hair, 2] = np.minimum(P[under_hair, 2], depth[under_hair] - 6)
    away = M[:, 2] < np.where(curl | (np.abs(P[:, 0] - 442) < 190), 0.14, 0.5)      # steep skin has few photo dots, and spreads out as it turns into view
    outside = ~shown & (M[:, 2] > 0)                 # past the photo's outline, such as the ear it hides
    use = np.nonzero((behind & ((M[:, 2] > 0.3) | ~curl)) | (away & (M[:, 2] > -0.75)) | outside | under_hair)[0]
    spare = curl[use] & (rng.random(len(use)) < 0.06)      # hidden in the hair, but needed on the bald head
    use = use[spare | comes_into_view(place(P[use]), M[use], np.vstack([place(picture[0]), place(P[use][M[use, 2] > 0.1])]))]
    print(name, len(use), 'side candidates come into view')
    use = rng.permutation(use)
    use = use[spread(P[use], np.where(ear(P[use]), 2.6, np.where((away | outside)[use], 1.5, 1)), side_target)[:side_target]]
    q = P[use]
    # Continue the picture's own shades around the corner, with the finer detail of the scan's texture.
    qx, qy = q[:, 0].clip(0, W - 1).astype(int), q[:, 1].clip(0, H - 1).astype(int)
    texture_here = scan_tone[use] - 0.46
    row = level[qy, qx] + 0.35 * texture_here
    # An ear reads by its folds: the scan's texture, deepened by its shape.
    ears = ear(q) & ~curl[use]
    lit = M[use] @ unit(np.array([-0.35, -0.45, 0.8]))
    for one in (ears & (q[:, 0] < 442), ears & (q[:, 0] > 442)):
        fold_ = texture_here[one] - np.median(texture_here[one])
        row[one] = 0.36 + 1.5 * fold_ + 0.45 * (lit[one] - np.median(lit[one]))
    row = np.where(inner[qy, qx], tone[qy, qx], row).clip(0.05, 0.85)
    c_use = curl[use]
    burn = (kind[use] == HAIRLINE) & ~inner[qy, qx]
    row = np.where(burn, (row + 0.45 * texture_here).clip(0.1, 0.8), row)       # sideburns, thinning into the skin
    s_tone = np.where(c_use, 0.03 + 0.28 * np.clip(scan_tone[use] - 0.3, 0, 1), row)
    sides = (q, M[use], s_tone, np.where(c_use | burn, 0.62, row), np.where(curl[use], HAIR, np.where(kind[use] == HAIRLINE, HAIRLINE, BASE)), np.zeros(len(use)))
    # Along the hairline the depth jumps from one dot to the next. A wall of dots joins the two, so no gap opens as the head turns.
    solid = np.where(hair, hair_maps[0], skin_maps[0]).astype(np.float32)
    high, low = cv2.dilate(solid, np.ones((3, 3))), cv2.erode(solid, np.ones((3, 3)))
    wall = cv2.erode(mask.astype(np.uint8), np.ones((5, 5))) > 0
    wall &= (step < 1.5) & (high - low > 6)
    wy, wx = np.nonzero(wall)
    rise = (high - low)[wy, wx]
    chance = rise * photo_target / 90000 / np.where(skin_maps[0] > hair_maps[0], 45, 110)[wy, wx]
    many = np.floor(chance + rng.random(len(rise))).astype(int)
    wy, wx, rise = (np.repeat(a, many) for a in (wy, wx, rise))
    fall = [blur(cv2.Sobel(np.where(mask, solid, 0).astype(np.float32), cv2.CV_32F, *o), 4)[wy, wx] for o in ((1, 0), (0, 1))]
    wn = unit(np.stack([-fall[0], -fall[1], 0.8 * np.hypot(*fall) + 1e-6], 1))
    skin_near = skin_maps[0][wy, wx] > hair_maps[0][wy, wx]
    height = low[wy, wx] + rng.random(len(rise)) * rise
    joins = (np.stack([wx + rng.random(len(wx)) * 2 - 0.5, wy + rng.random(len(wy)) * 2 - 0.5, height], 1), wn,
             np.where(skin_near, level[wy, wx], 0.05 + 0.3 * rng.random(len(wx)) ** 2), np.where(skin_near, level[wy, wx], 0.62), np.where(skin_near, BASE, HAIR), np.zeros(len(wx)))
    print(name, len(wx), 'dots along the hairline')
    P, M, shade, under_, kind, edge_ = (np.concatenate(p) for p in zip(picture, sides, joins))
    # The page draws only the first dots on slow devices, so the order must be random.
    mixed = rng.permutation(len(P))
    P, M, shade, under_, kind, edge_ = (a[mixed] for a in (place(P), M, shade, under_, kind, edge_))
    whole = lambda a, top: np.floor(np.clip(a, 0, 1) * top + 0.5).astype(np.uint32)
    grainy = lambda a, top: np.floor(np.clip(a, 0, 1) * top + rng.random(len(a))).clip(0, top).astype(np.uint32)
    x, y, z = ((P - LOW) / SPAN).T
    o = M / np.abs(M).sum(1, keepdims=True)
    flip = o[:, 2] < 0
    ox, oy = o[:, 0].copy(), o[:, 1].copy()
    ox[flip], oy[flip] = ((1 - np.abs(o[:, 1])) * np.where(o[:, 0] < 0, -1, 1))[flip], ((1 - np.abs(o[:, 0])) * np.where(o[:, 1] < 0, -1, 1))[flip]
    words = np.stack([whole(x, 4095) | whole(y, 4095) << 12 | whole(shade, 255) << 24,
                      whole(z, 1023) | whole(ox / 2 + 0.5, 63) << 10 | whole(oy / 2 + 0.5, 63) << 16
                      | grainy(under_, 15) << 22 | np.round(edge_).astype(np.uint32) << 26 | kind.astype(np.uint32) << 30], 1)
    words.astype('<u4').tofile(f'src/assets/portrait/{name}.bin')
    print(name, len(picture[0]), 'photo dots +', len(words) - len(picture[0]), 'side dots,', words.nbytes // 1024, 'KB; box', P.min(0).round(), P.max(0).round())
    if preview:
        view = lambda a: cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        z = np.where(hair, hair_maps[0], skin_maps[0]).clip(-350, 170) * mask + -350 * ~mask
        cv2.imwrite(f'{preview}/depth.png', np.hstack([view(z), (np.where(hair, hair_maps[3], skin_maps[3]).clip(0, 1) * mask * 255).astype(np.uint8)]))

for name in [only] if only else SIZES:
    scatter(name, *SIZES[name])
