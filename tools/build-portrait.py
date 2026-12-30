"""Turns the local head scan and photo into particle data for the portrait: the front of the head only.

Usage: python3 tools/build-portrait.py content/face-scan.glb content/face-daylight.jpg [small|large] [preview-dir]
Leave out the size to build both. The two are independent, so they can also be built at the same time.
Only the dots are written to the site. The scan and the photo are never copied.
Needs numpy and opencv-python. The outlines, landmarks and trims fit this scan and this photo; re-measure for new ones.

Where things come from
  the picture    the photo. It supplies the face and the front of the hair.
  the depth      the scan. Every photo dot is given its distance and facing direction from the scan, seen through the
                 photo's own camera. Curls scan badly, so the hair is a smoothed volume with the photo's curls in relief.
  the sides      extra dots from the scan (ears, sideburns, stubble, jaw), in the scan's own shades matched to the photo.
                 They fill the surface only where the photo's dots leave room, so both together are evenly spaced.
                 Some are only for the bald head, and the page hides them otherwise.
  the solid      solid.bin: a coarse mesh of the head, slightly shrunk. Never seen; it hides the dots on the far side.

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
SIZES = {'small': 30000, 'large': 90000}      # photo dots at most; the sides get as many as match them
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
side_y = [600, 590, 575, 560, 575, 560, 500, 440, 400]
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

def scan_skin(p, shade):
    """Which scan points are skin to keep: no neck, wall, fringe or inside of the head."""
    x, y, z = p.T
    right = x > 452
    jaw = np.where(right, np.interp(z, [-420, -330, -290, -250, -200, -130, -60, 60], [800, 806, 850, 925, 992, 1040, 1062, 1075]),
                   np.interp(z, [-500, -400, -330, -300, -260, -200, -120, 0, 60], [806, 816, 822, 880, 948, 1008, 1048, 1066, 1075]))
    temple = (np.abs(x - 452) > 235) & (y > 428 + 16 * np.sin(x / 13)) & (z < np.where(x > 840, -20, 40))     # the scan's side hair runs on under the hair volume
    whole_ear = in_ear(p)
    keep = (y < jaw) & (~is_hair(p, deep, 75) | temple & (z > -230))
    keep &= ~((y < 470) & (z > -60) & fringe(p) & ~temple)   # the scan's own fringe
    keep &= ~((z < -250) & (np.abs(x - 452) < 262))                     # inside or behind the head
    keep &= ~((shade > 165) & (z < -200)) & ~((z < -400) & (y < 610))   # wall
    keep &= ~((z < np.where(right, -385, -300)) & ~whole_ear)           # behind the ears
    return keep | whole_ear & (np.abs(x - 452) > 240) & (shade < 190)

def hair_there(outer):
    """Which points of the hair volume are hair."""
    front = look(cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))), to_photo(outer)) > 0.5
    front &= outer[:, 1] < np.interp(outer[:, 2], side_z, side_y) + 60 + 25 * np.sin(outer[:, 2] / 9)
    beside = outer[:, 1] < np.interp(outer[:, 2], side_z, side_y) + 30 + 10 * np.sin(outer[:, 2] / 9) + 6 * np.sin(outer[:, 2] / 4.1)
    wide = np.abs(outer[:, 0] - 452) > 235                 # the front and side hair overlap here, so no slit opens between them
    return np.where(outer[:, 2] > -75, front | (((outer[:, 2] < -20) | (wide & (outer[:, 2] < 60))) & beside) | (outer[:, 1] < 200), beside) & (outer[:, 2] > -500)

def candidates(n):
    """Far more points than needed, each with everything a dot stores, plus how tightly to pack it."""
    # Skin, from the scan.
    f, w = sprinkle(G, HEAD, int(n * 8))
    p = mix(G, HEAD, f, w)
    near = (p[:, 0] > 60) & (p[:, 0] < 880) & (p[:, 1] > 330) & (p[:, 1] < 1080) & (p[:, 2] > -500)
    f, w, p = f[near], w[near], p[near]
    m, shade = unit(mix(N, HEAD, f, w)), texel(mix(UV, HEAD, f, w))
    keep = scan_skin(p, shade)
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
    d = d[hair_there(outer)]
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
    return (P, M, np.r_[skin_tone, strand], np.r_[plain_tone, np.full(len(h), 0.5)], np.r_[kind, np.full(len(h), HAIR)],
            np.r_[in_ear(p) & (shade >= 0), np.zeros(len(h), bool)], np.r_[shade, np.full(len(h), -1.)])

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

YAW, PITCH = 0.11, 0.11                            # the page turns the head up to 0.087 (5 degrees) any way; a little to spare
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

# The ears, outlined on the scan from the side: depth and height. One for each side of the head.
EARS = [np.array(e, np.float32) for e in (
    [(-222, 700), (-240, 610), (-285, 566), (-340, 580), (-385, 640), (-375, 710), (-345, 775), (-300, 810), (-262, 800), (-236, 750)],
    [(-284, 720), (-295, 640), (-325, 605), (-375, 584), (-440, 582), (-490, 615), (-492, 665), (-455, 735), (-405, 800), (-340, 822), (-298, 800)])]
def in_ear(G_):
    """Which scan points belong to an ear."""
    out = np.zeros(len(G_), bool)
    for one, outline in zip((G_[:, 0] > 452, G_[:, 0] < 452), EARS):
        m = np.zeros((1200, 1200), np.uint8)
        cv2.fillPoly(m, [np.round(outline + (700, 0)).astype(np.int32)], 1)
        out |= one & (m[G_[:, 1].astype(int).clip(0, 1199), (G_[:, 2] + 700).astype(int).clip(0, 1199)] > 0)
    return out

def fill(placed, new, gap):
    """Add the new points that keep their own gap from everything already there, so both together are evenly spaced."""
    size = gap.max()
    cells, kept = {}, []
    for p in placed.tolist():
        cells.setdefault((int(p[0] // size), int(p[1] // size), int(p[2] // size)), []).append(p)
    around = [(a, b, c) for a in (0, -1, 1) for b in (0, -1, 1) for c in (0, -1, 1)]
    for i, (p, r2) in enumerate(zip(new.tolist(), (gap ** 2).tolist())):
        a, b, c = int(p[0] // size), int(p[1] // size), int(p[2] // size)
        for da, db, dc in around:
            near = cells.get((a + da, b + db, c + dc))
            if near and any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 < r2 for q in near): break
        else:
            cells.setdefault((a, b, c), []).append(p)
            kept.append(i)
    return np.array(kept, int)

def pack_words(P, M, shade, under_, kind, edge_):
    whole = lambda a, top: np.floor(np.clip(a, 0, 1) * top + 0.5).astype(np.uint32)
    grainy = lambda a, top: np.floor(np.clip(a, 0, 1) * top + rng.random(len(a))).clip(0, top).astype(np.uint32)
    x, y, z = ((P - LOW) / SPAN).T
    o = M / np.abs(M).sum(1, keepdims=True)
    flip = o[:, 2] < 0
    ox, oy = o[:, 0].copy(), o[:, 1].copy()
    ox[flip], oy[flip] = ((1 - np.abs(o[:, 1])) * np.where(o[:, 0] < 0, -1, 1))[flip], ((1 - np.abs(o[:, 0])) * np.where(o[:, 1] < 0, -1, 1))[flip]
    return np.stack([whole(x, 4095) | whole(y, 4095) << 12 | whole(shade, 255) << 24,
                     whole(z, 1023) | whole(ox / 2 + 0.5, 63) << 10 | whole(oy / 2 + 0.5, 63) << 16
                     | grainy(under_, 15) << 22 | np.round(edge_).astype(np.uint32) << 26 | np.asarray(kind).astype(np.uint32) << 30], 1).astype('<u4')

# ---------------------------------------------------------------- the surface, seen by the photo's camera

S_P, S_M, S_tone, _, S_kind, S_ear, S_shade = candidates(150000)
S_curl = S_kind == HAIR
S_P, S_M = as_seen(S_P, S_M, S_curl)
skin_maps, hair_maps = depth_maps(S_P[~S_curl & ~S_ear], S_M[~S_curl & ~S_ear]), depth_maps(S_P[S_curl], S_M[S_curl])
# Hair lies on the skin. Where the scanned skin came out in front of the hair, bring the hair forward.
bare = np.zeros((H, W))
u_ = ~S_curl & (S_P[:, 0] >= 0) & (S_P[:, 0] < W) & (S_P[:, 1] >= 0) & (S_P[:, 1] < H) & (S_M[:, 2] > 0.05)
np.add.at(bare, (S_P[u_, 1].astype(int), S_P[u_, 0].astype(int)), 1)
near_skin = np.clip(blur(bare > 0, 5) * 4, 0, 1)
lift_ = np.maximum(skin_maps[0] + 8 - hair_maps[0], 0) * near_skin * hair
hair_maps[0] = np.maximum(hair_maps[0], hair_maps[0] + np.maximum(blur(lift_, 3), lift_)).astype(np.float32)
FRONT = np.where(hair, hair_maps[0], skin_maps[0]).astype(np.float32)
photo_ear = grow(ear, 3) & ~face & ~hair
drawn = mask & ~photo_ear                          # the ears are the scan's, whole, so they turn as one piece
step = distance(cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0)      # pixels from the hairline

# The scan's own shades (sideburns, stubble, folds of the ears), matched to the photo where both show the same skin.
sx, sy = S_P[:, 0].clip(0, W - 1).astype(int), S_P[:, 1].clip(0, H - 1).astype(int)
within = (S_P[:, 0] >= 0) & (S_P[:, 0] < W) & (S_P[:, 1] >= 0) & (S_P[:, 1] < H)
on_front = within & ~S_curl & ~S_ear & (S_P[:, 2] > skin_maps[0][sy, sx] - 20) & (S_M[:, 2] > 0.1)
total, hits = np.zeros((H, W)), np.zeros((H, W))
real = on_front & (S_shade >= 0)
np.add.at(total, (sy[real], sx[real]), S_shade[real]); np.add.at(hits, (sy[real], sx[real]), 1)
scan_grey = (blur(total, 2) + 1e-4 * blur(total, 9)) / (blur(hits, 2) + 1e-4 * blur(hits, 9) + 1e-9)
both = inner & (blur(hits, 2) > 0.05)
levels = np.linspace(1, 99, 30)
from_grey, to_tone = np.percentile(scan_grey[both], levels), np.percentile(blur(tone, 2)[both], levels)
def matched(grey_):
    return np.interp(grey_, from_grey, to_tone, left=None) - np.clip(from_grey[0] - grey_, 0, 60) * 0.002
miss = tone - matched(scan_grey)
shift = blur(miss * both, 14) / (blur(both, 14) + 1e-3)
by_label[:] = 0
by_label[nearest[inner]] = shift[inner]
shift, beyond = blur(by_label[nearest], 10), distance(inner)
def side_shade(x, y, grey_):
    """The shade of skin the photo does not show well: the scan's, eased into the photo's at the join."""
    ix, iy = x.clip(0, W - 1).astype(int), y.clip(0, H - 1).astype(int)
    off = np.hypot(beyond[iy, ix], np.hypot(x - ix, y - iy))
    return (matched(grey_) + shift[iy, ix] * np.exp(-off / 90)).clip(0.04, 0.9)
edge_shade = side_shade(xx.ravel(), yy.ravel(), scan_grey.ravel()).reshape(H, W)

def scatter(name, photo_target):
    # The picture.
    x, y = photo_dots(photo_target)
    here = drawn[y.astype(int), x.astype(int)]
    x, y = x[here], y[here]
    iy, ix = y.astype(int), x.astype(int)
    is_curl = feature[iy, ix] == HAIR
    z, nx, ny, nz = (np.where(is_curl, read(h, x, y), read(k, x, y)) for h, k in zip(hair_maps, skin_maps))
    n = unit(np.stack([nx, ny, np.maximum(nz, 0.16)], 1))
    calm = np.where((feature[iy, ix] == BASE) & face[iy, ix], edge_shade[iy, ix], plain[iy, ix])
    picture = (np.stack([x, y, z], 1), n, tone[iy, ix], calm, feature[iy, ix], np.maximum(rim[iy, ix] * 15, 1))
    gap = 0.76 * np.sqrt((weight * mask).sum() / photo_target)

    # The sides: the same surface, wherever the photo's dots leave room on it.
    P, M = S_P.copy(), S_M
    depth = np.where(hair, hair_maps[0], skin_maps[0])[sy, sx]
    shown = within & drawn[sy, sx]
    same = shown & (S_curl == hair[sy, sx]) & ~S_ear & (np.abs(P[:, 2] - depth) < 26) & (M[:, 2] > 0.05)
    P[same, 2] = depth[same]                         # on the very surface the photo's dots lie on
    under_hair = shown & ~S_curl & hair[sy, sx]      # skin the photo shows as hair
    under_hair &= ~((np.abs(P[:, 0] - 452) > 235) & (P[:, 1] > 540))      # but not the sideburns, which show beside the ears
    hidden = shown & ~same & ~S_ear & (step[sy, sx] > 90) & (M[:, 2] > 0.4)
    spare = S_curl & hidden & (rng.random(len(P)) < 0.02)
    # From the front, the photo decides where the head ends. Only the ears may stand out past it.
    astray = np.where(S_curl, ~(within & grow(mask, 3)[sy, sx]), ~(within & grow(mask, 7)[sy, sx])) & ~S_ear
    # What only a bald head shows: the skin under the hair, and some of the hair to become its scalp around the sides.
    under_all = under_hair & (P[:, 1] < 640)
    scalp = S_curl & (np.abs(P[:, 0] - 452) > 150) & (P[:, 2] < 0) & (M[:, 2] > -0.6)
    ok = ~astray & ~under_hair & (~hidden | spare) & (M[:, 2] > -0.75) & ~(same & (M[:, 2] > 0.75))
    use = np.nonzero(ok)[0]
    use = use[comes_into_view(place(P[use]), M[use], np.vstack([place(picture[0]), place(P[use][M[use, 2] > 0.1])]))]
    use = rng.permutation(use)
    use = use[fill(picture[0], P[use], gap * np.where(S_ear[use], 0.85, np.where(S_curl[use], 1.3, 1.0)))]
    count = len(use)
    extra = np.nonzero(under_all | scalp)[0]
    skins = np.vstack([place(picture[0][~is_curl]), place(P[under_all])])
    extra = np.r_[extra[under_all[extra]][comes_into_view(place(P[under_all]), M[under_all], skins)], np.nonzero(scalp)[0]]
    extra = rng.permutation(extra)
    known_skin = np.vstack([picture[0][~is_curl], P[use][~S_curl[use]]])
    extra = extra[fill(known_skin, P[extra], gap * np.where(S_curl[extra], 2.8, 1.4))]
    use = np.r_[use, extra]
    only_bald = np.arange(len(use)) >= count
    q, c_use = P[use], S_curl[use]
    shade_ = side_shade(q[:, 0], q[:, 1], np.where(S_shade[use] < 0, 120, S_shade[use]))
    qx, qy = sx[use], sy[use]
    shade_ = np.where(same[use] & inner[qy, qx], tone[qy, qx], shade_)
    shade_ = np.where((S_shade[use] < 0) & shown[use], np.minimum(tone[qy, qx], shade_), shade_)      # the forehead in the shadow of the curls
    # An ear reads by its folds: the scan's shades, deepened by its shape.
    lit = M[use] @ unit(np.array([-0.35, -0.45, 0.8]))
    for one in (S_ear[use] & (q[:, 0] < 442), S_ear[use] & (q[:, 0] > 442)):
        folds = matched(S_shade[use][one])
        shade_[one] = 0.44 + 1.25 * (folds - np.median(folds)) + 0.22 * (lit[one] - np.median(lit[one]))
    shade_ = shade_.clip(0.04, 0.86)
    side_tone = np.where(c_use, 0.03 + 0.28 * np.clip(S_tone[use] - 0.3, 0, 1), shade_)
    # Marked for the page: scan dots of the hairline kind, and hair with no plain shade, show only on a bald head.
    kind = np.where(c_use, HAIR, np.where(only_bald, HAIRLINE, BASE))
    sides = (q, M[use], side_tone, np.where(c_use, np.where(only_bald, 0, 0.62), np.maximum(shade_, np.where(only_bald, 0.5, 0.3))), kind, np.zeros(len(use)))
    # Along the hairline the depth jumps from one dot to the next. A wall of dots joins the two, so no gap opens as the head turns.
    high, low = cv2.dilate(FRONT, np.ones((3, 3))), cv2.erode(FRONT, np.ones((3, 3)))
    wall = (cv2.erode(drawn.astype(np.uint8), np.ones((5, 5))) > 0) & (step < 1.5) & (high - low > 6)
    wy, wx = np.nonzero(wall)
    rise = (high - low)[wy, wx]
    chance = 0.6 * rise * photo_target / 90000 / np.where(skin_maps[0] > hair_maps[0], 45, 110)[wy, wx]
    many = np.floor(chance + rng.random(len(rise))).astype(int)
    wy, wx, rise = (np.repeat(a, many) for a in (wy, wx, rise))
    fall = [blur(cv2.Sobel(np.where(mask, FRONT, 0).astype(np.float32), cv2.CV_32F, *o), 4)[wy, wx] for o in ((1, 0), (0, 1))]
    wn = unit(np.stack([-fall[0], -fall[1], 0.8 * np.hypot(*fall) + 1e-6], 1))
    skin_near = skin_maps[0][wy, wx] > hair_maps[0][wy, wx]
    height = low[wy, wx] + rng.random(len(rise)) * rise
    joins = (np.stack([wx + rng.random(len(wx)) * 2 - 0.5, wy + rng.random(len(wy)) * 2 - 0.5, height], 1), wn,
             np.where(skin_near, np.minimum(edge_shade, tone)[wy, wx], 0.05 + 0.3 * rng.random(len(wx)) ** 2), np.where(skin_near, edge_shade[wy, wx], 0.62), np.where(skin_near, BASE, HAIR), np.zeros(len(wx)))
    P, M, shade, under_, kind, edge_ = (np.concatenate(p) for p in zip(picture, sides, joins))
    mixed = rng.permutation(len(P))                  # the page draws only the first dots on slow devices, so the order must be random
    P, M, shade, under_, kind, edge_ = (a[mixed] for a in (place(P), M, shade, under_, kind, edge_))
    words = pack_words(P, M, shade, under_, kind, edge_)
    words.tofile(f'src/assets/portrait/{name}.bin')
    print(name, len(x), 'photo dots +', count, 'side dots +', len(use) - count, 'for the bald head +', len(wx), 'at the hairline,', words.nbytes // 1024, 'KB; box', P.min(0).round(), P.max(0).round())

# ---------------------------------------------------------------- the solid head

def solid():
    """A coarse, slightly shrunken copy of the head. It is never seen: it hides the dots on the far side."""
    parts = []
    # The front, as a sheet over the photo. Eroded, so no dot of the picture ever sinks into it.
    G_ = 14
    low = cv2.erode(np.where(drawn, FRONT, 9999).astype(np.float32), np.ones((17, 17)))
    ok = cv2.erode(drawn.astype(np.uint8), np.ones((9, 9))) > 0
    gy, gx = np.mgrid[0:H:G_, 0:W:G_]
    good = ok[gy, gx]
    number = np.where(good, np.cumsum(good.ravel()).reshape(good.shape) - 1, -1)
    a, b, c, d = number[:-1, :-1].ravel(), number[:-1, 1:].ravel(), number[1:, :-1].ravel(), number[1:, 1:].ravel()
    tri = np.vstack([np.stack(t, 1) for t in ((a, b, c), (b, d, c))])
    tri = tri[(tri >= 0).all(1)]
    v = np.stack([gx[good], gy[good], low[gy, gx][good] - np.where(hair[gy, gx][good], 14, 6)], 1).astype(float)
    curl = hair[gy, gx][good]
    normal = unit(np.stack([np.where(curl, h[gy, gx][good], k[gy, gx][good]) for h, k in zip(hair_maps[1:], skin_maps[1:])], 1))
    parts.append((v, normal, np.where(curl, HAIR, BASE), tri, 15))
    def sunk(v, exempt):
        # Behind the picture wherever there is one.
        i, j = np.round(v[:, 1]).astype(int), np.round(v[:, 0]).astype(int)
        on = (i >= 0) & (i < H) & (j >= 0) & (j < W) & ~exempt
        v = v.copy()
        v[on, 2] = np.minimum(v[on, 2], lowest_[i[on], j[on]] - 12)
        return v
    lowest_ = cv2.erode(np.where(drawn, FRONT, 9999).astype(np.float32), np.ones((25, 25)))
    # The sides of the face and the ears, from the scan, with nearby corners merged.
    mid = G[HEAD].mean(1)
    keep = scan_skin(mid, texel(UV[HEAD].mean(1)))
    T = HEAD[keep]
    def seen_in_front(v, m, lowest):
        # The front sheet already covers these.
        i, j = v[:, 1].clip(0, H - 1).astype(int), v[:, 0].clip(0, W - 1).astype(int)
        return ok[i, j] & (v[:, 0] > 0) & (v[:, 0] < W) & (v[:, 1] > 0) & (v[:, 1] < H) & (v[:, 2] > FRONT[i, j] - 40) & (m[:, 2] > lowest)
    used, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 3)
    v, m = as_seen(G[used], N[used], np.zeros(len(used), bool))
    e = in_ear(G[used])
    cell = np.round(v / np.where(e, 9, 15)[:, None]).astype(int) * 2 + e[:, None]
    _, group = np.unique(cell, axis=0, return_inverse=True); group = group.ravel()
    many = np.bincount(group)
    merge = lambda a: np.stack([np.bincount(group, a[:, k]) / many for k in range(3)], 1)
    v, m, e_ = merge(v), unit(merge(m)), np.bincount(group, e) / many > 0.5
    T = group[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    T = T[~seen_in_front(v, m, 0.1)[T].all(1)]
    parts.append((sunk(v - m * 7, e_), m, np.full(len(v), BASE), T, 0))
    # The hair around the sides and the back of the crown.
    AZ2, EL2 = 72, 36
    th, ph = np.meshgrid(np.arange(AZ2) / AZ2 * 2 * np.pi - np.pi, np.arange(EL2) / (EL2 - 1) * np.pi)
    d = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)], -1).reshape(-1, 3)
    outer = SKULL + d * lookup(hair_r, *polar(d))[:, None]
    good = hair_there(outer) & (outer[:, 2] < 40)
    number = np.arange(AZ2 * EL2).reshape(EL2, AZ2)
    a, b, c, e = number[:-1], np.roll(number, -1, 1)[:-1], number[1:], np.roll(number, -1, 1)[1:]
    tri = np.vstack([np.stack([t.ravel() for t in ts], 1) for ts in ((a, b, c), (b, e, c))])
    tri = tri[good[tri].all(1)]
    v, m = as_seen(outer - d * 30, unit(d / RADII), np.ones(len(d), bool))
    tri = tri[~seen_in_front(v, m, 0.1)[tri].all(1)]
    parts.append((sunk(v, np.zeros(len(v), bool)), m, np.full(len(v), HAIR), tri, 0))
    P, M, kind, T, sheet_, start = [], [], [], [], [], 0
    for v, m, k, t_, front_ in parts:
        used, t_ = np.unique(t_, return_inverse=True)
        P.append(v[used]); M.append(m[used]); kind.append(k[used]); T.append(t_.reshape(-1, 3) + start); start += len(used); sheet_.append(np.full(len(used), front_))
    P, M, kind, T = place(np.vstack(P)), np.vstack(M), np.concatenate(kind), np.vstack(T)
    assert len(P) < 65536
    n = len(P)
    words = pack_words(P, M, np.zeros(n), np.zeros(n), kind, np.concatenate(sheet_))
    with open('src/assets/portrait/solid.bin', 'wb') as out:
        out.write(np.array([n, T.size], '<u4').tobytes() + words.tobytes() + T.astype('<u2').tobytes())
    print('solid', n, 'corners,', len(T), 'triangles,', (8 + words.nbytes + T.size * 2) // 1024, 'KB')
    return P, T

if __name__ == '__main__':
    solid()
    for name in [only] if only else SIZES:
        scatter(name, SIZES[name])
