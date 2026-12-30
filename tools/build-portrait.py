"""Turns a local photo into particle data for the home page portrait: the head only, no neck or body.

Usage: python3 tools/build-portrait.py content/face-daylight.jpg [preview-dir]
Only the dots are written to the site. The photo is never copied.
Needs numpy and opencv-python. The outlines below fit this photo; re-measure for a new one.

Each particle is 6 bytes: x and y (12 bits each), tone, plain tone, then feature and rim (4 bits each).
"Rim" is how close the dot is to the outline of the head, which catches the light.
"Plain" is the skin underneath, shown when the hair is off or the eyes are shut.
The glasses are not in the photo. particle-portrait.ts draws them.
"""
import sys
import cv2
import numpy as np

photo, preview = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
BASE, HAIR, EYES, HAIRLINE = range(4)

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
def scatter(name, target):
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
    iy, ix = ys[kept], xs[kept]
    qx, qy = (fx[kept] / W * 4095).astype(np.uint32), (fy[kept] / H * 4095).astype(np.uint32)
    byte = lambda a: (a[iy, ix] * 255).clip(0, 255).astype(np.uint8)
    out = np.stack([qx & 255, (qx >> 8) | ((qy & 15) << 4), qy >> 4, byte(tone), byte(plain),
                    feature[iy, ix] | (np.round(rim[iy, ix] * 15).astype(np.uint8) << 4)], 1).astype(np.uint8)
    out.tofile(f'src/assets/portrait/{name}.bin')
    print(name, len(out), 'dots', out.nbytes // 1024, 'KB')

print('size', W, H, 'area', int(mask.sum()))
scatter('small', 30000)
scatter('large', 90000)

if preview:
    colours = np.array([[200, 200, 200], [60, 60, 60], [40, 40, 230], [200, 120, 0]], np.uint8)
    show = lambda a: cv2.cvtColor((a * mask * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(f'{preview}/maps.png', cv2.resize(np.hstack([np.where(mask[..., None], colours[feature], 255).astype(np.uint8), show(tone), show(plain)]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
