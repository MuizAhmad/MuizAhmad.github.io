/*
 * A 3D portrait made of particles. Plain WebGL, no libraries.
 *
 * From the front it is a photo in dots. Each dot also has the depth and direction
 * of that spot on a scanned head, so the picture turns as a solid thing.
 * The back is missing, so the turn is limited to keep it out of sight.
 *
 * Every dot is a point on a spring, which assembles the face on arrival and pulls
 * it back after a scatter. The GPU does the rest: it turns the head toward the
 * cursor, parts the dots around it, lights them, and applies the
 * face options (hair, eyes, mouth, glasses), so changing one costs nothing.
 *
 * Inspired by "Particle Agent" by @movin (21st.dev), rewritten for a scanned
 * head with no React or Tailwind.
 */
import largeUrl from '../assets/portrait/large.bin?url';
import smallUrl from '../assets/portrait/small.bin?url';

export const FACE_OPTIONS = {
  hair: ['curly', 'bald'],
  eyes: ['open', 'closed'],
  mouth: ['neutral', 'smile'],
  glasses: ['shown', 'hidden'],
} as const;
export type Feature = keyof typeof FACE_OPTIONS;
export type Face = { [K in Feature]: (typeof FACE_OPTIONS)[K][number] };

/** The box the dots are stored in, as written by tools/build-portrait.py. x right, y down, z toward the viewer. */
const LOW = [-80, -60, -620];
const SPAN = [1200, 1200, 820];
/** Feature number for the glasses, which are made here and not stored. */
const GLASSES = 4;
/** The furthest the head turns, in radians. Beyond this the missing back would show. */
const YAW = 0.38;
const PITCH = 0.22;
/** Left alone for this many seconds, the head sways slowly by itself. */
const REST = 5;
/** The point the head turns about, as in the shader. */
const PIVOT = [456, 580, -210];

const VERT = `
attribute vec2 aPos;    // where the dot is now, as an offset from home
attribute vec3 aHome;   // where it belongs on the head
attribute vec3 aNor;    // which way the surface faces there
attribute vec4 aLook;   // tone, plain tone, feature, rim (0 marks a dot for the sides)
attribute float aSeed;
uniform vec2 uCanvas;   // CSS pixels
uniform vec2 uOrigin;
uniform float uScale;
uniform float uDpr;
uniform float uTime;
uniform float uSize;
uniform float uCover;    // above 0: draw the solid head into the depth buffer, with splats this wide
uniform vec2 uGaze;     // yaw and pitch of the head, radians
uniform vec3 uPointer;  // xy: the cursor in head units, z: presence 0..1
uniform float uReach;    // size of the opening: 0.8 well inside the face, 0.35 at its border
uniform vec4 uFace;     // bald, eyes shut, smile, glasses on
uniform float uDark;
uniform vec3 uInk;
uniform vec3 uAccent;
varying vec4 vColor;

const vec2 EYE1 = vec2(308.0, 576.0), EYE2 = vec2(576.0, 569.0), MOUTH = vec2(444.0, 881.0);
const vec3 SKULL = vec3(456.0, 485.0, -262.0), RADII = vec3(280.0, 284.0, 335.0);
const vec3 PIVOT = vec3(456.0, 580.0, -210.0);   // must match tools/build-portrait.py

float is(float id) { return 1.0 - step(0.5, abs(aLook.z * 255.0 - id)); }

// A lash line: a soft dark curve across an eye.
float lash(vec2 c, vec2 r) {
  vec2 q = (aHome.xy - c) / r;
  float curve = 0.35 * (1.0 - q.x * q.x);
  return exp(-pow((q.y - curve) * 3.6, 2.0)) * smoothstep(1.05, 0.8, abs(q.x));
}

vec3 turned(vec3 v) {
  float cy = cos(uGaze.x), sy = sin(uGaze.x), cp = cos(uGaze.y), sp = sin(uGaze.y);
  v = vec3(v.x * cy + v.z * sy, v.y, v.z * cy - v.x * sy);
  return vec3(v.x, v.y * cp + v.z * sp, v.z * cp - v.y * sp);
}

void main() {
  float hair = is(1.0), eyes = is(2.0), hairline = is(3.0), glasses = is(4.0);
  float side = (1.0 - step(0.03, aLook.w)) * (1.0 - glasses);
  vec3 p = aHome;
  vec3 n = aNor;
  float tone = aLook.x;
  float plain = aLook.y;
  float edge = aLook.w;
  float alpha = 1.0;
  // 0 facing the viewer, where the picture is the photo's and nothing else; 1 once the head has turned a little.
  float turn = smoothstep(0.02, 0.16, length(uGaze));

  // Hair highlights are softer on a light page, so the curls stay dark.
  tone *= mix(1.0, mix(0.5, 1.0, uDark), hair);

  // Bald: the curls draw in onto the skull and fade, leaving skin.
  // The top of the skull is close to a circle; below its middle the sides run straight down.
  // Worked out in the flat picture, then moved to the skull's depth.
  vec2 flat2 = PIVOT.xy + (aHome.xy - PIVOT.xy) * 4500.0 / (4500.0 - (aHome.z - PIVOT.z));
  vec2 k = (flat2 - SKULL.xy) / RADII.xy;
  float out1 = length(vec2(k.x, min(k.y, 0.0)));
  float bald = hair * uFace.x;
  float r = min(out1, 1.0);
  vec3 onto = vec3(SKULL.xy + (flat2 - SKULL.xy) / max(out1, 1.0), SKULL.z + RADII.z * sqrt(1.0 - r * r * 0.999));
  onto.xy = PIVOT.xy + (onto.xy - PIVOT.xy) * (4500.0 - (onto.z - PIVOT.z)) / 4500.0;
  vec3 d = (aHome - SKULL) / RADII;
  d /= length(d);
  onto = mix(onto, SKULL + d * RADII, side);
  p = mix(p, onto, bald);
  n = normalize(mix(n, normalize((onto - SKULL) / (RADII * RADII) + vec3(0.0, 0.0, 1e-5)), bald));
  alpha *= 1.0 - bald * smoothstep(0.97, 1.03, out1) * (1.0 - side);
  float bare = max(bald, hairline * uFace.x);
  // Turned, the photo's darkened outline is no longer an outline: it takes the shade of the skin beside it.
  float skin = 1.0 - max(max(hair, eyes), max(hairline, glasses));
  tone = mix(tone, plain, max(bare, skin * (1.0 - side) * turn * smoothstep(0.12, 0.5, aLook.w)));
  edge = mix(edge, smoothstep(0.93, 1.0, out1), bare * (1.0 - side));

  // Closed and blinking eyes draw a lash line over smooth lids.
  float lids = max(lash(EYE1 + vec2(0.0, 7.0), vec2(72.0, 30.0)), lash(EYE2 + vec2(0.0, 7.0), vec2(72.0, 30.0)));
  tone = mix(tone, mix(plain, 0.04, lids), eyes * uFace.y);

  // Smile: a slight upward curve at the corners of the mouth.
  float onFace = smoothstep(-160.0, -40.0, aHome.z) * (1.0 - glasses) * (1.0 - hair);
  vec2 m = (aHome.xy - MOUTH) / vec2(108.0, 80.0);
  float across = min(m.x * m.x, 1.0) * smoothstep(2.0, 0.9, abs(m.x));
  float beside = exp(-m.y * m.y * 0.8) * onFace;
  p.xy += uFace.z * beside * vec2(sign(m.x) * across * 5.0, 2.0 * exp(-m.x * m.x * 3.0) - across * 14.0);

  // The eyes lead the head. The shift fades out smoothly, so no gap opens around them.
  vec2 e1 = (aHome.xy - EYE1) / vec2(85.0, 48.0), e2 = (aHome.xy - EYE2) / vec2(85.0, 48.0);
  p.xy += uGaze * vec2(24.0, 14.0) * (exp(-dot(e1, e1)) + exp(-dot(e2, e2))) * onFace;

  // TURN. The head turns about its middle, and nearer parts are drawn slightly larger.
  vec3 q = turned(p - PIVOT);
  vec3 n0 = n;
  n = turned(n);
  float persp = 4500.0 / (4500.0 - q.z);
  vec2 at = PIVOT.xy + q.xy * persp;
  float facing = n.z;

  // Displacement from the springs, plus a small idle drift at each dot's own pace.
  at += aPos;
  at += vec2(sin(uTime * (0.5 + aSeed) + aSeed * 40.0), cos(uTime * (0.9 - 0.5 * aSeed) + aSeed * 70.0)) * 2.0;

  // CURSOR. Dots part around it in one clean circle and light up along its edge.
  // The push depends only on distance, so the opening is always exact.
  vec2 away = at - uPointer.xy;
  float near = exp(-dot(away, away) / (30000.0 * uReach * uReach)) * uPointer.z;
  at += normalize(away + 0.0001) * near * 84.0 * uReach * (0.5 + 0.5 * uReach);

  vec2 css = uOrigin + at * uScale;
  gl_Position = vec4(css / uCanvas * vec2(2.0, -2.0) + vec2(-1.0, 1.0), -q.z / 1000.0, 1.0);

  // Dots facing away are behind the head. Dots for the sides join in only as it turns.
  alpha *= smoothstep(-0.02, 0.14, facing) * mix(1.0, turn, side) * mix(1.0, uFace.w, glasses);
  if (alpha < 0.02) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);

  // SOLID. The first pass lays down slightly sunken splats, so the nose, the curls
  // and the ears hide whatever is behind them as the head turns.
  if (uCover > 0.0) {
    gl_Position.z += mix(mix(0.3, 0.022, turn), 0.005, glasses);
    if (facing < 0.12 || alpha < 0.5) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = max(1.0, uCover * mix(0.4 + 0.6 * facing, 0.6, glasses));
    vColor = vec4(1.0);
    return;
  }

  // LIGHT. The photo's own light, exactly, from the front. As the head turns, each spot
  // gains or loses what a lamp above left would, and the outline moves to the new edge.
  vec3 lamp = normalize(vec3(-0.5, -0.72, 0.6));
  float relit = max(dot(n, lamp), 0.0) - max(dot(n0, lamp), 0.0);
  relit *= mix(0.45, 0.14, hair) * (1.0 - glasses);
  // Slopes inside the face, under the brows above all, are not its outline and stay as the photo has them.
  vec2 s1 = (aHome.xy - EYE1 + vec2(0.0, 12.0)) / vec2(125.0, 80.0), s2 = (aHome.xy - EYE2 + vec2(0.0, 12.0)) / vec2(125.0, 80.0);
  float socket = max(smoothstep(1.3, 0.8, length(s1)), smoothstep(1.3, 0.8, length(s2))) * (1.0 - side) * (1.0 - hair);
  float rim = mix(edge, pow(1.0 - clamp(facing, 0.0, 1.0), 3.0) * (1.0 - socket), turn);
  relit *= 1.0 - socket;
  tone = clamp(tone + mix(min(relit, 0.12), min(relit, 0.0) * 0.6, side), 0.0, 1.0);

  // Shade is carried by how solid each fine grain is, not by its size.
  // On dark, grains are light on a black solid; on light, they are its shadow.
  float ink = mix(1.15 * pow(1.0 - tone, 1.6), 0.03 + 1.2 * pow(tone, 1.75), uDark);
  ink += rim * mix(0.3, 0.75, uDark);
  ink = mix(ink, mix(1.0, 0.05 + 0.35 * pow(max(dot(n, lamp), 0.0), 3.0), uDark), glasses) + near * 0.4;
  float grain = fract(aSeed * 91.7);
  ink *= (0.88 + 0.12 * sin(uTime * 1.3 + aSeed * 40.0)) * mix(0.7 + 0.6 * grain, 1.0, glasses);
  gl_PointSize = max(1.0, uSize * persp * uDpr * mix(1.3, 1.0, uDark) * (1.0 + side * mix(0.08, 0.28, hair)) * (0.8 + 0.5 * min(ink, 1.0)) * (0.8 + 0.4 * fract(aSeed * 37.3)));
  vColor = vec4(mix(uInk, uAccent, smoothstep(0.12, 0.6, near)), clamp(ink, 0.0, 1.0) * alpha);
}`;

const FRAG = `
precision mediump float;
varying vec4 vColor;
uniform mediump float uSolid;
void main() {
  if (uSolid > 0.5) {
    if (length(gl_PointCoord - 0.5) > 0.5) discard;
    gl_FragColor = vec4(0.0);
    return;
  }
  float a = smoothstep(0.5, 0.25, length(gl_PointCoord - 0.5)) * vColor.a;
  gl_FragColor = vec4(vColor.rgb * a, a);
}`;

export interface Portrait {
  setFace(face: Partial<Face>): void;
  scatter(): void;
  refreshTheme(): void;
}

function rgb(value: string): [number, number, number] {
  const c = document.createElement('canvas').getContext('2d')!;
  c.fillStyle = value;
  c.fillRect(0, 0, 1, 1);
  const [r, g, b] = c.getImageData(0, 0, 1, 1).data;
  return [r / 255, g / 255, b / 255];
}

/**
 * The glasses: a Wayfarer shape, wide and heavy along the top, flared at the outer
 * corners, tapering to a rounded bottom. They stand in front of the face, and their
 * arms run back over the ears. Returns x, y, z and the facing direction of each dot.
 */
function makeGlasses(gap: number): number[] {
  // A max() that rounds the corner where two edges meet.
  const roundMax = (a: number, b: number, k: number) => {
    const h = Math.max(k - Math.abs(a - b), 0) / k;
    return Math.max(a, b) + h * h * k * 0.25;
  };
  // Distance to the edge of the frame, negative inside it. x runs outward from the nose, y runs down.
  const edge = (px: number, y: number) => {
    const x = Math.abs(px);
    let lens = roundMax(y - 69, (x - 221) * 0.982 + (y - 1) * 0.19, 62);
    lens = roundMax(lens, (x - 62) * -0.99 + (y - 4) * 0.139, 55);
    lens = roundMax(lens, -y - 61 - 0.04 * (x - 142), 38);
    let rim = roundMax(y - 86, (x - 247) * 0.97 + (y + 4) * 0.243, 74);
    rim = roundMax(rim, (x - 42) * -0.987 + (y - 8) * 0.16, 58);
    rim = roundMax(rim, -y - 85 - 0.06 * (x - 142), 14);
    const bow = 1 - Math.min((x * x) / 2300, 1);
    const bridge = Math.max(x - 50, -y - 72 + 7 * bow, y + 30 + 13 * bow);
    return Math.min(Math.max(rim, -lens), bridge);
  };
  const out: number[] = [];
  const cx = 442, cy = 592, front = 128, bend = 0.00105;
  for (let y = -95; y < 92; y += gap) {
    for (let x = -268; x < 268; x += gap) {
      const u = x + (Math.random() - 0.5) * gap, v = y + (Math.random() - 0.5) * gap;
      const d = edge(u, v);
      if (d > 0) continue;
      // Rounded edges, so they catch the light.
      const bevel = Math.max(0, 1 + d / 7) * 0.9;
      const gx = edge(u + 1, v) - edge(u - 1, v), gy = edge(u, v + 1) - edge(u, v - 1);
      const g = Math.hypot(gx, gy) || 1;
      const nx = (gx / g) * bevel + 2 * bend * u, ny = (gy / g) * bevel;
      const l = Math.hypot(nx, ny, 1);
      out.push(cx + u, cy + v, front - bend * u * u - 5 * bevel * bevel, nx / l, ny / l, 1 / l);
    }
  }
  // Each arm: a thin upright band from the hinge to the ear.
  const hinge = front - bend * 252 * 252;
  for (const side of [-1, 1]) {
    for (let t = 0; t < 1; t += gap / 400) {
      for (let h = -13; h < 13; h += gap) {
        const v = h + Math.random() * gap;
        const tilt = (v / 13) * 0.7;
        const l = Math.hypot(1, tilt);
        out.push(cx + side * (250 + 52 * Math.min(1, t * 2.2)), cy - 60 + 26 * t + v * (1 - 0.25 * t), hinge - 400 * t, side / l, tilt / l, 0.05);
      }
    }
  }
  // Tilt with the head, and undo the perspective so they sit where the photo's face expects them.
  for (let i = 0; i < out.length; i += 6) {
    const x = out[i] - cx, y = out[i + 1] - cy, k = 1 - (out[i + 2] - PIVOT[2]) / 4500;
    out[i] = PIVOT[0] + (cx + x + 0.026 * y - PIVOT[0]) * k;
    out[i + 1] = PIVOT[1] + (cy + y - 0.026 * x - PIVOT[1]) * k;
  }
  return out;
}

export async function createPortrait(canvas: HTMLCanvasElement, initial: Face): Promise<Portrait | null> {
  const gl = canvas.getContext('webgl', { alpha: true, antialias: false, premultipliedAlpha: true });
  if (!gl) return null;

  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const small = matchMedia('(max-width: 640px), (pointer: coarse)').matches;
  const response = await fetch(small ? smallUrl : largeUrl);
  if (!response.ok) return null;
  const raw = await response.arrayBuffer();
  const words = new Uint32Array(raw);
  const glasses = makeGlasses(small ? 4.2 : 2.7);
  const extra = glasses.length / 6;
  const count = extra + words.length / 2;

  const program = gl.createProgram()!;
  for (const [type, source] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]] as const) {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(shader));
      return null;
    }
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);

  const home = new Float32Array(count * 3);
  const facing = new Float32Array(count * 3);
  const pos = new Float32Array(count * 2);     // offsets from home
  const vel = new Float32Array(count * 2);
  const seed = new Float32Array(count);
  const look = new Uint8Array(count * 4);
  let pictured = 0;                            // dots of the front picture; the rest are for the sides
  for (let i = 0; i < count; i++) {
    if (i < extra) {
      // The glasses come first, so they stay whole when a slow device draws fewer dots.
      home.set(glasses.slice(i * 6, i * 6 + 3), i * 3);
      facing.set(glasses.slice(i * 6 + 3, i * 6 + 6), i * 3);
      look[i * 4 + 2] = GLASSES;
    } else {
      // Two words per dot; the layout is described in tools/build-portrait.py.
      const a = words[(i - extra) * 2], b = words[(i - extra) * 2 + 1];
      home[i * 3] = LOW[0] + ((a & 4095) / 4095) * SPAN[0];
      home[i * 3 + 1] = LOW[1] + (((a >>> 12) & 4095) / 4095) * SPAN[1];
      home[i * 3 + 2] = LOW[2] + ((b & 1023) / 1023) * SPAN[2];
      // Octahedral: a direction folded into two numbers.
      let x = (((b >>> 10) & 63) / 63) * 2 - 1, y = (((b >>> 16) & 63) / 63) * 2 - 1;
      const z = 1 - Math.abs(x) - Math.abs(y);
      if (z < 0) [x, y] = [(1 - Math.abs(y)) * (x < 0 ? -1 : 1), (1 - Math.abs(x)) * (y < 0 ? -1 : 1)];
      const l = Math.hypot(x, y, z);
      facing[i * 3] = x / l;
      facing[i * 3 + 1] = y / l;
      facing[i * 3 + 2] = z / l;
      look[i * 4] = a >>> 24;
      look[i * 4 + 1] = ((b >>> 22) & 15) * 17;
      look[i * 4 + 2] = b >>> 30;
      look[i * 4 + 3] = ((b >>> 26) & 15) * 17;
      if (look[i * 4 + 3]) pictured++;
    }
    seed[i] = Math.random();
    // Arrive as loose dust and assemble.
    const a = Math.random() * Math.PI * 2;
    const d = motion.matches ? 0 : 150 + Math.random() * 500;
    pos[i * 2] = Math.cos(a) * d;
    pos[i * 2 + 1] = Math.sin(a) * d;
  }

  const attribute = (name: string, data: BufferSource, size: number, type: number, normal: boolean, usage: number) => {
    const buffer = gl.createBuffer();
    const at = gl.getAttribLocation(program, name);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, size, type, normal, 0, 0);
    return buffer;
  };
  attribute('aHome', home, 3, gl.FLOAT, false, gl.STATIC_DRAW);
  attribute('aNor', facing, 3, gl.FLOAT, false, gl.STATIC_DRAW);
  attribute('aLook', look, 4, gl.UNSIGNED_BYTE, true, gl.STATIC_DRAW);
  attribute('aSeed', seed, 1, gl.FLOAT, false, gl.STATIC_DRAW);
  const posBuffer = attribute('aPos', pos, 2, gl.FLOAT, false, gl.DYNAMIC_DRAW);
  const u = (name: string) => gl.getUniformLocation(program, name);
  const at = {
    canvas: u('uCanvas'), origin: u('uOrigin'), scale: u('uScale'), dpr: u('uDpr'), time: u('uTime'), size: u('uSize'),
    gaze: u('uGaze'), pointer: u('uPointer'), reach: u('uReach'), cover: u('uCover'), solid: u('uSolid'), face: u('uFace'),
    dark: u('uDark'), ink: u('uInk'), accent: u('uAccent'),
  };
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);

  // Face options, eased so a change is a movement and not a cut.
  let face: Face = { ...initial };
  const targets = () => ({
    bald: +(face.hair === 'bald'),
    shut: +(face.eyes === 'closed'),
    smile: +(face.mouth === 'smile'),
    glasses: +(face.glasses === 'shown'),
  });
  const now = targets();

  let width = 0, height = 0, dpr = 1, scale = 1, ox = 0, oy = 0;
  let drawn = count;
  let time = 0, blinkAt = 3, gazeX = 0, gazeY = 0;
  let px = 0, py = 0, touching = false;       // the cursor
  let mouseX = 0, mouseY = 0, presence = 0;   // the same in window pixels, and how strongly it acts
  let still = 1, sway = 0;                    // seconds since the last movement, and how far into the sway
  let reach = 0.35;                           // how wide the cursor opens the dots
  let moved = true;                           // the dots need sending to the GPU
  let awake = 6;                              // seconds the springs still need to run

  const theme = () => {
    const css = getComputedStyle(canvas);
    gl.uniform3fv(at.ink, rgb(css.getPropertyValue('--ink')));
    gl.uniform3fv(at.accent, rgb(css.getPropertyValue('--accent')));
    gl.uniform1f(at.dark, css.getPropertyValue('--portrait-dark').trim() === '1' ? 1 : 0);
  };

  const measure = () => {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    // Fit the head, with a little room for it to turn.
    scale = Math.min(width / 940, height / 1090);
    ox = width / 2 - 478 * scale;
    oy = height / 2 - 566 * scale;
  };

  const draw = () => {
    const blink = time > blinkAt ? Math.sin(Math.min(1, (time - blinkAt) / 0.2) * Math.PI) : 0;
    if (time > blinkAt + 0.2) blinkAt = time + 2.5 + Math.random() * 4;
    gl.clearColor(0, 0, 0, 0);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform2f(at.canvas, width, height);
    gl.uniform2f(at.origin, ox, oy);
    gl.uniform1f(at.scale, scale);
    gl.uniform1f(at.dpr, dpr);
    gl.uniform1f(at.time, motion.matches ? 0 : time);
    // Dot size follows the spacing, so the picture keeps its weight at any size.
    const spacing = Math.sqrt((600000 * (count - extra)) / (pictured * (drawn - extra))) * scale;
    gl.uniform1f(at.size, spacing * 1.1);
    gl.uniform2f(at.gaze, gazeX, gazeY);
    gl.uniform3f(at.pointer, px, py, presence);
    gl.uniform1f(at.reach, reach);
    gl.uniform4f(at.face, now.bald, Math.max(now.shut, motion.matches ? 0 : blink), now.smile, now.glasses);
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    if (moved) gl.bufferSubData(gl.ARRAY_BUFFER, 0, pos);
    moved = false;
    // First the solid head, into the depth buffer only. Then the dots that it does not hide.
    gl.colorMask(false, false, false, false);
    gl.uniform1f(at.cover, spacing * dpr * 2.6);
    gl.uniform1f(at.solid, 1);
    gl.drawArrays(gl.POINTS, 0, drawn);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.uniform1f(at.cover, 0);
    gl.uniform1f(at.solid, 0);
    gl.drawArrays(gl.POINTS, 0, drawn);
  };

  // A coarse map of where the head is, to tell how much of it is under the cursor.
  const CELL = 24, COLS = 64, ROWS = 64, EDGE = 10;     // EDGE: empty cells left of and above zero
  const filled = new Uint8Array(COLS * ROWS);
  const cell = (x: number, y: number) => {
    const cx = Math.floor(x / CELL) + EDGE, cy = Math.floor(y / CELL) + EDGE;
    return cx < 0 || cx >= COLS || cy < 0 || cy >= ROWS ? -1 : cy * COLS + cx;
  };
  for (let i = extra; i < count; i++) if (look[i * 4 + 3]) filled[cell(home[i * 3], home[i * 3 + 1])] = 1;
  /** 0 off the head, about 0.5 on its border, 1 well inside. */
  const cover = (x: number, y: number) => {
    let hit = 0, all = 0;
    for (let dy = -192; dy <= 192; dy += CELL) {
      for (let dx = -192; dx <= 192; dx += CELL) {
        if (dx * dx + dy * dy > 36864) continue;
        all++;
        hit += filled[cell(x + dx, y + dy)] || 0;
      }
    }
    return hit / all;
  };

  const locate = () => {
    const r = canvas.getBoundingClientRect();
    px = (mouseX - r.left - ox) / scale;
    py = (mouseY - r.top - oy) / scale;
  };

  const step = (dt: number) => {
    // Once the dots have settled there is nothing to compute until the next scatter.
    if (awake > 0) {
      awake -= dt;
      const damp = Math.exp(-dt * 5.5);
      for (let i = 0; i < count; i++) {
        const x = i * 2, y = x + 1;
        const k = (26 + seed[i] * 34) * dt;
        vel[x] = (vel[x] - pos[x] * k) * damp;
        vel[y] = (vel[y] - pos[y] * k) * damp;
        pos[x] += vel[x] * dt;
        pos[y] += vel[y] * dt;
      }
      if (awake <= 0) { pos.fill(0); vel.fill(0); }
      moved = true;
    }
    const goal = targets();
    for (const key of Object.keys(now) as (keyof typeof now)[]) now[key] += (goal[key] - now[key]) * Math.min(1, dt * 7);

    // The opening sits exactly on the cursor, with no easing. Only its strength and size are eased.
    // Measured every frame, so it also stays put under the cursor while the page scrolls.
    if (touching) locate();
    presence += (+touching - presence) * Math.min(1, dt * 12);
    // Smaller and gentler toward the border. The outline sits behind the turning point, so it moves against the turn.
    const c = Math.max(0, Math.min(1, (cover(px + 120 * Math.sin(gazeX), py + 120 * Math.sin(gazeY)) - 0.5) / 0.5));
    reach += (0.35 + 0.45 * c * c - reach) * Math.min(1, dt * 10);
    // The head follows more slowly, and starts to sway once the cursor has rested or left.
    const lazy = Math.min(1, dt * 3.5);
    still += dt;
    sway += (+(still > REST) - sway) * Math.min(1, dt * 0.9);
    const lookX = touching ? YAW * Math.tanh((px - 456) / 700) : 0;
    const lookY = touching ? PITCH * Math.tanh((py - 590) / 700) : 0;
    gazeX += (lookX + (0.2 * Math.sin(time * 0.42) - lookX) * sway - gazeX) * lazy;
    gazeY += (lookY + (0.05 * Math.sin(time * 0.27) - lookY) * sway - gazeY) * lazy;
  };

  let raf = 0, last = 0, slow = 0, frames = 0, visible = true;
  const tick = (t: number) => {
    const gap = t - last;
    last = t;
    const dt = Math.max(0, Math.min(0.033, gap / 1000));
    time += dt;
    step(dt);
    draw();
    // On a slow device, draw fewer and larger dots.
    if (gap < 200) { frames++; if (gap > 24) slow++; }
    if (frames === 90) {
      if (slow > 45 && drawn > 6000) drawn = Math.floor(drawn * 0.65);
      frames = slow = 0;
      canvas.dataset.dots = String(drawn);
    }
    raf = requestAnimationFrame(tick);
  };
  const run = () => {
    cancelAnimationFrame(raf);
    raf = 0;
    if (motion.matches) {
      Object.assign(now, targets());
      pos.fill(0);
      vel.fill(0);
      moved = true;
      awake = presence = gazeX = gazeY = 0;
      draw();
    } else if (visible && !document.hidden) {
      last = performance.now();
      raf = requestAnimationFrame(tick);
    }
  };

  const scatter = (cx = 456, cy = 640, force = 1900) => {
    if (motion.matches) return;
    awake = 6;
    for (let i = 0; i < count; i++) {
      const dx = home[i * 3] - cx, dy = home[i * 3 + 1] - cy;
      const d = Math.hypot(dx, dy) + 1;
      const kick = force * (0.4 + seed[i] * 1.2) * Math.exp(-d / 900);
      const turn = (Math.random() - 0.5) * 1.6;
      const c = Math.cos(turn), s = Math.sin(turn);
      vel[i * 2] += ((dx * c - dy * s) / d) * kick;
      vel[i * 2 + 1] += ((dx * s + dy * c) / d) * kick;
    }
  };

  // Listen on the window so the face looks at the cursor anywhere on the page.
  addEventListener('pointermove', (e) => { mouseX = e.clientX; mouseY = e.clientY; touching = true; still = 0; }, { passive: true });
  document.documentElement.addEventListener('pointerleave', () => { touching = false; });
  for (const end of ['pointerup', 'pointercancel'] as const) {
    addEventListener(end, (e) => { if (e.pointerType !== 'mouse') touching = false; }, { passive: true });
  }
  canvas.addEventListener('click', (e) => { mouseX = e.clientX; mouseY = e.clientY; locate(); scatter(px, py); });

  new ResizeObserver(() => { measure(); if (!raf) draw(); }).observe(canvas);
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; run(); }).observe(canvas);
  document.addEventListener('visibilitychange', run);
  motion.addEventListener('change', run);

  measure();
  theme();
  run();
  canvas.dataset.dots = String(drawn);

  return {
    setFace(next) { face = { ...face, ...next }; if (!raf) run(); },
    scatter: () => scatter(),
    refreshTheme() { theme(); if (!raf) draw(); },
  };
}
