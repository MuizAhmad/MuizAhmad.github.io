/*
 * A 3D portrait made of particles. Plain WebGL, no libraries.
 *
 * The front is a photo in dots. Each dot also has the depth and direction of that
 * spot on a scanned head, so the picture turns as a solid thing. More dots from the
 * scan complete the sides, hair and ears. All of them show from the start, so the
 * face never changes when it turns.
 * The back is missing, so the turn is limited to keep it out of sight.
 *
 * Every dot is a point on a spring, which assembles the face on arrival and pulls
 * it back after a scatter. The GPU does the rest: it turns the head toward the
 * cursor, parts the dots around it, lights them, and blinks.
 *
 * Inspired by "Particle Agent" by @movin (21st.dev), rewritten for a scanned
 * head with no React or Tailwind.
 */
import largeUrl from '../assets/portrait/large.bin?url';
import smallUrl from '../assets/portrait/small.bin?url';
import solidUrl from '../assets/portrait/solid.bin?url';

/** The box the dots are stored in, as written by tools/build-portrait.py. x right, y down, z toward the viewer. */
const LOW = [-80, -60, -620];
const SPAN = [1200, 1200, 820];
/** The furthest the head turns, in any direction: 5 degrees, in radians. */
const TURN = (5 * Math.PI) / 180;

const VERT = `
attribute vec2 aPos;    // where the dot is now, as an offset from home
attribute vec3 aHome;   // where it belongs on the head
attribute vec3 aNor;    // which way the surface faces there
attribute vec4 aLook;   // tone, plain tone (the skin underneath), feature, rim (0 marks a dot for the sides)
attribute float aSeed;
uniform vec2 uCanvas;   // CSS pixels
uniform vec2 uOrigin;
uniform float uScale;
uniform float uDpr;
uniform float uTime;
uniform float uSize;
uniform mediump float uSolid;   // 1: drawing the solid head, which only hides things
uniform vec2 uGaze;     // yaw and pitch of the head, radians
uniform vec3 uPointer;  // xy: the cursor in head units, z: presence 0..1
uniform float uBlink;   // 1: eyes shut
uniform float uDark;
uniform float uShine;   // 1: drawing the light on the hair, over its black base
uniform vec3 uInk;
uniform vec3 uAccent;
varying vec4 vColor;

const vec2 EYE1 = vec2(308.0, 576.0), EYE2 = vec2(576.0, 569.0);
const vec3 SKULL = vec3(456.0, 485.0, -262.0), RADII = vec3(280.0, 284.0, 335.0);
const vec3 PIVOT = vec3(456.0, 580.0, -210.0);   // must match tools/build-portrait.py

const float REACH = 0.5;   // size of the opening around the cursor
// Dark mode only, the light on the nose. More of any of these makes it look slimmer.
const float NOSE_SHADE = 0.4;    // how dark its sides are, 0 to 1
const float NOSE_CREASE = 0.7;    // how dark the thin line beside it is, 0 to 1
const float NOSE_RIDGE = 0.15;    // how much brighter the ridge is
// Light mode only, the eyes. They get a wider range of shades than the skin, so the whites shine as they do on dark.
const float EYE_WHITE = 0.5;      // tones from here up are left as clean page. Lower makes the whites larger
const float EYE_DARK = 1.15;      // how black the lashes and irises are
const float EYE_GRAIN = 0.8;      // size of the dots in the brighter parts there. Smaller is sharper
// Light mode only, the hair. It is drawn twice: first as a black base, then again as fine light on top, the way
// dark mode draws it. So the curls have black to shine against, and no page shows through.
const float HAIR_FILL = 1.7;      // size of the dots in the base. Smaller lets white specks in
const float HAIR_SHINE = 1.25;    // how bright the light on the curls is
const float HAIR_WISP = 0.55;     // how small the base dots get at the outline. Smaller is looser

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
  float hair = is(1.0), eyes = is(2.0), hairline = is(3.0);
  float side = 1.0 - step(0.03, aLook.w);
  vec3 p = aHome;
  vec3 n = aNor;
  float tone = aLook.x;
  float plain = aLook.y;

  // Hair highlights are softer on a light page, so the curls stay dark.
  tone *= mix(1.0, mix(0.5, 1.0, uDark), hair);

  // Toward the outline of the face, skin takes its plain shade.
  float skin = 1.0 - max(max(hair, eyes), hairline);
  tone = mix(tone, plain, skin * (1.0 - side) * smoothstep(0.12, 0.5, aLook.w));

  // At the temples, skin dots on the very edge of the photo's face caught the dark of the hair beside them.
  // Only there: the strip of hair in front of the ear on the right starts lower down.
  float temple = hairline * (1.0 - side) * smoothstep(460.0, 485.0, aHome.y) * (1.0 - smoothstep(560.0, 585.0, aHome.y) * step(452.0, aHome.x));
  tone = mix(tone, max(tone, plain - 0.06), temple);

  // Blinking eyes draw a lash line over smooth lids.
  float lids = max(lash(EYE1 + vec2(0.0, 7.0), vec2(72.0, 30.0)), lash(EYE2 + vec2(0.0, 7.0), vec2(72.0, 30.0)));
  tone = mix(tone, mix(plain, 0.04, lids), eyes * uBlink);

  // The eyes lead the head. The shift fades out smoothly, so no gap opens around them.
  float onFace = smoothstep(-160.0, -40.0, aHome.z) * (1.0 - hair);
  vec2 e1 = (aHome.xy - EYE1) / vec2(85.0, 48.0), e2 = (aHome.xy - EYE2) / vec2(85.0, 48.0);
  p.xy += uGaze * vec2(90.0, 50.0) * (exp(-dot(e1, e1)) + exp(-dot(e2, e2))) * onFace;

  // TURN. The head turns about its middle, and nearer parts are drawn slightly larger.
  vec3 q = turned(p - PIVOT);
  vec3 n0 = n;
  n = turned(n);
  float persp = 4500.0 / (4500.0 - q.z);
  vec2 at = PIVOT.xy + q.xy * persp;
  float facing = n.z;
  // EVEN COVER. The dots are evenly spaced over the surface. They grow where it turns toward the
  // viewer and they spread apart, and shrink where it turns away and they crowd together.
  // Curls are too bumpy to judge by, so hair goes by the round shape under them.
  vec3 round0 = normalize((aHome - SKULL) / (RADII * RADII));
  float open0 = mix(n0.z, round0.z, hair), open1 = mix(facing, turned(round0).z, hair);
  float fill = sqrt(clamp(open1 / max(open0, 0.6), mix(0.3, 0.4, hair), 1.7));
  // 0 along the fringe over the forehead, 1 in the hair at the sides and on top.
  float flank = max(smoothstep(190.0, 235.0, abs(aHome.x - 452.0)), smoothstep(235.0, 200.0, aHome.y));

  // Displacement from the springs, plus a small idle drift at each dot's own pace.
  at += aPos;
  if (uSolid < 0.5) at += vec2(sin(uTime * (0.5 + aSeed) + aSeed * 40.0), cos(uTime * (0.9 - 0.5 * aSeed) + aSeed * 70.0)) * 2.0;

  // CURSOR. Dots part around it in one clean circle and light up along its edge.
  // The push depends only on distance, so the opening is always exact, and the same size everywhere.
  vec2 away = at - uPointer.xy;
  float near = exp(-dot(away, away) / (30000.0 * REACH * REACH)) * uPointer.z;
  at += normalize(away + 0.0001) * near * 84.0 * REACH * (0.5 + 0.5 * REACH);

  vec2 css = uOrigin + at * uScale;
  gl_Position = vec4(css / uCanvas * vec2(2.0, -2.0) + vec2(-1.0, 1.0), -q.z / 1000.0, 1.0);

  // Dots facing away are behind the head. 
  float alpha = smoothstep(-0.02, 0.14, facing);
  // The black base of the hair goes by the round shape under the curls, so it has no holes as the head turns.
  float base = hair * (1.0 - uDark);
  alpha = mix(alpha, smoothstep(-0.45, -0.3, open1), base);
  if (alpha < 0.02 || uShine > hair) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);

  // SOLID. The head is first drawn as a closed, unseen shape a little smaller than the real one.
  // Whatever lies behind it stays hidden, so the far side never shows between the dots.
  if (uSolid > 0.5) {
    gl_Position = vec4(css / uCanvas * vec2(2.0, -2.0) + vec2(-1.0, 1.0), -q.z / 1000.0, 1.0);
    vColor = vec4(1.0);
    return;
  }
  // Curls stand proud of the shape under them. Dots in flight after a scatter are in front of everything.
  // The base of the hair also reaches a little through the solid at its outline, which would leave a gap there.
  gl_Position.z -= 0.01 * hair + 0.07 * base * smoothstep(0.5, 0.2, open1) + smoothstep(8.0, 60.0, length(aPos));

  // LIGHT. The photo's own light, exactly, from the front. As the head turns, each spot
  // gains or loses what a lamp above left would, and the outline moves to the new edge.
  vec3 lamp = normalize(vec3(-0.5, -0.72, 0.6));
  float relit = max(dot(n, lamp), 0.0) - max(dot(n0, lamp), 0.0);
  relit *= mix(0.45, 0.14, hair);
  // Slopes inside the face, under the brows above all, are not its outline and stay as the photo has them.
  vec2 s1 = (aHome.xy - EYE1 + vec2(0.0, 12.0)) / vec2(125.0, 80.0), s2 = (aHome.xy - EYE2 + vec2(0.0, 12.0)) / vec2(125.0, 80.0);
  float socket = max(smoothstep(1.3, 0.8, length(s1)), smoothstep(1.3, 0.8, length(s2))) * (1.0 - side) * (1.0 - hair);
  float rim = pow(1.0 - clamp(facing, 0.0, 1.0), 3.0) * (1.0 - socket) * mix(1.0, 0.3 + 0.7 * flank, hair * side);
  relit *= 1.0 - socket;
  tone = clamp(tone + mix(min(relit, 0.12), min(relit, 0.0) * 0.6, side), 0.0, 1.0);

  // Shade is carried by how solid each fine grain is, not by its size.
  // On dark, grains are light on a black solid; on light, they are its shadow.
  // For the light page, the first number sets how black the darks are, and the second how clean the skin is.
  float ink = mix(1.8 * pow(1.0 - tone, 2.1), 0.03 + 1.2 * pow(tone, 1.75), uDark);
  // Around the eyes on a light page, fading out into the skin.
  vec2 w1 = (aHome.xy - EYE1 - vec2(0.0, 2.0)) / vec2(92.0, 42.0), w2 = (aHome.xy - EYE2 - vec2(0.0, 2.0)) / vec2(92.0, 42.0);
  float gleam = max(smoothstep(1.25, 0.75, length(w1)), smoothstep(1.25, 0.75, length(w2))) * (1.0 - hair) * onFace * (1.0 - uDark);
  // Only the opening itself turns clean white. The lids keep some shade, so they do not compete with it.
  float opening = max(smoothstep(1.3, 0.8, length(w1 * vec2(1.35, 2.1))), smoothstep(1.3, 0.8, length(w2 * vec2(1.35, 2.1))));
  ink = mix(ink, EYE_DARK * (1.0 - smoothstep(0.08, mix(0.78, EYE_WHITE, opening * (1.0 - uBlink)), tone)), gleam);
  float clear = smoothstep(0.35, 0.05, near);   // the hair keeps its plain dots around the cursor, so the ring stays light
  float locks = base * clear;
  ink = mix(ink, 1.4, locks);
  // The outline is darker on a light page and brighter on a dark one. Not so the nose, which would glow
  // along its steep sides and look round. On dark it is shaded the way it is on light: a bright ridge,
  // sides that fall into shade, and a thin dark crease where it meets the cheek.
  // This goes for every dot there, from the photo and from the scan.
  float across = abs(aHome.x - 446.0);   // distance from the middle of the nose
  float line = 42.0 + (aHome.y - 600.0) * 0.2 + 8.0 * smoothstep(700.0, 740.0, aHome.y);   // where the crease runs
  float nose = smoothstep(570.0, 650.0, aHome.y) * smoothstep(795.0, 765.0, aHome.y) * smoothstep(110.0, 85.0, across);
  float ridge = across / 20.0;
  float shade = smoothstep(line - 34.0, line - 4.0, across) * smoothstep(line + 10.0, line, across);
  float crease = (across - line) / 6.0;
  crease = exp(-crease * crease) * smoothstep(585.0, 610.0, aHome.y) * smoothstep(760.0, 738.0, aHome.y) * mix(0.1, 1.0, smoothstep(665.0, 710.0, aHome.y));
  ink += rim * mix(0.3, 0.75 * (1.0 - nose), uDark);
  ink *= 1.0 + uDark * nose * (NOSE_RIDGE * exp(-ridge * ridge) - NOSE_SHADE * shade);
  ink *= 1.0 - uDark * NOSE_CREASE * crease;
  ink += near * 0.4;
  // The light fades toward the outline, where it would eat into the black and meet the page.
  ink *= mix(1.0, HAIR_SHINE * clear * smoothstep(-0.05, 0.4, open1), uShine);
  float grain = fract(aSeed * 91.7);
  ink *= (0.88 + 0.12 * sin(uTime * 1.3 + aSeed * 40.0)) * (0.7 + 0.6 * grain);
  gl_PointSize = max(1.0, uSize * persp * uDpr * mix(1.3, 1.0, uDark) * mix(1.0, mix(1.05, EYE_GRAIN, smoothstep(0.12, 0.32, tone)), gleam) * mix(1.0, HAIR_FILL * mix(HAIR_WISP, 1.0, smoothstep(0.0, 0.45, open1)), locks) * mix(fill, max(fill, 0.9), locks) * (0.8 + 0.5 * min(ink, 1.0)) * (0.8 + 0.4 * fract(aSeed * 37.3)));
  vColor = vec4(mix(uInk, uAccent, smoothstep(0.12, 0.6, near)), clamp(ink, 0.0, 1.0) * alpha);
}`;

const FRAG = `
precision mediump float;
varying vec4 vColor;
uniform mediump float uSolid;
void main() {
  if (uSolid > 0.5) {
    gl_FragColor = vec4(0.0);
    return;
  }
  float a = smoothstep(0.5, 0.25, length(gl_PointCoord - 0.5)) * vColor.a;
  gl_FragColor = vec4(vColor.rgb * a, a);
}`;

export interface Portrait {
  refreshTheme(): void;
}

function rgb(value: string): [number, number, number] {
  const c = document.createElement('canvas').getContext('2d')!;
  c.fillStyle = value;
  c.fillRect(0, 0, 1, 1);
  const [r, g, b] = c.getImageData(0, 0, 1, 1).data;
  return [r / 255, g / 255, b / 255];
}

/** Read one stored dot: two words, laid out as described in tools/build-portrait.py. */
function unpack(words: Uint32Array, from: number, to: number, home: Float32Array, facing: Float32Array, look: Uint8Array) {
  const a = words[from * 2], b = words[from * 2 + 1];
  home[to * 3] = LOW[0] + ((a & 4095) / 4095) * SPAN[0];
  home[to * 3 + 1] = LOW[1] + (((a >>> 12) & 4095) / 4095) * SPAN[1];
  home[to * 3 + 2] = LOW[2] + ((b & 1023) / 1023) * SPAN[2];
  // Octahedral: a direction folded into two numbers.
  let x = (((b >>> 10) & 63) / 63) * 2 - 1, y = (((b >>> 16) & 63) / 63) * 2 - 1;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) [x, y] = [(1 - Math.abs(y)) * (x < 0 ? -1 : 1), (1 - Math.abs(x)) * (y < 0 ? -1 : 1)];
  const l = Math.hypot(x, y, z);
  facing[to * 3] = x / l;
  facing[to * 3 + 1] = y / l;
  facing[to * 3 + 2] = z / l;
  look[to * 4] = a >>> 24;
  look[to * 4 + 1] = ((b >>> 22) & 15) * 17;
  look[to * 4 + 2] = b >>> 30;
  look[to * 4 + 3] = ((b >>> 26) & 15) * 17;
}

export async function createPortrait(canvas: HTMLCanvasElement): Promise<Portrait | null> {
  const gl = canvas.getContext('webgl', { alpha: true, antialias: false, premultipliedAlpha: true });
  if (!gl) return null;

  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const small = canvas.clientHeight < 340 || matchMedia('(max-width: 640px), (pointer: coarse)').matches;
  const [dots, solid] = await Promise.all([small ? smallUrl : largeUrl, solidUrl].map((url) => fetch(url)));
  if (!dots.ok || !solid.ok) return null;
  const words = new Uint32Array(await dots.arrayBuffer());
  // The solid head: how many corners and indices, then the corners, stored like dots, then the triangles.
  const shape = await solid.arrayBuffer();
  const [corners, indices] = new Uint32Array(shape, 0, 2);
  const shapeWords = new Uint32Array(shape, 8, corners * 2);
  const triangles = new Uint16Array(shape, 8 + corners * 8, indices);
  const count = words.length / 2;

  const home = new Float32Array(count * 3);
  const facing = new Float32Array(count * 3);
  const pos = new Float32Array(count * 2);     // offsets from home
  const vel = new Float32Array(count * 2);
  const seed = new Float32Array(count);
  const look = new Uint8Array(count * 4);
  let pictured = 0;                            // dots of the front picture; the rest are for the sides
  for (let i = 0; i < count; i++) {
    unpack(words, i, i, home, facing, look);
    if (look[i * 4 + 3]) pictured++;
    seed[i] = Math.random();
    // Arrive as loose dust and assemble.
    const a = Math.random() * Math.PI * 2;
    const d = motion.matches ? 0 : 150 + Math.random() * 500;
    pos[i * 2] = Math.cos(a) * d;
    pos[i * 2 + 1] = Math.sin(a) * d;
  }

  const buffer = (data: BufferSource, usage: number = gl.STATIC_DRAW) => {
    const made = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, made);
    gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    return made;
  };
  const attribute = (at: number, from: WebGLBuffer | null, size: number, type: number = gl.FLOAT) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, from);
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, size, type, type !== gl.FLOAT, 0, 0);
  };
  const shapeHome = new Float32Array(corners * 3), shapeFacing = new Float32Array(corners * 3), shapeLook = new Uint8Array(corners * 4);
  for (let i = 0; i < corners; i++) unpack(shapeWords, i, i, shapeHome, shapeFacing, shapeLook);

  // Everything that lives on the graphics chip. The browser can take it away at any time (after sleep, or when
  // the chip is reset), so it is all made in one place and can be made again.
  type Shape = { home: WebGLBuffer | null; facing: WebGLBuffer | null; look: WebGLBuffer | null };
  let slots: Record<'home' | 'facing' | 'look' | 'seed' | 'pos', number>;
  let at: Record<string, WebGLUniformLocation | null>;
  let cloud: Shape, head: Shape, seedBuffer: WebGLBuffer | null, posBuffer: WebGLBuffer | null;
  const build = (): boolean => {
    const program = gl.createProgram()!;
    for (const [type, source] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        console.error(gl.getShaderInfoLog(shader));
        return false;
      }
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return false;
    gl.useProgram(program);

    const slot = (name: string) => gl.getAttribLocation(program, name);
    slots = { home: slot('aHome'), facing: slot('aNor'), look: slot('aLook'), seed: slot('aSeed'), pos: slot('aPos') };
    cloud = { home: buffer(home), facing: buffer(facing), look: buffer(look) };
    seedBuffer = buffer(seed);
    posBuffer = buffer(pos, gl.DYNAMIC_DRAW);

    head = { home: buffer(shapeHome), facing: buffer(shapeFacing), look: buffer(shapeLook) };
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, triangles, gl.STATIC_DRAW);

    const u = (name: string) => gl.getUniformLocation(program, name);
    at = {
      canvas: u('uCanvas'), origin: u('uOrigin'), scale: u('uScale'), dpr: u('uDpr'), time: u('uTime'), size: u('uSize'),
      gaze: u('uGaze'), pointer: u('uPointer'), solid: u('uSolid'), blink: u('uBlink'),
      dark: u('uDark'), shine: u('uShine'), ink: u('uInk'), accent: u('uAccent'),
    };
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    return true;
  };
  if (!build()) return null;

  const use = (set: Shape, moving: boolean) => {
    attribute(slots.home, set.home, 3);
    attribute(slots.facing, set.facing, 3);
    attribute(slots.look, set.look, 4, gl.UNSIGNED_BYTE);
    if (moving) {
      attribute(slots.seed, seedBuffer, 1);
      attribute(slots.pos, posBuffer, 2);
    } else {
      // The solid head stays put, so these are the same for every corner.
      for (const at of [slots.seed, slots.pos]) gl.disableVertexAttribArray(at);
      gl.vertexAttrib1f(slots.seed, 0);
      gl.vertexAttrib2f(slots.pos, 0, 0);
    }
  };

  let width = 0, height = 0, dpr = 1, scale = 1, ox = 0, oy = 0;
  let room = count;                           // the most dots a small portrait can hold before they merge
  let time = 0, blinkAt = 3, gazeX = 0, gazeY = 0;
  let px = 0, py = 0, touching = false;       // the cursor
  let mouseX = 0, mouseY = 0, presence = 0;   // the same in window pixels, and how strongly it acts
  let moved = true;                           // the dots need sending to the GPU
  let awake = 6;                              // seconds the springs still need to run

  let dark = false, ink = [0, 0, 0];          // the page's colors

  const theme = () => {
    const css = getComputedStyle(canvas);
    ink = rgb(css.getPropertyValue('--ink'));
    gl.uniform3fv(at.ink, ink);
    gl.uniform3fv(at.accent, rgb(css.getPropertyValue('--accent')));
    dark = css.getPropertyValue('--portrait-dark').trim() === '1';
    gl.uniform1f(at.dark, dark ? 1 : 0);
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
    const most = (600000 * count * (scale * dpr) ** 2) / (pictured * 1.25 ** 2);
    room = height < 340 ? Math.min(count, Math.floor(most)) : count;
  };

  const draw = () => {
    if (!width || !height || lost) return;
    const blink = time > blinkAt ? Math.sin(Math.min(1, (time - blinkAt) / 0.2) * Math.PI) : 0;
    if (time > blinkAt + 0.2) blinkAt = time + 2.5 + Math.random() * 4;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(at.canvas, width, height);
    gl.uniform2f(at.origin, ox, oy);
    gl.uniform1f(at.scale, scale);
    gl.uniform1f(at.dpr, dpr);
    gl.uniform1f(at.time, motion.matches ? 0 : time);
    // Dot size follows the spacing, so the picture keeps its weight at any size.
    const spacing = Math.sqrt((600000 * count) / (pictured * room)) * scale;
    gl.uniform1f(at.size, spacing * 1.1);
    gl.uniform2f(at.gaze, gazeX, gazeY);
    gl.uniform3f(at.pointer, px, py, presence);
    gl.uniform1f(at.blink, motion.matches ? 0 : blink);
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    if (moved) gl.bufferSubData(gl.ARRAY_BUFFER, 0, pos);
    moved = false;
    // First the solid head, into the depth buffer only. Then the dots that it does not hide.
    gl.depthMask(true);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.colorMask(false, false, false, false);
    gl.uniform1f(at.solid, 1);
    use(head, false);
    gl.drawElements(gl.TRIANGLES, indices, gl.UNSIGNED_SHORT, 0);
    use(cloud, true);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.uniform1f(at.solid, 0);
    gl.drawArrays(gl.POINTS, 0, room);
    if (dark) return;
    // On a light page the hair is a black base so far. Its light goes on top, in white, drawn just as on dark.
    gl.uniform1f(at.shine, 1);
    gl.uniform1f(at.dark, 1);
    gl.uniform3f(at.ink, 1, 1, 1);
    gl.drawArrays(gl.POINTS, 0, room);
    gl.uniform1f(at.shine, 0);
    gl.uniform1f(at.dark, 0);
    gl.uniform3fv(at.ink, ink);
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
    // The opening sits exactly on the cursor, with no easing. Only its strength is eased.
    // Measured every frame, so it also stays put under the cursor while the page scrolls.
    if (touching) locate();
    presence += (+touching - presence) * Math.min(1, dt * 12);
    // The head follows more slowly, and faces forward again once the cursor has left.
    const lazy = Math.min(1, dt * 3.5);
    const dx = px - 456, dy = py - 590, far = Math.hypot(dx, dy) + 1;
    const lean = touching ? (TURN * Math.tanh(far / 600)) / far : 0;
    gazeX += (dx * lean - gazeX) * lazy;
    gazeY += (dy * lean - gazeY) * lazy;
  };

  let raf = 0, last = 0, visible = true, lost = false;
  const tick = (t: number) => {
    const dt = Math.max(0, Math.min(0.033, (t - last) / 1000));
    last = t;
    // Moved to a sharper or coarser screen, or zoomed.
    if (dpr !== Math.min(devicePixelRatio || 1, 2)) measure();
    time += dt;
    step(dt);
    draw();
    raf = requestAnimationFrame(tick);
  };
  const run = () => {
    cancelAnimationFrame(raf);
    raf = 0;
    if (lost) return;
    if (motion.matches) {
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

  const scatter = (cx: number, cy: number, force = 1900) => {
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
  addEventListener('pointermove', (e) => { mouseX = e.clientX; mouseY = e.clientY; touching = true; }, { passive: true });
  document.documentElement.addEventListener('pointerleave', () => { touching = false; });
  for (const end of ['pointerup', 'pointercancel'] as const) {
    addEventListener(end, (e) => { if (e.pointerType !== 'mouse') touching = false; }, { passive: true });
  }
  canvas.addEventListener('click', (e) => { mouseX = e.clientX; mouseY = e.clientY; locate(); scatter(px, py); });

  // Changing the size of a canvas empties it, so it is drawn again at once.
  new ResizeObserver(() => { measure(); draw(); }).observe(canvas);
  // Several changes can arrive together; the last one is how things stand now.
  new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; run(); }).observe(canvas);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); lost = true; run(); });
  canvas.addEventListener('webglcontextrestored', () => {
    if (!build()) return;
    lost = false;
    measure();
    theme();
    draw();
    run();
  });
  document.addEventListener('visibilitychange', run);
  motion.addEventListener('change', run);

  measure();
  theme();
  run();

  return {
    refreshTheme() { if (lost) return; theme(); if (!raf) draw(); },
  };
}
