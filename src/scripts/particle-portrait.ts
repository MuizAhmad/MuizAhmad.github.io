/*
 * A 2D portrait made of particles. Plain WebGL, no libraries.
 *
 * Every dot is a point on a spring, which assembles the face on arrival and pulls
 * it back after a scatter. The GPU does the rest: it turns the head toward the
 * cursor, parts the dots around it, lights them, and applies the
 * face options (hair, eyes, mouth, glasses), so changing one costs nothing.
 *
 * Inspired by "Particle Agent" by @movin (21st.dev), rewritten for a flat
 * portrait with no React or Tailwind.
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

/** Source crop, in the pixels used by tools/build-portrait.py. */
const SRC_W = 963;
const SRC_H = 1118;

const VERT = `
attribute vec2 aPos;    // where the dot is now, source pixels
attribute vec2 aHome;   // where it belongs
attribute vec4 aLook;   // tone, plain tone, feature, rim
attribute float aSeed;
uniform vec2 uCanvas;   // CSS pixels
uniform vec2 uOrigin;
uniform float uScale;
uniform float uDpr;
uniform float uTime;
uniform float uSize;
uniform vec2 uGaze;     // yaw and pitch of the head, radians
uniform vec3 uPointer;  // xy: the cursor in source pixels, z: presence 0..1
uniform float uReach;    // size of the opening: 0.8 well inside the face, 0.35 at its border
uniform vec4 uFace;     // bald, eyes shut, smile, glasses on
uniform float uDark;
uniform vec3 uInk;
uniform vec3 uAccent;
varying vec4 vColor;

float is(float id) { return 1.0 - step(0.5, abs(aLook.z * 255.0 - id)); }

// A lash line: a soft dark curve across an eye.
float lash(vec2 c, vec2 r) {
  vec2 q = (aHome - c) / r;
  float curve = 0.35 * (1.0 - q.x * q.x);
  return exp(-pow((q.y - curve) * 3.6, 2.0)) * smoothstep(1.05, 0.8, abs(q.x));
}

// Photo pixels, as measured in tools/build-portrait.py, to source pixels.
vec2 at(float x, float y) { return (vec2(x, y) - vec2(200.0, 90.0)) * 1.72; }

// A max() that rounds the corner where two edges meet.
float roundMax(float a, float b, float k) {
  float h = max(k - abs(a - b), 0.0) / k;
  return max(a, b) + h * h * k * 0.25;
}

// How much of a dot is covered by the glasses: a Wayfarer shape, wide and heavy
// along the top, flared at the outer corners, tapering to a rounded bottom.
// Each outline is four edges. x runs outward from the nose, y runs down.
float frame(vec2 p) {
  vec2 q = p - at(457.0, 434.0);
  q = vec2(q.x - 0.026 * q.y, q.y + 0.026 * q.x);   // tilt with the head
  q.x = abs(q.x);
  float lens = roundMax(q.y - 69.0, dot(q - vec2(221.0, 1.0), vec2(0.982, 0.190)), 62.0);
  lens = roundMax(lens, dot(q - vec2(62.0, 4.0), vec2(-0.990, 0.139)), 55.0);
  lens = roundMax(lens, -q.y - 61.0 - 0.04 * (q.x - 142.0), 38.0);
  float rim = roundMax(q.y - 86.0, dot(q - vec2(247.0, -4.0), vec2(0.970, 0.243)), 74.0);
  rim = roundMax(rim, dot(q - vec2(42.0, 8.0), vec2(-0.987, 0.160)), 58.0);
  rim = roundMax(rim, -q.y - 85.0 - 0.06 * (q.x - 142.0), 14.0);
  float d = max(rim, -lens);
  // The bridge, arched underneath, then the arm running back into the hair.
  float bow = 1.0 - min(q.x * q.x / 2300.0, 1.0);
  d = min(d, max(q.x - 50.0, max(-q.y - 72.0 + 7.0 * bow, q.y + 30.0 + 13.0 * bow)));
  d = min(d, max(max(250.0 - q.x, q.x - 288.0), abs(q.y + 62.0) - 15.0));
  return smoothstep(1.5, -1.5, d);
}

void main() {
  float hair = is(1.0), eyes = is(2.0), hairline = is(3.0);
  vec2 p = aHome;
  float tone = aLook.x;
  float plain = aLook.y;
  float rim = aLook.w;
  float alpha = 1.0;

  // Hair highlights are softer on a light page, so the curls stay dark.
  tone *= mix(1.0, mix(0.5, 1.0, uDark), hair);

  // Bald: the curls draw in toward the skull and fade, leaving skin.
  // The top of the skull is close to a circle; below its middle the sides run straight down.
  vec2 skull = at(465.0, 372.0);
  vec2 k = (aHome - skull) / vec2(280.0, 284.0);
  float out1 = length(vec2(k.x, min(k.y, 0.0)));
  float bald = hair * uFace.x;
  p = mix(p, skull + (aHome - skull) / max(out1, 1.0), bald);
  alpha *= 1.0 - bald * smoothstep(0.97, 1.03, out1);
  tone = mix(tone, plain, max(bald, hairline * uFace.x));
  rim = mix(rim, smoothstep(0.93, 1.0, out1), max(bald, hairline * uFace.x));

  // Closed and blinking eyes draw a lash line over smooth lids.
  float lids = max(lash(at(379.0, 429.0), vec2(72.0, 30.0)), lash(at(535.0, 425.0), vec2(72.0, 30.0)));
  tone = mix(tone, mix(plain, 0.04, lids), eyes * uFace.y);

  float worn = frame(aHome) * uFace.w * (1.0 - hair * uFace.x * step(1.0, out1));
  tone = mix(tone, 0.03, worn);

  // Smile: a slight upward curve at the corners of the mouth.
  vec2 m = (aHome - at(458.0, 602.0)) / vec2(108.0, 80.0);
  float across = min(m.x * m.x, 1.0) * smoothstep(2.0, 0.9, abs(m.x));
  float beside = exp(-m.y * m.y * 0.8);
  p += uFace.z * beside * vec2(sign(m.x) * across * 5.0, 2.0 * exp(-m.x * m.x * 3.0) - across * 14.0);

  // The eyes lead the head. The shift fades out smoothly, so no gap opens around them.
  vec2 e1 = (aHome - at(379.0, 425.0)) / vec2(85.0, 48.0), e2 = (aHome - at(535.0, 421.0)) / vec2(85.0, 48.0);
  p += uGaze * vec2(24.0, 14.0) * (exp(-dot(e1, e1)) + exp(-dot(e2, e2)));

  // DEPTH. The photo is flat, so the head gets a simple form: a dome with a nose.
  // It turns about its middle, and nearer parts are drawn slightly larger.
  vec2 pivot = at(465.0, 440.0);
  vec2 h = (aHome - pivot) / vec2(440.0, 560.0);
  float z = 230.0 * max(0.0, 1.0 - dot(h, h)) - 120.0;
  vec2 n = aHome / 1.72 + vec2(200.0, 90.0) - vec2(457.0, 0.0);
  z += 70.0 * exp(-n.x * n.x / 700.0) * smoothstep(405.0, 520.0, n.y) * smoothstep(566.0, 530.0, n.y);
  vec3 q = vec3(p - pivot, z);
  float cy = cos(uGaze.x), sy = sin(uGaze.x), cp = cos(uGaze.y), sp = sin(uGaze.y);
  q = vec3(q.x * cy + q.z * sy, q.y, q.z * cy - q.x * sy);
  q = vec3(q.x, q.y * cp + q.z * sp, q.z * cp - q.y * sp);
  p = pivot + q.xy * 4500.0 / (4500.0 - q.z);

  // Displacement from the springs, plus a small idle drift at each dot's own pace.
  p += aPos - aHome;
  p += vec2(sin(uTime * (0.5 + aSeed) + aSeed * 40.0), cos(uTime * (0.9 - 0.5 * aSeed) + aSeed * 70.0)) * 2.0;

  // CURSOR. Dots part around it in one clean circle and light up along its edge.
  // The push depends only on distance, so the opening is always exact.
  vec2 away = p - uPointer.xy;
  float near = exp(-dot(away, away) / (30000.0 * uReach * uReach)) * uPointer.z;
  p += normalize(away + 0.0001) * near * 84.0 * uReach * (0.5 + 0.5 * uReach);

  vec2 css = uOrigin + p * uScale;
  gl_Position = vec4(css / uCanvas * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);

  // LIGHT. Shade is carried by how solid each fine grain is, not by its size.
  // On dark, grains are light on a black solid; on light, they are its shadow.
  float ink = mix(1.15 * pow(1.0 - tone, 1.6), 0.03 + 1.2 * pow(tone, 1.75), uDark);
  ink += rim * mix(0.3, 0.75, uDark) + near * 0.4;
  float grain = fract(aSeed * 91.7);
  ink *= (0.88 + 0.12 * sin(uTime * 1.3 + aSeed * 40.0)) * (0.7 + 0.6 * grain);
  gl_PointSize = max(1.0, uSize * uDpr * mix(1.3, 1.0, uDark) * (0.8 + 0.5 * min(ink, 1.0)) * (0.8 + 0.4 * fract(aSeed * 37.3)));
  vColor = vec4(mix(uInk, uAccent, smoothstep(0.12, 0.6, near)), clamp(ink, 0.0, 1.0) * alpha);
}`;

const FRAG = `
precision mediump float;
varying vec4 vColor;
void main() {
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

export async function createPortrait(canvas: HTMLCanvasElement, initial: Face): Promise<Portrait | null> {
  const gl = canvas.getContext('webgl', { alpha: true, antialias: false, premultipliedAlpha: true });
  if (!gl) return null;

  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const small = matchMedia('(max-width: 640px), (pointer: coarse)').matches;
  const response = await fetch(small ? smallUrl : largeUrl);
  if (!response.ok) return null;
  const raw = await response.arrayBuffer();
  const count = Math.floor(raw.byteLength / 6);
  const u8 = new Uint8Array(raw);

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

  const home = new Float32Array(count * 2);
  const pos = new Float32Array(count * 2);
  const vel = new Float32Array(count * 2);
  const seed = new Float32Array(count);
  const look = new Uint8Array(count * 4);
  for (let i = 0; i < count; i++) {
    // Six bytes per dot: x and y (12 bits each), tone, plain tone, feature and rim (4 bits each).
    const b = i * 6;
    home[i * 2] = ((u8[b] | ((u8[b + 1] & 15) << 8)) / 4095) * SRC_W;
    home[i * 2 + 1] = (((u8[b + 1] >> 4) | (u8[b + 2] << 4)) / 4095) * SRC_H;
    look.set([u8[b + 3], u8[b + 4], u8[b + 5] & 15, (u8[b + 5] >> 4) * 17], i * 4);
    seed[i] = Math.random();
    // Arrive as loose dust and assemble.
    const a = Math.random() * Math.PI * 2;
    const d = motion.matches ? 0 : 150 + Math.random() * 500;
    pos[i * 2] = home[i * 2] + Math.cos(a) * d;
    pos[i * 2 + 1] = home[i * 2 + 1] + Math.sin(a) * d;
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
  attribute('aHome', home, 2, gl.FLOAT, false, gl.STATIC_DRAW);
  attribute('aLook', look, 4, gl.UNSIGNED_BYTE, true, gl.STATIC_DRAW);
  attribute('aSeed', seed, 1, gl.FLOAT, false, gl.STATIC_DRAW);
  const posBuffer = attribute('aPos', pos, 2, gl.FLOAT, false, gl.DYNAMIC_DRAW);
  const u = (name: string) => gl.getUniformLocation(program, name);
  const at = {
    canvas: u('uCanvas'), origin: u('uOrigin'), scale: u('uScale'), dpr: u('uDpr'), time: u('uTime'), size: u('uSize'),
    gaze: u('uGaze'), pointer: u('uPointer'), reach: u('uReach'), face: u('uFace'),
    dark: u('uDark'), ink: u('uInk'), accent: u('uAccent'),
  };
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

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
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(at.canvas, width, height);
    gl.uniform2f(at.origin, ox, oy);
    gl.uniform1f(at.scale, scale);
    gl.uniform1f(at.dpr, dpr);
    gl.uniform1f(at.time, motion.matches ? 0 : time);
    // Dot size follows the spacing, so the picture keeps its weight at any size.
    gl.uniform1f(at.size, Math.sqrt(600000 / drawn) * scale * 1.1);
    gl.uniform2f(at.gaze, gazeX, gazeY);
    gl.uniform3f(at.pointer, px, py, presence);
    gl.uniform1f(at.reach, reach);
    gl.uniform4f(at.face, now.bald, Math.max(now.shut, motion.matches ? 0 : blink), now.smile, now.glasses);
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    if (moved) gl.bufferSubData(gl.ARRAY_BUFFER, 0, pos);
    moved = false;
    gl.drawArrays(gl.POINTS, 0, drawn);
  };

  // A coarse map of where the head is, to tell how much of it is under the cursor.
  const CELL = 24, COLS = Math.ceil(SRC_W / CELL) + 1;
  const filled = new Uint8Array(COLS * (Math.ceil(SRC_H / CELL) + 1));
  for (let i = 0; i < count; i++) filled[Math.floor(home[i * 2 + 1] / CELL) * COLS + Math.floor(home[i * 2] / CELL)] = 1;
  /** 0 off the head, about 0.5 on its border, 1 well inside. */
  const cover = (x: number, y: number) => {
    let hit = 0, all = 0;
    for (let dy = -192; dy <= 192; dy += CELL) {
      for (let dx = -192; dx <= 192; dx += CELL) {
        if (dx * dx + dy * dy > 36864) continue;
        all++;
        const cx = Math.floor((x + dx) / CELL), cy = Math.floor((y + dy) / CELL);
        if (cx >= 0 && cx < COLS && cy >= 0) hit += filled[cy * COLS + cx] || 0;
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
        vel[x] = (vel[x] + (home[x] - pos[x]) * k) * damp;
        vel[y] = (vel[y] + (home[y] - pos[y]) * k) * damp;
        pos[x] += vel[x] * dt;
        pos[y] += vel[y] * dt;
      }
      if (awake <= 0) { pos.set(home); vel.fill(0); }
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
    // The head follows more slowly, and faces forward again once the cursor has left.
    const lazy = Math.min(1, dt * 3.5);
    gazeX += ((touching ? 0.46 * Math.tanh((px - 456) / 700) : 0) - gazeX) * lazy;
    gazeY += ((touching ? 0.3 * Math.tanh((py - 590) / 700) : 0) - gazeY) * lazy;
  };

  let raf = 0, last = 0, slow = 0, frames = 0, visible = true;
  const tick = (t: number) => {
    const gap = t - last;
    last = t;
    const dt = Math.min(0.033, gap / 1000);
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
      pos.set(home);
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
      const dx = home[i * 2] - cx, dy = home[i * 2 + 1] - cy;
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
