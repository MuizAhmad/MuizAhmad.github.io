// Makes the favicon, the phone home-screen icon and the default social preview image into public/.
// Usage: node tools/build-images.mjs   (Puppeteer is found the same way as in screenshot.mjs)
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

const root = join(import.meta.dirname, '..');
const dir = process.env.PUPPETEER_DIR ?? join(homedir(), '.portfolio-tools');
const loaded = await import(createRequire(join(dir, 'package.json')).resolve('puppeteer'));
const puppeteer = loaded.default ?? loaded;

const data = async (path, type) => `data:${type};base64,${(await readFile(join(root, 'src/assets', path))).toString('base64')}`;
const heading = await data('fonts/chakra-petch-latin-600-normal.woff2', 'font/woff2');
const bold = await data('fonts/chakra-petch-latin-700-normal.woff2', 'font/woff2');
const body = await data('fonts/atkinson-hyperlegible-latin-400-normal.woff2', 'font/woff2');
const face = await data('portrait/still.webp', 'image/webp');

const page = (css, html) => `<!doctype html><style>
  @font-face { font-family: Heading; font-weight: 600; src: url(${heading}); }
  @font-face { font-family: Heading; font-weight: 700; src: url(${bold}); }
  @font-face { font-family: Body; src: url(${body}); }
  * { box-sizing: border-box; margin: 0; }
  ${css}</style>${html}`;

// The tab icon: the character's head, cut from content/icon/Moo.jpeg (736 by 736, not in the repo).
const CUT = { x: 178, y: 34, size: 326 };
const moo = `data:image/jpeg;base64,${(await readFile(join(root, 'content/icon/Moo.jpeg'))).toString('base64')}`;
const icon = (size) => page(
  `body { width: ${size}px; height: ${size}px; background: #000 url(${moo}) no-repeat; background-size: ${(736 / CUT.size) * size}px; background-position: ${(-CUT.x / CUT.size) * size}px ${(-CUT.y / CUT.size) * size}px; }`,
  '',
);
const social = page(
  `body { position: relative; width: 1200px; height: 630px; padding: 0 0 0 72px; display: grid; align-content: center; background: #fff; color: #000; }
   h1 { font: 600 132px/0.95 Heading; letter-spacing: -0.02em; }
   p { width: 560px; margin-top: 32px; font: 36px/1.35 Body; }
   img { position: absolute; right: 56px; top: 30px; height: 570px; }`,
  `<h1>Muiz<br>Ahmad</h1><p>Mechatronics engineering student, looking for a summer 2027 research role</p><img src="${face}">`,
);

const browser = await puppeteer.launch();
try {
  for (const [name, width, height, html] of [
    ['favicon.png', 96, 96, icon(96)],
    ['apple-touch-icon.png', 180, 180, icon(180)],
    ['social-preview.png', 1200, 630, social],
  ]) {
    const tab = await browser.newPage();
    await tab.setViewport({ width, height });
    await tab.setContent(html, { waitUntil: 'load' });
    await tab.evaluate(() => document.fonts.ready.then(() => {}));
    await tab.screenshot({ path: join(root, 'public', name) });
    await tab.close();
    console.log(`public/${name}`);
  }
} finally {
  await browser.close();
}
