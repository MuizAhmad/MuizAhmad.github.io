// Usage: node screenshot.mjs <url> [label] [light|dark]
// Saves 375, 768 and 1440px captures to "./temporary screenshots/".
// Puppeteer lives outside the repo. Set PUPPETEER_DIR to use another copy.
import { createRequire } from 'node:module';
import { mkdir } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

const [url, label = 'page', theme = 'light'] = process.argv.slice(2);
if (!url) throw new Error('Usage: node screenshot.mjs <url> [label] [light|dark]');

const dir = process.env.PUPPETEER_DIR ?? join(homedir(), '.portfolio-tools');
const loaded = await import(createRequire(join(dir, 'package.json')).resolve('puppeteer'));
const puppeteer = loaded.default ?? loaded;

const out = './temporary screenshots';
await mkdir(out, { recursive: true });
const browser = await puppeteer.launch({ args: ['--enable-unsafe-swiftshader'] });
const limit = setTimeout(() => {
  console.error('Gave up after 45 seconds.');
  browser.process()?.kill();
  process.exit(1);
}, 45000);
try {
  // One width at a time: parallel tabs can stall each other's captures.
  for (const width of [375, 768, 1440]) {
    const page = await browser.newPage();
    page.on('console', (m) => m.type() === 'error' && console.error(`[${width}] console: ${m.text()}`));
    page.on('pageerror', (e) => console.error(`[${width}] page error: ${e.message}`));
    page.on('requestfailed', (r) => console.error(`[${width}] failed: ${r.url()}`));
    await page.setViewport({ width, height: width < 600 ? 812 : 900 });
    await page.goto(url, { waitUntil: 'load', timeout: 20000 });
    await page.evaluate(async (t) => { document.documentElement.dataset.theme = t; await document.fonts.ready; }, theme);
    await new Promise((done) => setTimeout(done, 2500)); // let the portrait settle
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    if (overflow > 0) console.error(`[${width}] horizontal overflow: ${overflow}px`);
    const path = `${out}/${label}-${theme}-${width}.png`;
    await page.screenshot({ path, fullPage: true });
    console.log(path);
    await page.close();
  }
} finally {
  clearTimeout(limit);
  await browser.close();
}
