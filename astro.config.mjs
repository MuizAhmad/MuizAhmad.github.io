import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://muizahmad.github.io',
  output: 'static',
  markdown: { shikiConfig: { themes: { light: 'github-light-high-contrast', dark: 'github-dark-high-contrast' } } },
});
