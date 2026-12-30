// The blog's RSS feed, written to a plain file at build time.
import type { APIRoute } from 'astro';
import { getPosts } from '../posts';
import { BLOG, RSS } from '../site';

const escape = (text: string) => text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

export const GET: APIRoute = async ({ site }) => {
  const url = (path: string) => escape(new URL(path, site).href);
  const items = (await getPosts()).map(({ id, data }) => `
    <item>
      <title>${escape(data.title)}</title>
      <link>${url(`${BLOG}${id}/`)}</link>
      <guid>${url(`${BLOG}${id}/`)}</guid>
      <pubDate>${data.date.toUTCString()}</pubDate>
      <description>${escape(data.summary)}</description>
    </item>`);
  return new Response(`<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Muiz Ahmad’s blog</title>
    <link>${url(BLOG)}</link>
    <description>Blog posts by Muiz Ahmad, a mechatronics engineering student at McMaster University.</description>
    <language>en-ca</language>
    <atom:link href="${url(RSS)}" rel="self" type="application/rss+xml" />${items.join('')}
  </channel>
</rss>
`, { headers: { 'Content-Type': 'application/xml; charset=utf-8' } });
};
