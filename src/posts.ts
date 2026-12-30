import { getCollection } from 'astro:content';

/** Blog posts, newest first. Drafts only appear while developing. */
export async function getPosts() {
  const posts = await getCollection('blog', ({ data }) => import.meta.env.DEV || !data.draft);
  return posts.sort((a, b) => b.data.date.getTime() - a.data.date.getTime());
}

/** Dates in posts have no time, so they are read as UTC and never slip by a day. */
export const longDate = (date: Date) => date.toLocaleDateString('en-CA', { dateStyle: 'long', timeZone: 'UTC' });
export const isoDate = (date: Date) => date.toISOString().slice(0, 10);
