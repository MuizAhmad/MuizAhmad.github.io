import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const projects = defineCollection({
  loader: glob({ pattern: '*.md', base: './src/content/projects' }),
  schema: ({ image }) => z.object({
    order: z.number(),
    title: z.string(),
    summary: z.string(),
    cover: image().optional(),
    coverAlt: z.string().optional(),
    date: z.string().optional(),
    kind: z.string().optional(),
    role: z.string().optional(),
    /** The video: a file in public/videos/, a still image, and captions (also in public/videos/) if there is speech. Plain text shows a placeholder. */
    video: z.union([z.string(), z.object({ file: z.string(), poster: image(), captions: z.string().optional() })]).optional(),
    skills: z.array(z.string()).default([]),
    links: z.array(z.object({ label: z.string(), url: z.url() })).default([]),
    /** Upcoming work: labelled "In progress", with no page of its own. */
    inProgress: z.boolean().default(false),
  }),
});

const blog = defineCollection({
  // Files starting with an underscore, like the template, are skipped.
  loader: glob({ pattern: '[^_]*.md', base: './src/content/blog' }),
  schema: z.object({
    title: z.string(),
    summary: z.string(),
    date: z.coerce.date(),
    updated: z.coerce.date().optional(),
    /** Drafts show up in `npm run dev` and are left out of the published site. */
    draft: z.boolean().default(false),
  }),
});

export const collections = { projects, blog };
