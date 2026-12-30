// Facts and links used across the site.
export const EMAIL = 'muiz.ahmad101@gmail.com';
export const GITHUB = 'https://github.com/MuizAhmad';
export const LINKEDIN = 'https://www.linkedin.com/in/muiz-ahmad1';
const base = import.meta.env.BASE_URL.replace(/\/$/, '');
export const RESUME = `${base}/muiz-ahmad-resume.pdf`;
export const BLOG = `${base}/blog/`;
export const RSS = `${base}/rss.xml`;
/** Noon on 25 May 2007 in Toronto. */
export const BORN = Date.UTC(2007, 4, 25, 16);

/** Age in years: whole years, plus how far along the way to the next birthday. */
export function ageAt(now: number): number {
  const birthday = (years: number) => {
    const d = new Date(BORN);
    return d.setUTCFullYear(d.getUTCFullYear() + years);
  };
  let years = new Date(now).getUTCFullYear() - new Date(BORN).getUTCFullYear();
  if (birthday(years) > now) years--;
  return years + (now - birthday(years)) / (birthday(years + 1) - birthday(years));
}
