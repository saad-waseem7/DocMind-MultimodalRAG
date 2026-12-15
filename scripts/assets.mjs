// Only copy the five files used by the frontend, plus the upstream notices.
import { copyFileSync, mkdirSync } from 'node:fs';
import { basename } from 'node:path';

const assets = {
  '@fontsource-variable/manrope': ['files/manrope-latin-wght-normal.woff2'],
  '@highlightjs/cdn-assets': ['highlight.min.js', 'styles/atom-one-dark.min.css'],
  marked: ['lib/marked.umd.js'],
  dompurify: ['dist/purify.min.js'],
};
mkdirSync('frontend/vendor', { recursive: true });
for (const [pkg, files] of Object.entries(assets)) {
  for (const file of files)
    copyFileSync(`node_modules/${pkg}/${file}`, `frontend/vendor/${basename(file)}`);
  copyFileSync(`node_modules/${pkg}/LICENSE`, `frontend/vendor/${basename(pkg)}-LICENSE.txt`);
}
