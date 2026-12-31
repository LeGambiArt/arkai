import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
export const repoRoot = path.resolve(here, '..', '..', '..');
export const indexHtmlPath = path.join(repoRoot, 'arkai', 'static', 'index.html');
export const appJsPath = path.join(repoRoot, 'arkai', 'static', 'app.js');
