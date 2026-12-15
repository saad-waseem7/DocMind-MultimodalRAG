import js from '@eslint/js';
import globals from 'globals';

export default [
  { ignores: ['frontend/vendor/**'] },
  js.configs.recommended,
  {
    files: ['frontend/**/*.js'],
    languageOptions: {
      sourceType: 'script',
      globals: { ...globals.browser, DOMPurify: 'readonly', marked: 'readonly' },
    },
  },
  {
    files: ['tests/frontend/**/*.mjs', 'scripts/assets.mjs'],
    languageOptions: { globals: globals.node },
  },
  {
    files: ['tests/frontend/browser.mjs'],
    languageOptions: { globals: { ...globals.node, ...globals.browser } },
  },
];
