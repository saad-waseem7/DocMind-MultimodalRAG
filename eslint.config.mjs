import js from '@eslint/js';
import globals from 'globals';

export default [
  js.configs.recommended,
  {
    files: ['frontend/**/*.js'],
    languageOptions: {
      sourceType: 'script',
      globals: { ...globals.browser, DOMPurify: 'readonly', marked: 'readonly' },
    },
  },
  {
    files: ['tests/frontend/**/*.mjs'],
    languageOptions: { globals: globals.node },
  },
];
