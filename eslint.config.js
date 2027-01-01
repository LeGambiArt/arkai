import js from '@eslint/js';
import globals from 'globals';

const BROWSER_GLOBALS = {
  // Third-party scripts loaded via <script> tags in arkai/static/index.html
  // (all vendored under arkai/static/vendor/). Not imported as modules.
  Terminal: 'readonly',
  FitAddon: 'readonly',
  hljs: 'readonly',
  markdownit: 'readonly',
  DOMPurify: 'readonly',
};

export default [
  {
    ignores: ['node_modules/', '.opencode/', 'build/', 'dist/', '.ci-venv/', '.venv/', '**/vendor/', '**/*.min.js'],
  },
  {
    files: ['**/*.js'],
    ...js.configs.recommended,
    languageOptions: {
      ecmaVersion: 'latest',
    },
    rules: {
      'no-unused-vars': ['error', { argsIgnorePattern: '^_', caughtErrorsIgnorePattern: '^_' }],
    },
  },
  {
    // Browser frontend served as a classic script (not a module).
    files: ['arkai/static/**/*.js'],
    languageOptions: {
      sourceType: 'script',
      globals: {
        ...globals.browser,
        ...BROWSER_GLOBALS,
      },
    },
  },
  {
    // Cucumber-js/jsdom behavior suite; runs as ES modules under Node.
    files: ['features/steps/js_support/**/*.js', 'features/steps/gui_js_steps.js'],
    languageOptions: {
      sourceType: 'module',
      globals: {
        ...globals.node,
      },
    },
  },
  {
    // Pi extension entry points; run as ES modules under Node/Pi.
    files: ['arkai/pi_*.js'],
    languageOptions: {
      sourceType: 'module',
      globals: {
        ...globals.node,
      },
    },
  },
  {
    // Tooling configuration files in this repo root.
    files: ['*.js', '*.mjs', 'eslint.config.js'],
    languageOptions: {
      sourceType: 'module',
      globals: {
        ...globals.node,
      },
    },
  },
];
