// Only likely mistakes, no style rules (as with ruff for the Python code).
import js from '@eslint/js';
import hooks from 'eslint-plugin-react-hooks';
import { defineConfig } from 'eslint/config';
import ts from 'typescript-eslint';

export default defineConfig(
  { ignores: ['dist', 'src/api-types.ts'] },            // api-types.ts is generated
  { files: ['**/*.{ts,tsx}'], extends: [js.configs.recommended, ts.configs.recommended, hooks.configs.flat.recommended] },
);
