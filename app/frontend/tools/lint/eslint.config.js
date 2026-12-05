import js from "@eslint/js";
import prettier from "eslint-config-prettier";
import reactHooks from "eslint-plugin-react-hooks";
import reactRefresh from "eslint-plugin-react-refresh";
import globals from "globals";
import tseslint from "typescript-eslint";

// Flat config in the Vite React-TS template style, scoped to the app source and
// the e2e script. It lives in tools/lint/ with its OWN node_modules because
// typescript-eslint only supports TypeScript < 6.1 while the app builds on
// TypeScript 7: Node resolves `typescript` from this folder (6.0) for the
// linter, and from app/frontend (7.x) for tsc/vite. `npm run lint` passes
// --config, so the file patterns below are relative to app/frontend (the cwd).
// Notes:
// - Only the two classic hooks rules are enabled. The plugin's `recommended`
//   preset also ships React Compiler rules (set-state-in-effect, refs, purity,
//   ...); this app does not use the compiler, so they would flag correct code.
// - `eslint-config-prettier` comes last so it can switch off any formatting rule
//   that would fight Prettier.
export default tseslint.config(
  { ignores: ["dist", "node_modules", "public", "tools", "e2e/out"] },
  {
    files: ["src/**/*.{ts,tsx}"],
    extends: [js.configs.recommended, ...tseslint.configs.recommended],
    languageOptions: {
      ecmaVersion: 2022,
      globals: globals.browser,
    },
    plugins: {
      "react-hooks": reactHooks,
      "react-refresh": reactRefresh,
    },
    rules: {
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "warn",
      "react-refresh/only-export-components": ["warn", { allowConstantExport: true }],
      "@typescript-eslint/no-unused-vars": [
        "error",
        { argsIgnorePattern: "^_", varsIgnorePattern: "^_", caughtErrorsIgnorePattern: "^_" },
      ],
    },
  },
  {
    // The e2e smoke test is plain Node ESM (global WebSocket, fetch, process).
    files: ["e2e/*.mjs"],
    extends: [js.configs.recommended],
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: "module",
      globals: { ...globals.node, ...globals.browser },
    },
    rules: {
      "no-unused-vars": [
        "error",
        { argsIgnorePattern: "^_", varsIgnorePattern: "^_", caughtErrorsIgnorePattern: "^_" },
      ],
    },
  },
  prettier,
);
