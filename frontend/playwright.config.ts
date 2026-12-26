import { defineConfig } from '@playwright/test';

// Run by tests/test_page_browser.py, which starts the whole service and gives its address.
export default defineConfig({
  testDir: 'e2e',
  timeout: 150_000,                                      // a cold Ray start, then up to 25 s of playback
  reporter: 'list',
  outputDir: process.env.E2E_OUTPUT ?? 'node_modules/.e2e-results',
  use: {
    baseURL: process.env.E2E_URL ?? 'http://localhost:8080',
    screenshot: 'only-on-failure',
    // The 3D view needs WebGL; test machines have no graphics card.
    launchOptions: { args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] },
  },
});
