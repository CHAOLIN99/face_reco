import { defineConfig, devices } from '@playwright/test';

// Smoke test of the production build (vite preview serves web/dist under /face_reco/).
// SITE_URL=https://chaolin99.github.io/face_reco/ runs it against the deployed site instead.
const SITE_URL = process.env.SITE_URL;
const LOCAL = 'http://localhost:4173/face_reco/';

export default defineConfig({
  testDir: 'e2e',
  timeout: 90_000,
  retries: process.env.CI ? 1 : 0,
  use: { baseURL: SITE_URL ?? LOCAL, trace: 'retain-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: SITE_URL
    ? undefined
    : { command: 'npx vite preview --port 4173 --strictPort', url: LOCAL, reuseExistingServer: !process.env.CI },
});
