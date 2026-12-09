import { fileURLToPath } from 'node:url';
import { expect, test } from '@playwright/test';

const fixture = (name: string) =>
  fileURLToPath(new URL(`../src/test/fixtures/${name}`, import.meta.url));

test('detects faces on-device, with no request to any other origin', async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? '').origin;
  const problems: string[] = [];
  const foreign: string[] = [];
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
  page.on('request', (r) => {
    const u = new URL(r.url());
    if (u.protocol.startsWith('http') && u.origin !== origin) foreign.push(r.url());
  });
  page.on('response', (r) => { if (r.status() >= 400) problems.push(`${r.status()} ${r.url()}`); });

  await page.goto('./');
  await expect(page.getByRole('heading', { level: 1, name: 'Face Studio' })).toBeVisible();
  await expect(page.getByText('Ready — choose an image to detect faces.')).toBeVisible({ timeout: 60_000 });

  await page.getByRole('tabpanel', { name: 'Detect & recognise' }).locator('input[type=file]').setInputFiles(fixture('synthetic_three_faces.jpg'));
  await expect(page.getByText('3 faces detected')).toBeVisible({ timeout: 60_000 });

  await page.getByRole('tabpanel', { name: 'Detect & recognise' }).locator('input[type=file]').setInputFiles(fixture('synthetic_one_face.jpg'));
  await expect(page.getByText('1 face detected')).toBeVisible({ timeout: 60_000 });

  expect(foreign, 'requests to other origins').toEqual([]);
  expect(problems).toEqual([]);
});
