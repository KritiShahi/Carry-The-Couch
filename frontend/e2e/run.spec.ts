import { expect, test } from '@playwright/test';

test('submit a simulation, see it move, see the result', async ({ page }) => {
  const problems: string[] = [];
  page.on('pageerror', (e) => problems.push(String(e)));

  await page.goto('/');
  await page.getByRole('button', { name: 'L1 Open floor' }).click();
  await page.getByRole('button', { name: '2 robots', exact: true }).click();
  await page.getByLabel('Episodes', { exact: true }).fill('2');
  await page.getByRole('button', { name: 'Run simulation' }).click();

  // Frames arrive: both episodes have a tile, and the clock of the 3D view moves on.
  await expect(page.locator('.tile')).toHaveCount(2, { timeout: 90_000 });
  const clock = page.locator('.hud dd').first();
  const seconds = async () => parseFloat(await clock.innerText());
  await expect.poll(seconds, { timeout: 30_000 }).toBeGreaterThan(0.5);
  const before = await seconds();
  await expect.poll(seconds).toBeGreaterThan(before);

  await expect(page.getByRole('region', { name: 'Result' })).toContainText('of 2 episodes reached the goal', { timeout: 60_000 });
  await expect(page.locator('.tile.running')).toHaveCount(0);
  await expect(page.getByRole('region', { name: 'Simulation status' })).toContainText('Finished');
  await expect(page.getByRole('region', { name: 'Latest simulations' }).getByRole('listitem').first())
    .toContainText('L1, 2 robots, 2 ep.');
  expect(problems).toEqual([]);
});
