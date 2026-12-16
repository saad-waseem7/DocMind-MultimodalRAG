// Invoked only by test_browser.py against a disposable store.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';

const [url, pdf, locked] = process.argv.slice(2);
assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/);
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1366, height: 860 },
    reducedMotion: 'reduce',
  });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  const fits = async () =>
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.goto(url);
  await page.waitForSelector('#health.connected');
  await page.evaluate(() => document.fonts.ready);
  await fits();
  for (const width of [820, 390]) {
    await page.setViewportSize({ width, height: 844 });
    await fits();
  }
  await page.click('#theme');
  assert.equal(await page.getAttribute('html', 'data-theme'), 'dark');
  await page.setViewportSize({ width: 1366, height: 860 });
  await page.setInputFiles('#pdf-upload', pdf);
  await page.getByLabel('Workspace', { exact: true }).selectOption('coding');
  await page.click('#options .primary');
  await page.waitForSelector('#workspace', { timeout: 90000 });
  await page.fill('#chat-input', 'When does the orchard bloom?');
  await page.click('#send-btn');
  await page.click('.source');
  await page.waitForFunction(() => document.querySelector('#page-text').innerText.includes('orchard'));
  assert.equal(await page.inputValue('#page'), '2');
  await page.fill('#term', 'river');
  await page.press('#term', 'Enter');
  await page.click('.hit');
  await page.waitForFunction(() => document.querySelector('#page-text').innerText.includes('river'));
  await page.click('#summary');
  await page.waitForFunction(() => document.querySelectorAll('.sources').length === 2);
  const download = page.waitForEvent('download');
  await page.click('#export');
  assert.equal((await download).suggestedFilename(), 'DocMind-chat.md');
  await fits();
  await page.setViewportSize({ width: 390, height: 844 });
  await fits();
  await page.click('#close-reader');
  await fits();
  await page.fill('#chat-input', 'Save my draft');
  await page.getByRole('button', { name: 'Library', exact: true }).click();
  await page.waitForSelector('#library-status[data-state="ready"]');
  assert.equal(await page.isVisible('#workspace'), false);
  assert.match(await page.textContent('#library-status'), /Library refreshed/);
  await fits();
  const refreshed = page.waitForResponse((response) => response.url() === url + '/api/documents');
  await page.getByRole('button', { name: 'Refresh library' }).click();
  assert.equal((await refreshed).status(), 200);
  await page.waitForSelector('#library-status[data-state="ready"]');
  await page.click('[data-mode=coding]');
  assert.equal(await page.inputValue('#chat-input'), 'Save my draft');
  assert.equal(await page.locator('.sources').count(), 2);
  await page.reload();
  await page.click('[data-mode=coding]');
  assert.equal(await page.locator('.message').count(), 0);
  await page.fill('#chat-input', 'page 1 line 1');
  await page.click('#send-btn');
  await page.waitForSelector('code');
  assert.match(await page.textContent('code'), /Chapter One/);
  await page.setInputFiles('#pdf-upload', locked);
  await page.getByLabel('Workspace', { exact: true }).selectOption('coding');
  await page.getByLabel('PDF password').fill('sample password');
  await page.click('#options .primary');
  await page.waitForFunction(() => document.querySelector('#success-text').innerText.includes('protected.pdf'));
  assert.equal(await page.inputValue('#options input'), '');
  await page.fill('#chat-input', 'page 1');
  await page.click('#send-btn');
  await page.waitForSelector('code');
  assert.match(await page.textContent('code'), /Readable after unlock/);
  await page.click('#manage');
  await page.click('.danger');
  await page.click('.danger');
  await page.waitForFunction(() => document.querySelector('#count').innerText.startsWith('0'));
  await page.setInputFiles('#pdf-upload', pdf);
  await page.getByLabel('Workspace', { exact: true }).selectOption('manga');
  assert.equal(await page.getByLabel('Comic processing').inputValue(), 'local');
  await page.click('#options .primary');
  await page.waitForFunction(() => document.querySelector('#success-text').innerText.includes('orchard.pdf'));
  await page.fill('#chat-input', 'page 2');
  await page.click('#send-btn');
  await page.waitForSelector('code');
  assert.match(await page.textContent('code'), /orchard blooms/);
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
