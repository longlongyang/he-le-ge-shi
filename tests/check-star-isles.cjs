// Optional browser acceptance test. Game and engine tests have no npm dependencies.
'use strict';
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function check() {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH});
  try {
    const page = await browser.newPage({viewport: {width: 390, height: 844}, hasTouch: true, isMobile: true});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('requestfailed', request => errors.push(request.url()));
    page.on('request', request => {
      if (/^https?:/.test(request.url())) errors.push(request.url());
    });
    await page.goto(pathToFileURL(process.argv[2] || 'star-isles/index.html').href);
    const tap = selector => page.locator(selector).first().tap();
    const live = '.tile:not([hidden]):not(.blocked)';
    const face = k => live + '[data-face="' + k + '"]';
    const slots = () => page.locator('.slot.filled').count();
    const visible = () => page.locator(live).evaluateAll(els => els.map(el => [el.dataset.id, el.dataset.face]));
    const first = await visible();
    await tap('#helpBtn');
    await tap('#options .primary');
    await tap('#audio');
    for (const k of [0, 1, 0, 0]) await tap(face(k));
    assert.equal(await slots(), 1);
    assert.equal(await page.locator('#progress').innerText(), '3 / 45');
    await tap('[data-action=undo]');
    assert.equal(await slots(), 3);
    await tap('[data-action=hold]');
    assert.equal(await slots(), 0);
    await tap('[data-action=shuffle]');
    await tap('[data-action=hint]');
    const shuffled = await visible();
    await page.reload();
    assert.deepEqual(await visible(), shuffled);
    assert.equal(await page.locator('#shelf .tile').count(), 3);
    await tap('#shelf .tile');
    await tap('#levelBtn');
    await tap('#options button:nth-child(6)');
    assert.equal(await slots(), 0);
    await tap('#levelBtn');
    await tap('#options button:first-child');
    assert.equal(await slots(), 1);
    await tap('#reset');
    await tap('#options .primary');
    assert.deepEqual(await visible(), first);
    for (let k = 0; k < 6; k++) await tap(face(k));
    assert.equal(await slots(), 6);
    const remained = await visible();
    await tap('[data-action=shuffle]');
    assert.deepEqual(await visible(), remained);
    await tap(live);
    assert.equal(await slots(), 7);
    assert.equal(await page.locator('#modalTitle').innerText(), '收集槽已满');
    await tap('#options .primary');
    assert.equal(await slots(), 6);
    await tap('[data-action=hold]');
    assert.equal(await slots(), 3);
    await tap('#reset');
    await tap('#options button:nth-child(2)');
    assert.notDeepEqual(await visible(), first);
    console.log('Touch, undo, hold, shuffle, hints, persistence, retry and loss recovery passed');

    await page.evaluate(() => localStorage.clear());
    await page.reload();
    await page.emulateMedia({reducedMotion: 'reduce'});
    const views = [[390,844], [1280,720], [320,570], [844,390], [768,1024], [360,740]];
    for (const [stage, [width, height]] of views.entries()) {
      await page.setViewportSize({width, height});
      const steps = await page.evaluate(() => {
        const $ = q => document.querySelector(q);
        if (document.documentElement.scrollHeight > innerHeight || document.body.scrollWidth > innerWidth) {
          throw Error('UI extends outside the viewport');
        }
        let count = 0;
        while (!$('#modal').open && count < 200) {
          $('[data-action=hint]').click();
          const card = $('.hinted:not([hidden])');
          if (!card) throw Error($('#message').textContent);
          const r = card.getBoundingClientRect();
          const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
          if (hit?.closest('.tile') !== card) throw Error('Hint is not reachable');
          card.click();
          count++;
        }
        return count;
      });
      assert.equal(steps, [45, 63, 90, 108, 132, 168][stage]);
      assert.match(await page.locator('#modalTitle').innerText(), /点亮/);
      console.log('Stage', stage + 1, 'passed in', steps, 'picks');
      await page.locator('#options .primary').click();
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

check().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
