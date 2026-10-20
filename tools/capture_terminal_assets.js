// Run through playwright-cli run-code --filename=tools/capture_terminal_assets.js
// after serving assets/terminal on 127.0.0.1:8766. All pages and outputs are local.
async (page) => {
  const browser = page.context().browser();
  const context = await browser.newContext({deviceScaleFactor: 2});
  const framesPage = await context.newPage();
  const stillPage = await context.newPage();
  const results = [];
  for (const mode of ['dark', 'light']) {
    for (const suffix of ['', '-mobile']) {
      for (const name of ['ingestion', 'status', 'scope']) {
        const stem = `${name}${suffix}-${mode}`;
        const url = `http://127.0.0.1:8766/${stem}.html`;
        await framesPage.goto(url);
        const count = await framesPage.evaluate(() => window.frameCount);
        const figure = framesPage.locator('svg');
        const bounds = await figure.boundingBox();
        const viewport = {width: Math.ceil(bounds.width), height: Math.ceil(bounds.height)};
        await framesPage.setViewportSize(viewport);
        // A single frame is a still; an animation keeps every frame for its GIF.
        for (let index = 0; count > 1 && index < count; index++) {
          await framesPage.evaluate(i => window.showFrame(i), index);
          await figure.screenshot({path: `eval/private/readme-terminal/output/playwright/${stem}/${String(index).padStart(3, '0')}.png`, scale: 'device'});
        }
        await stillPage.setViewportSize(viewport);
        await stillPage.goto(url);
        await stillPage.locator('svg').screenshot({path: `assets/terminal/${stem}.png`, scale: 'device'});
        results.push({name: stem, frames: count, ...viewport});
      }
    }
  }
  await context.close();
  return results;
}
