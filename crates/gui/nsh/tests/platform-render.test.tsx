import { expect, open, test } from "nsh/test";

test("renders desktop pages and captures platform screenshots", async () => {
  const app = await open("../App.tsx", {
    width: 900,
    height: 510,
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": "target/platform-render-empty-music",
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "true",
      "zeedle.language": "en",
    },
  });

  await app.waitUntil(() => [0, 1, 2, 3, 4].some((index) => app.shows(`id:screen-${index}`)));
  await app.press("id:nav-0");
  await app.waitFor("id:screen-0");
  expect((await app.screenshot("target/platform-render-library.png")).length > 1000).toBe(true);

  await app.press("id:nav-3");
  // By page id, not by a label: the settings on this machine may be in any
  // language, and the page is what this screenshot covers.
  await app.waitFor("id:screen-3");
  expect((await app.screenshot("target/platform-render-settings.png")).length > 1000).toBe(true);

  await app.press("id:nav-4");
  await app.waitFor("id:about-nsh-link");
  expect((await app.screenshot("target/platform-render-about.png")).length > 1000).toBe(true);
});
