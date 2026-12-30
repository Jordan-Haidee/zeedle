import { expect, open, test } from "nsh/test";
import { AppConfig } from "zeedle-nsh/native";
import "./restore-app-config";

const originalConfig = AppConfig.load();

// The settings this test starts from, written before the app reads them: the
// About page with a collapsed sidebar, so the assertions below do not depend
// on the page and the sidebar state the machine last closed on. The language
// is `zh` here — the legacy `zeedle.language` key below is cleared, never read.
const initialConfig = { ...originalConfig, currentPage: 4, lang: "zh", sidebarExpanded: false };
const error = AppConfig.save(initialConfig);
if (error) throw new Error(error);

const legacySettings = {
  "zeedle.music-directory": "C:/legacy-music",
  "zeedle.volume": "0.62",
  "zeedle.play-mode": "repeat",
  "zeedle.show-spectrum": "false",
  "zeedle.language": "zh",
  "zeedle.light-theme": "true",
};

test("loads Slint TOML, clears legacy keys, and saves current UI state on dispose", async () => {
  const app = await open("../App.tsx", {
    width: 900,
    height: 510,
    colorScheme: "dark",
    storage: legacySettings,
  });

  await app.waitFor("id:screen-4");
  await new Promise((resolve) => setTimeout(resolve, 250));
  expect(Object.keys(app.storage()).filter((key) => key.startsWith("zeedle."))).toEqual([]);
  await app.press("id:sidebar-toggle");
  await app.waitFor("text:曲库");
  await app.wait(600);
  app.dispose();
  await new Promise((resolve) => setTimeout(resolve, 150));

  const saved = AppConfig.load();
  const normalizePath = (value: string | null | undefined) => value?.replaceAll("\\", "/") ?? null;
  for (const key of [
    "progress",
    "playMode",
    "sortKey",
    "sortAscending",
    "lang",
    "lightUi",
    "followSystemTheme",
    "volume",
    "showSpectrum",
    "currentPage",
    "galleryViewportY",
  ] as const) {
    expect(saved[key]).toBe(initialConfig[key]);
  }
  expect(normalizePath(saved.songDir)).toBe(normalizePath(initialConfig.songDir));
  expect(normalizePath(saved.currentSongPath)).toBe(normalizePath(initialConfig.currentSongPath));
  expect(saved.sidebarExpanded).toBe(!initialConfig.sidebarExpanded);
});
