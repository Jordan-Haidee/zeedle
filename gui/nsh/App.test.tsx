import { expect, open, test } from "nsh/test";
import { AppConfig, Music } from "zeedle-nsh/native";
import type { AppSettings } from "zeedle-nsh/native";
import { createTrayOptions } from "./ui/tray";
import { closeWindow } from "./ui/window";
import "./tests/restore-app-config";

const musicDirectory = Music.defaultDirectory();

const configFromStorage = (storage: Record<string, string> = {}): AppSettings => ({
  songDir: storage["zeedle.music-directory"] ?? musicDirectory,
  currentSongPath: null,
  progress: 0,
  playMode: "inOrder",
  sortKey: "bySongName",
  sortAscending: true,
  lang: "en",
  lightUi: storage["zeedle.light-theme"] !== "false",
  followSystemTheme: storage["zeedle.light-theme"] === undefined,
  volume: 0.8,
  showSpectrum: storage["zeedle.show-spectrum"] === "true",
  currentPage: 0,
  sidebarExpanded: true,
  galleryViewportY: 0,
  closeToTray: false,
});

/** The settings the app last saved, read the way the app writes them. */
const savedConfig = () => AppConfig.load();

async function openApp(options: NonNullable<Parameters<typeof open>[1]>) {
  const error = AppConfig.save(configFromStorage(options.storage ?? {}));
  if (error) throw new Error(error);
  return open("./App.tsx", options);
}

/** The audio worker's state, as the worker reports it right now. */
const playback = () => Music.state();

/** The library scan, typed by the Rust struct instead of parsed from JSON. */
const librarySongs = () => Music.scan(musicDirectory);

test("theme toggle stays beside the window controls", async () => {
  const app = await openApp({ width: 900, height: 510, platform: "windows" });
  await app.waitFor("id:theme-toggle");
  const themeToggle = app.layout("id:theme-toggle");
  expect(themeToggle).not.toBe(null);
  expect(themeToggle!.x).toBeGreaterThan(500);
});

test("one pause click stays paused across playback state polls", async () => {
  const songs = await librarySongs();
  if (!songs.length)
    throw new Error("The default Music folder must contain a song for this playback test");
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    storage: { "zeedle.music-directory": musicDirectory },
  });
  await app.waitFor(`text:${songs[0].songName} - ${songs[0].singer}`);
  await app.press("id:control-play-pause");
  await app.waitFor("label:Pause");
  await app.press("id:control-play-pause");
  await app.waitUntil(() => playback().paused === true);
  for (let poll = 0; poll < 6; poll++) {
    await app.wait(120);
    expect(app.shows("label:Play")).toBe(true);
    expect(playback().paused).toBe(true);
  }
});

test("the About page NSH link opens in the browser", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: { "zeedle.light-theme": "false" },
  });
  await app.press("id:nav-4");
  await app.waitFor("id:about-nsh-link");
  await app.press("id:about-nsh-link");
  expect(app.openedUrls()).toContain("https://nsh.dev");
});

test("a link no app can open shows an error instead of failing silently", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: { "zeedle.light-theme": "false" },
  });
  await app.press("id:nav-4");
  await app.waitFor("id:about-nsh-link");
  await app.failOpenUrls("https://nsh.dev");
  await app.press("id:about-nsh-link");
  await app.waitFor("text:No app could open that link.");
});

test("tray actions restore the window, rescan songs, and expose exit", () => {
  const calls: string[] = [];
  const options = createTrayOptions(
    {
      show: () => calls.push("show"),
      focus: () => calls.push("focus"),
    },
    () => calls.push("rescan"),
    (english) => english,
  );

  options.onClick?.({ bounds: null });
  const showItem = options.menu?.[0];
  const rescanItem = options.menu?.[1];
  if (showItem && "onSelect" in showItem) showItem.onSelect?.();
  if (rescanItem && "onSelect" in rescanItem) rescanItem.onSelect?.();

  expect(calls).toEqual(["show", "focus", "show", "focus", "rescan"]);
  expect(options.menu?.[3]).toMatchObject({ label: "Exit", role: "quit" });
});

test("window close exits by default and hides only when keep-in-tray is enabled", () => {
  const calls: string[] = [];
  closeWindow(
    false,
    () => calls.push("hide"),
    () => calls.push("quit"),
  );
  expect(calls).toEqual(["quit"]);

  closeWindow(
    true,
    () => calls.push("hide"),
    () => calls.push("quit"),
  );
  expect(calls).toEqual(["quit", "hide"]);
});

test("the close to tray setting persists from the settings page", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    storage: { "zeedle.light-theme": "false" },
  });
  await app.waitFor("id:screen-0");
  expect(savedConfig().closeToTray).toBe(false);

  await app.press("id:nav-3");
  await app.waitFor("id:screen-3");
  await app.press("label:Keep in system tray when closing");
  await app.waitUntil(() => savedConfig().closeToTray);

  const window = app.window("main");
  await window.pressClose();
  expect(window.state()?.visible).toBe(false);
  expect(window.state() !== null).toBe(true);
});

test("the custom title bar close button follows the close to tray setting", async () => {
  const app = await openApp({ width: 900, height: 510, platform: "windows" });
  await app.waitFor("id:screen-0");
  await app.press("id:nav-3");
  await app.waitFor("id:screen-3");
  await app.press("label:Keep in system tray when closing");
  await app.waitUntil(() => savedConfig().closeToTray);
  await app.press("id:nav-0");
  await app.waitFor("id:screen-0");
  const window = app.window("main");

  await app.press("id:window-close");

  expect(window.state()?.visible).toBe(false);
  expect(window.state() !== null).toBe(true);
});

test("repeat and shuffle replace each other and toggle back to order", async () => {
  const app = await openApp({ width: 900, height: 510, platform: "windows" });
  await app.wait(100);
  for (const [button, expected] of [
    ["control-repeat", "recursive"],
    ["control-repeat", "inOrder"],
    ["control-shuffle", "random"],
    ["control-repeat", "inOrder"],
    ["control-shuffle", "random"],
  ] as const) {
    await app.press(`id:${button}`);
    await app.waitUntil(() => savedConfig().playMode === expected);
  }
});

test("navigates between the five Zeedle pages", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: { "zeedle.light-theme": "false" },
  });
  await app.wait(100);
  expect(app.shows("id:screen-0")).toBe(true);

  for (const index of [1, 2, 3, 4, 0] as const) {
    await app.press(`id:nav-${index}`);
    await app.waitFor(`id:screen-${index}`);
    expect(app.shows(`id:screen-${index}`)).toBe(true);
  }
});

test("playback shortcuts work from content and stay available to search typing", async () => {
  const songs = await librarySongs();
  if (!songs.length)
    throw new Error("The default Music folder must contain a song for this keyboard test");
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    storage: { "zeedle.music-directory": musicDirectory },
  });
  await app.waitFor(`text:${songs[0].songName} - ${songs[0].singer}`);

  await app.keyboard.press("space");
  await app.waitUntil(() => playback().paused === false);
  await app.keyboard.press("space");
  await app.waitUntil(() => playback().paused === true);

  await app.press("id:nav-1");
  await app.type("id:song-search", "test");
  await app.keyboard.press("space");
  expect(app.value("id:song-search")).toBe("test ");
  await app.type("id:song-search", "zz-no-match-998811");
  await app.waitFor("text:0 results found");
  expect(app.shows("text:No songs found in this folder")).toBe(false);
  expect(playback().paused).toBe(true);
});

test("cancelling Browse keeps the library and choosing a folder scans it once", async () => {
  const scans: string[] = [];
  const folder = "C:/Music/Selected";
  let dialogs = 0;
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    modules: {
      "nsh/desktop": { "FileDialog.openFolder": () => (++dialogs === 1 ? null : folder) },
      "zeedle-nsh/native": {
        "Music.scan": (path: string) => {
          scans.push(path);
          return [];
        },
      },
    },
  });
  await app.waitUntil(() => scans.length === 1);
  await app.press("id:nav-3");
  await app.waitFor("text:Browse…");
  await app.press("text:Browse…");
  await app.waitUntil(() => dialogs === 1);
  expect(scans).toEqual([musicDirectory]);
  await app.press("text:Browse…");
  await app.waitFor(`text:${folder}`);
  expect(scans).toEqual([musicDirectory, folder]);
});

test("metadata actions open editable and confirmation dialogs", async () => {
  const choices = ["C:/Art/broken.jpg", "C:/Songs/preview.lrc", null];
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    storage: { "zeedle.music-directory": musicDirectory },
    modules: {
      "nsh/desktop": { "FileDialog.openFile": () => choices.shift() },
      "zeedle-nsh/native": {
        "Music.coverFile": "",
        "Music.lyricsFile": "[00:01]Preview text",
      },
    },
  });
  await app.waitFor("text:一眼万年");
  await app.wait(300);
  await app.rightClick("text:一眼万年");
  await app.wait(100);
  await app.chooseMenuItem("Edit metadata…");
  await app.waitFor("text:Edit song metadata");
  await app.press("text:Select cover image");
  await app.waitFor("text:Could not read that image file.");
  await app.press("text:Select LRC file");
  await app.waitFor("text:preview.lrc");
  await app.press("text:Select LRC file");
  await app.waitUntil(() => choices.length === 0);
  expect(app.texts()).toContain("[00:01]Preview text");
  await app.press("id:edit-cancel");
  await app.wait(250);
  await app.rightClick("text:一眼万年");
  await app.wait(100);
  await app.chooseMenuItem("Delete song…");
  await app.waitFor("text:Delete this song?");
  expect(app.texts()).toContain("Delete this song?");
  await app.press("id:delete-cancel");
});

test("song rows start playback only on double click", async () => {
  const songs = await librarySongs();
  if (!songs.length)
    throw new Error("The default Music folder must contain a song for this playback test");
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("text:万疆");
  await app.waitFor(`text:${songs[0].songName} - ${songs[0].singer}`);
  await app.press("text:万疆");
  await app.wait(100);
  expect(app.texts()).toContain(`${songs[0].songName} - ${songs[0].singer}`);
  expect(app.shows("text:万疆 - 李玉刚")).toBe(false);
  await app.press("text:万疆");
  await app.wait(100);
  expect(app.texts()).toContain("万疆 - 李玉刚");
});

test("double clicking the player song info jumps to the lyrics page", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("id:player-song-info");
  await app.press("id:player-song-info");
  await app.wait(600);
  expect(app.shows("id:screen-2")).toBe(false);

  await app.press("id:player-song-info");
  await app.press("id:player-song-info");
  await app.waitFor("id:screen-2");
});

test("double clicking the player time jumps to the lyrics page", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("id:player-time");
  await app.press("id:player-time");
  await app.press("id:player-time");
  await app.waitFor("id:screen-2");
});

test("double clicking the lyrics background returns to the gallery", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.press("id:nav-2");
  await app.waitFor("id:screen-2");
  await app.waitFor("id:lyrics-artwork");
  await app.press("id:lyrics-artwork");
  await app.press("id:lyrics-artwork");
  await app.waitFor("id:screen-0");
});

test("double clicking a lyric line keeps the lyrics page open", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("text:Love Story");
  await app.press("text:Love Story");
  await app.press("text:Love Story");
  await app.waitFor("text:Love Story - Taylor Swift");
  await app.press("id:nav-2");
  await app.waitFor("text:We were both young when I first saw you");
  await app.press("text:We were both young when I first saw you");
  await app.press("text:We were both young when I first saw you");
  await app.wait(100);
  expect(app.shows("id:screen-2")).toBe(true);
});

test("pressing a lyric seeks the playing song", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("text:Love Story");
  await app.press("text:Love Story");
  await app.press("text:Love Story");
  await app.waitFor("text:Love Story - Taylor Swift");
  await app.wait(200);
  const positionBeforeSeek = playback().position;
  await app.press("id:nav-2");
  await app.waitFor("text:We were both young when I first saw you");
  await app.press("text:We were both young when I first saw you");
  await app.wait(150);
  const seekState = playback();
  expect(seekState.position > positionBeforeSeek + 10).toBe(true);
  await app.press("id:nav-0");
  await app.wait(120);
  // The lyric sits at 16.6 s and the track keeps playing from there, so the
  // progress label reads a second either side of it.
  expect(app.texts().some((text) => /^00:1[6-8] \//.test(text))).toBe(true);
});

test("lyric seek is retained before playback starts", async () => {
  const directory = musicDirectory;
  const songs = await Music.scan(directory);
  const song = songs.find((item) => item.songName === "Deadman");
  if (!song) throw new Error("Deadman seek fixture was not found");
  const lines = (await Music.trackDetails(song.songPath)).lyrics;
  const target = lines.find((line) => line.time >= 10);
  if (!target) throw new Error("Deadman seek fixture has no timestamped lyrics");

  Music.stop();
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": directory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });
  await app.waitFor(`text:${song.songName} - ${song.singer}`);
  await app.press("id:nav-2");
  await app.waitFor(`text:${target.text}`);
  await app.press(`text:${target.text}`);
  await app.wait(200);
  const state = playback();
  expect(state.position >= target.time - 1).toBe(true);
});

test("playback keeps the active lyric in the visible list", async () => {
  const directory = musicDirectory;
  const songs = await Music.scan(directory);
  const song = songs.find((item) => item.songName === "Love Story");
  if (!song) throw new Error("Love Story fixture was not found");
  const lyricItems = (await Music.trackDetails(song.songPath)).lyrics;
  const targetTime = Math.max(
    ...lyricItems.filter((line) => line.time <= 90).map((line) => line.time),
  );
  const steps = new Set(
    lyricItems.filter((line) => line.time > 0 && line.time <= targetTime).map((line) => line.time),
  ).size;
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": directory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("text:Love Story");
  await app.press("text:Love Story");
  await app.press("text:Love Story");
  await app.waitFor("text:Love Story - Taylor Swift");
  await app.press("id:nav-2");
  for (let index = 0; index < steps; index++) await app.keyboard.press("right");
  await app.wait(120);
  expect(app.shows("id:lyric-active")).toBe(true);
});

test("the About page shows the NSH browser link", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: { "zeedle.light-theme": "false" },
  });
  await app.wait(100);
  await app.press("id:nav-4");
  await app.waitFor("text:NSH");
  expect(app.shows("id:about-nsh-link")).toBe(true);
  // The version comes from nsh.json via appInfo(), so the About page always
  // shows a semver rather than a copy that can drift.
  const versionText = app.texts().find((text) => text.includes("Version:"));
  expect(versionText).toMatch(/Version:\s*\d+\.\d+\.\d+/);
});

test("clicking the progress bar seeks the playing song", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("text:一眼万年");
  await app.press("text:一眼万年");
  await app.press("text:一眼万年");
  await app.waitFor("text:一眼万年 - S.H.E");
  await app.wait(200);
  const started = playback();
  await app.press("id:progress-seek");
  await app.wait(150);
  const tapped = playback().position;
  expect(tapped > started.position + started.duration * 0.4).toBe(true);
});

test("dragging the progress slider seeks when the drag ends", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("text:一眼万年");
  await app.press("text:一眼万年");
  await app.press("text:一眼万年");
  await app.waitFor("text:一眼万年 - S.H.E");
  await app.wait(150);
  const before = playback().position;
  const progressBefore = app.texts().find((text) => text.includes(" / 04:29"));
  await app.dragAndHold("label:Playback progress", { x: 150, y: 0 });
  await app.wait(100);
  await app.waitFor("id:progress-thumb-time");
  expect(app.shows("id:progress-thumb-time")).toBe(true);
  const during = playback().position;
  const progressDuring = app.texts().find((text) => text.includes(" / 04:29"));
  expect(progressDuring !== progressBefore).toBe(true);
  expect(during < before + 5).toBe(true);
  await app.drop();
  await app.wait(150);
  const after = playback().position;
  expect(after > before + 5).toBe(true);
});

test("dragging the volume slider changes playback volume when the drag ends", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: {
      "zeedle.music-directory": musicDirectory,
      "zeedle.light-theme": "false",
      "zeedle.show-spectrum": "false",
    },
  });

  await app.waitFor("text:一眼万年");
  await app.hover("id:volume-control");
  await app.waitFor("label:Volume");
  await app.wait(150);
  const before = playback().volume;
  await app.dragAndHold("label:Volume", { x: 0, y: 20 });
  await app.wait(150);
  const during = playback().volume;
  expect(during).toBeCloseTo(before, 2);
  await app.drop();
  await app.waitUntil(() => {
    const volume = playback().volume;
    return Math.abs(volume - before) > 0.1;
  });
});

test("mounted settings restyle when the system appearance changes", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
  });

  await app.wait(100);
  expect(savedConfig().followSystemTheme).toBe(true);
  await app.press("id:nav-3");
  await app.wait(250);
  const darkPlayback = app.spanStyle("text:Playback").color;
  await app.setColorScheme("light");
  const lightPlayback = app.spanStyle("text:Playback").color;
  expect(lightPlayback === darkPlayback).toBe(false);
  await app.setColorScheme("dark");
  expect(app.spanStyle("text:Playback").color).toBe(darkPlayback);
});

test("turning off system-follow pins the current appearance", async () => {
  const app = await openApp({
    width: 900,
    height: 510,
    platform: "windows",
    colorScheme: "dark",
    storage: { "zeedle.light-theme": "false" },
  });

  await app.wait(100);
  await app.press("id:nav-3");
  await app.wait(250);
  await app.press("text:Follow system theme");
  await app.setColorScheme("light");
  const lightText = app.spanStyle("text:Music directory").color;
  await app.press("text:Follow system theme");
  await app.wait(300);
  expect(savedConfig().followSystemTheme).toBe(false);
  expect(savedConfig().lightUi).toBe(true);
  const pinnedText = app.spanStyle("text:Music directory").color;
  await app.setColorScheme("dark");
  await app.wait(100);
  expect(pinnedText).toBe(lightText);
  expect(app.spanStyle("text:Music directory").color).toBe(pinnedText);
});
