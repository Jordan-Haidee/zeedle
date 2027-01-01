import {
  appInfo,
  cleanup,
  effect,
  Image,
  LayoutAnimation,
  MediaSession,
  openUrl,
  resource,
  List,
  Scroll,
  Storage,
  View,
  colorScheme,
  computed,
  keymap,
  setColorScheme,
  signal,
  token,
  type InputRef,
  type JSX,
  type ListRef,
  type PressEvent,
  type Signal,
  type ViewRef,
} from "nsh";
import { Checkbox as NshCheckbox, Input, Switch, TitleBar } from "nsh/base";
import { platform } from "process";
import { ProgressSlider } from "./components/ProgressSlider";
import { PlayerTransportButton, VolumeControl } from "./components/PlayerControls";
import { Text } from "./components/Text";
import { Application, currentWindow, FileDialog, Menu, Tray, Window } from "nsh/desktop";
import { AppConfig, Music } from "zeedle-nsh/native";
import { LucideIcon, type LucideName } from "./icons";
import { languageName, parseLanguage, translate, type Language } from "./translations";
import type { TranslationKey } from "nsh/i18n";
import { createTrayOptions } from "./tray";
import type { Page, PlayMode, SongInfo, SortField } from "./types";
import type { AppSettings } from "zeedle-nsh/native";
import { sameSongPath, timeLabel } from "./format";
import { playback } from "./playbackStore";
import { updates } from "./updateStore";
import { lyricIndexAt, recordTrack, resetHistory, selectTrack } from "./playback";
import { closeWindow } from "./window";

const contentCornerStyle = {
  borderRadius: 10,
  borderTopRightRadius: 0,
  borderBottomRightRadius: 0,
  borderBottomLeftRadius: 0,
};

const startupStartedAt = Date.now();
const cover = Music.sharedSvg("cover.svg");
const config = AppConfig.load();
setColorScheme(config.followSystemTheme ? "system" : config.lightUi ? "light" : "dark");

function AppWindow() {
  const appFontFamily = AppConfig.defaultFontFamily();
  const win = currentWindow();
  const page = signal<Page>(Math.max(0, Math.min(4, config.currentPage)) as Page);
  const expanded = signal(config.sidebarExpanded);
  const closeToTray = signal(config.closeToTray);
  const checkForUpdates = signal(config.checkForUpdates);
  const lastUpdateCheck = signal(config.lastUpdateCheck);
  const skippedUpdateVersion = signal(config.skippedUpdateVersion);
  const updateTrackWidth = signal(1);
  // The self-update card and the automatic check exist on Windows only, as
  // in the Slint frontend; the Rust side gates the check the same way.
  const updatesSupported = platform === "windows";
  const light = () => colorScheme() === "light";
  const followSystem = signal(config.followSystemTheme);
  const language = signal<Language>(parseLanguage(config.lang));
  const directory = signal(config.songDir || Music.defaultDirectory());
  const songs = signal<SongInfo[]>([]);
  const current = signal<SongInfo | null>(null);
  const track = resource(
    () => current()?.songPath,
    async (path) => ({ path, ...(await Music.trackDetails(path)) }),
  );
  // A resource keeps its previous value while refreshing. Never show another song's lyrics.
  const details = computed(() => {
    const data = track();
    return data?.path === current()?.songPath ? data : undefined;
  });
  const lyrics = () => details()?.lyrics ?? [];
  const art = () => details()?.cover || cover;
  const query = signal("");
  const loading = signal(true);
  const pulse = signal(30);
  effect(() => {
    if (!loading()) return;
    function animate() {
      pulse.set(30 + 4 * Math.sin((Date.now() * Math.PI) / 600));
      timer = setTimeout(animate, 40);
    }
    let timer = setTimeout(animate, 40);
    return () => clearTimeout(timer);
  });
  const sortField = signal<SortField>(
    config.sortKey === "bySinger"
      ? "singer"
      : config.sortKey === "byDuration"
        ? "durationSecs"
        : "songName",
  );
  const ascending = signal(config.sortAscending);
  const mode = signal<PlayMode>(config.playMode);
  // The position shows the finger's value (or the one just seeked to) until
  // the audio worker reports it back; `reportedPosition` is Rust's.
  const dragPosition = signal<number | null>(null);
  const pendingSeek = signal<number | null>(null);
  const { position: reportedPosition, status, spectrum: spectrumBars } = playback;
  const position = () => dragPosition() ?? pendingSeek() ?? reportedPosition();
  const duration = () => status().duration;
  const paused = () => status().paused;
  const playerLoaded = signal(false);
  const volume = signal(config.volume);
  const showSpectrum = signal(config.showSpectrum);
  const galleryViewportY = signal(config.galleryViewportY);
  const requestedSongPath = config.currentSongPath;
  // A paused preview after the first scan is not a user selection.
  const selectedPath = signal<string | null>(requestedSongPath ?? null);
  // Errors this page knows about (a scan, a picker); the audio worker's own
  // error rides on `status` and is dismissed through `Music.clearError`.
  const pageError = signal("");
  effect(() => {
    const error = track.error();
    if (error) pageError.set(String(error));
  });
  const playerError = () => pageError() || status().error;
  const trackWidth = signal(1);
  let searchInputRef: InputRef | undefined;
  let contentPaneRef: ViewRef | undefined;
  const editingSong = signal<SongInfo | null>(null);
  const editTitle = signal("");
  const editArtist = signal("");
  const editAlbum = signal("");
  const editCoverPath = signal("");
  const editCoverPreview = signal<string>(cover);
  const editLyricsPath = signal("");
  const editLyricsPreview = signal("");
  const editError = signal("");
  const editSaving = signal(false);
  const deleteTarget = signal<SongInfo | null>(null);
  let lyricListRef!: ListRef;
  let lastAutoScrolledLyric = -1;
  let manualLyricsScrollUntil = 0;
  let ignoreProgrammaticLyricsScrollUntil = 0;
  let lastLyricsScrollOffset: number | null = null;
  // The worker's count of finished tracks, as this page last saw it: a change
  // means the track ended, whatever the position says. -1: not read yet, so the
  // first effect run takes the count as the starting point. Reading it here
  // would re-run this whole body on every playback change: `<Window>{AppWindow}`
  // makes the body a render effect, and it starts the scan and the load.
  let completedTracks = -1;

  const t = (key: TranslationKey) => translate(language(), key);
  function handleWindowClose() {
    saveConfig();
    closeWindow(
      closeToTray(),
      () => win.hide(),
      () => Application.quit(),
    );
  }

  // Turning the switch on is an explicit request: check now (manual checks
  // ignore the throttle and any skipped version, on the Rust side).
  function setCheckForUpdates(enabled: boolean) {
    checkForUpdates.set(enabled);
    if (enabled) AppConfig.checkForUpdatesNow();
  }

  function skipUpdateVersion() {
    const version = updates().version;
    if (version) skippedUpdateVersion.set(version);
    AppConfig.skipUpdate();
  }

  // Persist first, then let Rust stop audio and launch the installer;
  // quitting here (not hiding to the tray) lets it replace the app files.
  function installUpdate() {
    saveConfig();
    if (!AppConfig.installUpdate()) Application.quit();
  }
  win.on("closePress", handleWindowClose);
  async function openExternalUrl(url: string) {
    try {
      const { opened } = await openUrl(url);
      if (!opened) pageError.set(t("No app could open that link."));
    } catch (error) {
      pageError.set(String(error));
    }
  }

  const sortKey = (): AppSettings["sortKey"] =>
    sortField() === "singer"
      ? "bySinger"
      : sortField() === "durationSecs"
        ? "byDuration"
        : "bySongName";
  const displayedSongs = computed(() => {
    const items = songs();
    const key = sortKey();
    if (!items.length || (key === "bySongName" && ascending())) return items;
    return Music.songOrder(key, ascending()).map((i) => items[i]);
  });

  const searchResults = computed(() => {
    const items = songs();
    const term = query().trim();
    if (!items.length || !term) return [];
    return Music.matchingSongs(term).map((i) => items[i]);
  });

  let scanId = 0;
  async function refreshSongs(path = directory()) {
    const id = ++scanId;
    loading.set(true);
    pageError.set("");
    try {
      const result = await Music.scan(path);
      if (id !== scanId) return;
      songs.set(result);
      directory.set(path);
      const selected = result.find((song) => song.songPath === current()?.songPath);
      if (selected) {
        current.set(selected);
        return;
      }
      stopPlayback();
      // The current song is replaced by an unrecorded preview, so the
      // core selection cursor no longer describes it: start it over.
      resetHistory();
      const active =
        result.find((song) => sameSongPath(song.songPath, requestedSongPath)) ?? result[0];
      current.set(active ?? null);
      selectedPath.set(
        active && sameSongPath(active.songPath, requestedSongPath) ? active.songPath : null,
      );
      if (!active) return;
      playerLoaded.set(true);
      Music.load(active.songPath);
      if (sameSongPath(active.songPath, requestedSongPath) && config.progress > 0) {
        seekTo(Math.min(config.progress, active.durationSecs));
      }
    } catch (error) {
      if (id === scanId) pageError.set(String(error));
    } finally {
      if (id === scanId) loading.set(false);
    }
  }

  Tray.set(createTrayOptions(win, () => void refreshSongs(), t));

  function playSong(song: SongInfo, addHistory = true) {
    current.set(song);
    selectedPath.set(song.songPath);
    lastAutoScrolledLyric = -1;
    playerLoaded.set(true);
    dragPosition.set(null);
    pendingSeek.set(0);
    pageError.set("");
    if (addHistory) {
      recordTrack(song.songPath);
    }
    Music.play(song.songPath);
  }

  function stepTrack(direction: -1 | 1) {
    // The displayed queue, via the shared core selection in Rust.
    const step = selectTrack(displayedSongs(), current()?.songPath ?? null, mode(), direction);
    if (!step.song) return;
    playSong(step.song, false);
  }

  const playNext = () => stepTrack(1);
  const playPrevious = () => stepTrack(-1);

  function stopPlayback() {
    Music.stop();
    playerLoaded.set(false);
    lastAutoScrolledLyric = -1;
    dragPosition.set(null);
    pendingSeek.set(0);
  }

  function setPaused(target: boolean) {
    if (playerLoaded()) {
      if (!target) selectedPath.set(current()?.songPath ?? null);
      Music.setPaused(target);
    } else if (!target) {
      const song = current() ?? displayedSongs()[0];
      if (song) playSong(song, !current());
    }
  }

  function togglePlay() {
    setPaused(playerLoaded() && !paused());
  }

  MediaSession.setActionHandler("play", () => setPaused(false));
  MediaSession.setActionHandler("pause", () => setPaused(true));
  MediaSession.setActionHandler("stop", stopPlayback);
  effect(() => {
    const song = current();
    MediaSession.metadata =
      song && playerLoaded()
        ? { title: song.songName, artist: song.singer, album: details()?.album || undefined }
        : null;
  });
  effect(() => {
    MediaSession.playbackState = !playerLoaded() ? "none" : paused() ? "paused" : "playing";
  });
  cleanup(() => {
    MediaSession.setActionHandler("play", null);
    MediaSession.setActionHandler("pause", null);
    MediaSession.setActionHandler("stop", null);
    MediaSession.metadata = null;
    MediaSession.playbackState = "none";
  });

  /**
   * Seek to `seconds`, showing the target until the worker reports it back:
   * a seek the worker never confirms (a file that cannot seek) still hands the
   * progress bar back to it after a moment. `duration()` is still the previous
   * track's for a moment after a load, so a limit of zero means unclamped.
   */
  function seekTo(seconds: number) {
    const limit = duration();
    const next = Math.max(0, limit > 0 ? Math.min(limit, seconds) : seconds);
    pendingSeek.set(next);
    dragPosition.set(null);
    selectedPath.set(current()?.songPath ?? null);
    Music.seek(next);
  }

  const seekConfirmed = computed(() => {
    const target = pendingSeek();
    return target !== null && Math.abs(reportedPosition() - target) <= 0.5;
  });
  effect(() => {
    if (pendingSeek() === null) return;
    // One timer per request. Confirmation, a newer seek or disposal cancels the timeout.
    const timer = setTimeout(() => pendingSeek.set(null), seekConfirmed() ? 0 : 1500);
    return () => clearTimeout(timer);
  });

  function progressAtX(x: number) {
    const width = trackWidth();
    return width > 0 && duration() > 0 ? Math.max(0, Math.min(1, x / width)) * duration() : 0;
  }

  function noteManualLyricsScroll() {
    manualLyricsScrollUntil = Date.now() + 5000;
    lastAutoScrolledLyric = -1;
  }

  function observeLyricsScroll(offset: number) {
    const changed =
      lastLyricsScrollOffset !== null && Math.abs(offset - lastLyricsScrollOffset) > 2;
    lastLyricsScrollOffset = offset;
    if (changed && Date.now() >= ignoreProgrammaticLyricsScrollUntil) noteManualLyricsScroll();
  }

  function autoScrollLyrics(seconds: number) {
    if (page() !== 2 || paused() || Date.now() < manualLyricsScrollUntil || !lyricListRef) return;
    const activeIndex = lyricIndexAt(lyrics(), seconds);
    if (activeIndex < 0 || activeIndex === lastAutoScrolledLyric) return;
    lastAutoScrolledLyric = activeIndex;
    ignoreProgrammaticLyricsScrollUntil = Date.now() + 350;
    lyricListRef.scrollToIndex({ index: Math.max(0, activeIndex - 5), animated: false });
  }

  const activeLyric = computed(() => lyricIndexAt(lyrics(), position()));

  function seekBy(seconds: number) {
    if (page() === 2 && lyrics().length) {
      const target =
        seconds < 0
          ? ([...lyrics()].reverse().find((line) => line.time < position() - 0.5)?.time ?? 0)
          : (lyrics().find((line) => line.time > position() + 0.5)?.time ?? position());
      seekTo(target);
    } else {
      seekTo(position() + seconds);
    }
  }

  function navigateToPage(target: Page) {
    searchInputRef?.blur();
    if (target === 2) {
      lastAutoScrolledLyric = -1;
      lastLyricsScrollOffset = null;
      ignoreProgrammaticLyricsScrollUntil = Date.now() + 500;
    }
    page.set(target);
    contentPaneRef?.focus();
  }

  // Match Slint: a double click on the player panel opens the lyrics page,
  // and a double click on the lyrics page returns to the gallery.
  function navigateOnDoubleClick(event: PressEvent | undefined, target: Page) {
    if (event?.clickCount === 2) navigateToPage(target);
  }

  const shortcuts = {
    space: togglePlay,
    left: () => seekBy(-15),
    right: () => seekBy(15),
    up: playPrevious,
    down: playNext,
    f1: () => navigateToPage(0),
    f2: () => navigateToPage(1),
    f3: () => navigateToPage(2),
    f4: () => navigateToPage(3),
    f5: () => navigateToPage(4),
  };

  // `scope: "app"`: the app has one window, and 0.9's headless test host
  // gives a `<Window>`'s children no window to scope to (`scope: "window"`
  // throws there, while the desktop hosts accept it), so an app-wide binding
  // is the one form both hosts run.
  keymap.bind(shortcuts, { when: "notEditing", scope: "app" });

  async function chooseDirectory() {
    try {
      const path = await FileDialog.openFolder({ title: t("Music directory") });
      if (path) await refreshSongs(path);
    } catch (error) {
      pageError.set(String(error));
    }
  }

  async function beginEdit(song: SongInfo) {
    editingSong.set(song);
    editTitle.set(song.songName);
    editArtist.set(song.singer);
    editAlbum.set("");
    editCoverPath.set("");
    editCoverPreview.set(cover);
    editLyricsPath.set("");
    editLyricsPreview.set("");
    editError.set("");
    try {
      const metadata = await Music.editorMetadata(song.songPath);
      if (editingSong() === song) {
        if (editTitle() === song.songName) editTitle.set(metadata.title || song.songName);
        if (editArtist() === song.singer) editArtist.set(metadata.artist || song.singer);
        if (!editAlbum()) editAlbum.set(metadata.album);
        if (!editCoverPath()) editCoverPreview.set(metadata.cover || cover);
        if (!editLyricsPath()) editLyricsPreview.set(metadata.lyrics);
      }
    } catch (error) {
      if (editingSong() === song) editError.set(String(error));
    }
  }

  async function chooseAttachment(kind: "cover" | "lyrics") {
    const song = editingSong();
    if (!song || editSaving()) return;
    const image = kind === "cover";
    const title = image ? t("Select cover image") : t("Select LRC file");
    try {
      const path = await FileDialog.openFile({
        title,
        filters: [
          {
            name: image ? t("Album cover") : t("Lyrics"),
            extensions: image ? ["png", "jpg", "jpeg"] : ["lrc"],
          },
        ],
      });
      if (!path || editingSong() !== song) return;
      const preview = await (image ? Music.coverFile(path) : Music.lyricsFile(path));
      if (editingSong() !== song) return;
      if (!preview) {
        editError.set(
          image ? t("Could not read that image file.") : t("Could not read that LRC file."),
        );
        return;
      }
      if (image) {
        editCoverPath.set(path);
        editCoverPreview.set(preview);
      } else {
        editLyricsPath.set(path);
        editLyricsPreview.set(preview);
      }
      editError.set("");
    } catch (error) {
      if (editingSong() === song) editError.set(String(error));
    }
  }

  async function saveEdit() {
    const song = editingSong();
    if (!song || editSaving()) return;
    if (!editTitle().trim() || !editArtist().trim()) {
      editError.set(t("Title and artist are required."));
      return;
    }
    editSaving.set(true);
    editError.set("");
    try {
      const error = await Music.updateMetadata(
        song.songPath,
        editTitle(),
        editArtist(),
        editAlbum(),
        editCoverPath(),
        editLyricsPath(),
      );
      if (error) {
        editError.set(error);
        return;
      }
      editingSong.set(null);
      if (song.songPath === current()?.songPath) track.refetch();
      await refreshSongs();
    } catch (error) {
      editError.set(String(error));
    } finally {
      editSaving.set(false);
    }
  }

  async function confirmDelete() {
    const song = deleteTarget();
    if (!song) return;
    const error = await Music.deleteSong(song.songPath);
    deleteTarget.set(null);
    if (error) {
      pageError.set(error);
      return;
    }
    await refreshSongs();
  }

  void (async () => {
    // Drop the pre-TOML Storage keys: the settings live in TOML now, and
    // the config-persistence test asserts these keys are gone after startup.
    void Promise.all(
      [
        "zeedle.music-directory",
        "zeedle.volume",
        "zeedle.play-mode",
        "zeedle.show-spectrum",
        "zeedle.language",
        "zeedle.light-theme",
      ].map((key) => Storage.removeItem(key)),
    ).catch((error) => console.error(error));
    Music.setVolume(config.volume);
    Music.setSpectrumEnabled(config.showSpectrum);
    await refreshSongs(config.songDir || Music.defaultDirectory());
  })().catch((error) => {
    loading.set(false);
    pageError.set(String(error));
  });
  win.show();
  Music.logFirstScreenReady(Math.max(0, Date.now() - startupStartedAt));

  // Progress is sampled only on save. Subscribing to it would reset the debounce every tick.
  const settings = computed<AppSettings>(() => ({
    ...config,
    songDir: directory(),
    currentSongPath: selectedPath(),
    playMode: mode(),
    sortKey: sortKey(),
    sortAscending: ascending(),
    lang: language() === "en" ? "" : language(),
    lightUi: light(),
    followSystemTheme: followSystem(),
    volume: volume(),
    showSpectrum: showSpectrum(),
    currentPage: page(),
    sidebarExpanded: expanded(),
    galleryViewportY: galleryViewportY(),
    closeToTray: closeToTray(),
    checkForUpdates: checkForUpdates(),
    lastUpdateCheck: lastUpdateCheck(),
    skippedUpdateVersion: skippedUpdateVersion(),
  }));

  function saveConfig() {
    const error = AppConfig.save({
      ...settings(),
      progress: loading() && !current() ? config.progress : position(),
    });
    if (error) console.error(`failed to save config: ${error}`);
  }

  let firstConfigEffectRun = true;
  effect(() => {
    settings();
    if (firstConfigEffectRun) {
      firstConfigEffectRun = false;
      return;
    }
    const timer = setTimeout(saveConfig, 250);
    return () => clearTimeout(timer);
  });
  cleanup(saveConfig);

  // A finished check persists its time on the Rust side; mirror it here so
  // the next settings save carries the new value instead of the startup one.
  effect(() => {
    const checkedAt = updates().lastChecked;
    if (checkedAt && checkedAt !== lastUpdateCheck()) lastUpdateCheck.set(checkedAt);
  });

  // The worker's position drives the lyric scroll, and its count of finished
  // tracks advances the playlist. Both read signals, so they run on their
  // changes and on nothing else.
  effect(() => {
    autoScrollLyrics(reportedPosition());
    const transport = status();
    if (completedTracks < 0) {
      completedTracks = transport.completed;
    } else if (transport.completed !== completedTracks) {
      completedTracks = transport.completed;
      playNext();
    }
  });

  const textColor = () => token("foreground");
  const secondaryColor = () => token("text-secondary");
  const mutedColor = () => token("text-tertiary");
  const accentColor = () => token("primary");
  const dangerColor = () => token("danger");
  const dangerSurfaceColor = () => token("danger-surface");
  const dangerTextColor = () => token("danger-text");
  const shadowColor = () => token("shadow");

  // The font family comes from the `Text` component, which sets it for every
  // text; repeating it here would only restate the same value.
  const textStyle = (
    size = 14,
    color = textColor(),
    weight: "400" | "500" | "600" | "700" = "400",
  ) => ({
    fontSize: size,
    color,
    fontWeight: weight,
  });

  const controlStyle = (size = 36, radius = 9) => ({
    width: size,
    height: size,
    borderRadius: radius,
  });

  function SideButton(props: { icon: LucideName; label: string; target: Page }) {
    const selected = () => page() === props.target;
    return (
      <View
        testID={`nav-${props.target}`}
        accessibilityLabel={props.label}
        focusable={false}
        onPress={() => navigateToPage(props.target)}
        class="relative mb-1.25 h-9.5 flex-row items-center justify-start rounded-lg pl-3.5 pr-2.5 hover:bg-hover active:opacity-70"
        classList={{ "bg-hover": selected(), "gap-2.5": expanded(), "gap-0": !expanded() }}
      >
        {selected() ? (
          <View
            class="pointer-events-none absolute left-0.75 top-2.75 h-4 w-0.75 rounded-sm"
            style={{ backgroundColor: accentColor() }}
          />
        ) : null}
        <View style={{ width: 20, height: 18, alignItems: "center", justifyContent: "center" }}>
          <LucideIcon
            name={props.icon}
            size={18}
            color={selected() ? accentColor() : secondaryColor()}
          />
        </View>
        {expanded() ? (
          <Text
            style={textStyle(
              14,
              selected() ? textColor() : secondaryColor(),
              selected() ? "600" : "400",
            )}
          >
            {props.label}
          </Text>
        ) : null}
      </View>
    );
  }

  type SongColumn = {
    field: SortField;
    label: TranslationKey;
    text: (song: SongInfo) => string;
    /** One-line ellipsis with full width (every column but Duration). */
    truncate?: boolean;
    /** Semibold while the song plays (Title only). */
    strong?: boolean;
  };

  const songColumns: SongColumn[] = [
    {
      field: "songName",
      label: "Title",
      text: (song) => song.songName,
      truncate: true,
      strong: true,
    },
    { field: "singer", label: "Artist", text: (song) => song.singer, truncate: true },
    { field: "durationSecs", label: "Duration", text: (song) => song.duration },
  ];

  function SongRows(props: { items: SongInfo[]; gallery?: boolean }) {
    return (
      <List
        each={loading() ? [] : props.items}
        keyExtractor={(song) => song.songPath}
        estimatedItemSize={30}
        fadingEdgeLength={12}
        contentOffset={props.gallery ? { x: 0, y: config.galleryViewportY } : undefined}
        onScroll={
          props.gallery ? (event) => galleryViewportY.set(Math.max(0, event.offset.y)) : undefined
        }
        class="flex-1 bg-page"
        contentStyle={{ paddingBottom: 0 }}
        empty={
          <View class="flex-1 min-h-55 items-center justify-center gap-2">
            <View class="size-9 items-center justify-center">
              <LucideIcon
                name={loading() ? "listMusic" : "search"}
                size={loading() ? pulse() : 24}
                color={mutedColor()}
              />
            </View>
            <Text style={textStyle(13, mutedColor())}>
              {loading() ? t("Reading your music library…") : t("No songs found in this folder")}
            </Text>
            {!loading() ? (
              <Text style={textStyle(12, mutedColor())}>
                {t("Choose a folder with MP3, FLAC, WAV or OGG files")}
              </Text>
            ) : null}
          </View>
        }
      >
        {(item) => {
          const isPlaying = () => current()?.songPath === item().songPath;
          const openActions = () => {
            const selected = item();
            void Menu.popup([
              {
                label: t("Edit metadata…"),
                onSelect: () => void beginEdit(selected),
              },
              { type: "separator" },
              { label: t("Delete song…"), onSelect: () => deleteTarget.set(selected) },
            ]);
          };
          return (
            <View
              testID={`song-row-${item().id}`}
              accessibilityLabel={item().songName}
              onPress={(event) => {
                if (event?.clickCount !== 2) return;
                playSong(item());
              }}
              onLongPress={openActions}
              onContextMenu={() => openActions()}
              class="h-7.5 flex-row items-center justify-between"
              classList={{ "bg-hover": isPlaying(), "hover:bg-song-hover": !isPlaying() }}
            >
              {songColumns.map((column) => (
                <View class="w-[33%] justify-center">
                  <Text
                    numberOfLines={column.truncate ? 1 : undefined}
                    style={{
                      ...textStyle(
                        14,
                        isPlaying() ? accentColor() : textColor(),
                        column.strong && isPlaying() ? "600" : "400",
                      ),
                      ...(column.truncate ? { width: "100%" } : {}),
                      marginLeft: "40%",
                    }}
                  >
                    {column.text(item())}
                  </Text>
                </View>
              ))}
            </View>
          );
        }}
      </List>
    );
  }

  function GalleryPage() {
    return (
      <View testID="screen-0" class="flex-1 min-h-0">
        <View class="h-7.5 flex-row items-center justify-between">
          {songColumns.map((column) => (
            <View
              disabled={loading()}
              disabledStyle={{ opacity: 0.55 }}
              onPress={() => {
                if (sortField() === column.field) ascending.set(!ascending());
                else {
                  sortField.set(column.field);
                  ascending.set(true);
                }
              }}
              class="w-[33%] h-full flex-row items-center gap-1.25 hover:bg-hover"
            >
              <Text style={{ ...textStyle(14, mutedColor()), marginLeft: "40%" }}>
                {t(column.label)}
              </Text>
              {sortField() === column.field ? (
                <LucideIcon
                  name={ascending() ? "arrowUp" : "arrowDown"}
                  size={12}
                  color={mutedColor()}
                />
              ) : null}
            </View>
          ))}
        </View>
        <SongRows items={displayedSongs()} gallery />
      </View>
    );
  }

  function SearchPage() {
    return (
      <View
        testID="screen-1"
        focusable={false}
        onPress={(event) => {
          if ((event?.position.y ?? 0) >= 40) {
            searchInputRef?.blur();
            contentPaneRef?.focus();
          }
        }}
        class="flex-1 min-h-0"
      >
        <View class="h-10 flex-row items-center px-3">
          <View class="ml-0.75 mr-0.5 h-6 flex-1 flex-row items-center rounded-[3px] border-b-2 border-primary">
            <Input
              autoCorrect={false}
              ref={searchInputRef}
              testID="song-search"
              value={query()}
              placeholder={t("Search songs or artists...")}
              onChange={({ value }) => query.set(value)}
              class="h-6 flex-1 bg-transparent px-1 text-[13px]"
              style={{ color: textColor(), fontFamily: appFontFamily }}
            />
            {query() ? (
              <View onPress={() => query.set("")} class="mr-1.5 p-0.75">
                <LucideIcon name="x" size={14} color={mutedColor()} />
              </View>
            ) : null}
          </View>
        </View>
        {searchResults().length ? (
          <View class="flex-1 min-h-0">
            <View class="h-6.5 justify-center px-3">
              <Text style={textStyle(12, mutedColor())}>
                {searchResults().length === 1
                  ? t("1 result found")
                  : t("{count} results found").replace("{count}", String(searchResults().length))}
              </Text>
            </View>
            <SongRows items={searchResults()} />
          </View>
        ) : (
          <View class="flex-1 items-center justify-center gap-2">
            <LucideIcon name="search" size={44} color={mutedColor()} />
            <Text style={textStyle(14, mutedColor())}>
              {!query().trim()
                ? t("Type to search your music")
                : loading()
                  ? t("Reading your music library…")
                  : t("{count} results found").replace("{count}", "0")}
            </Text>
          </View>
        )}
      </View>
    );
  }

  function LyricsPage() {
    const initialLyricIndex = () => Math.max(0, activeLyric() - 5);
    return (
      <View
        testID="screen-2"
        onPress={(event) => navigateOnDoubleClick(event, 0)}
        class="flex-1 min-h-0 flex-row"
      >
        <View
          testID="lyrics-artwork"
          class="items-center justify-center gap-1 px-4"
          style={{ width: lyrics().length ? "30%" : "100%" }}
        >
          <View
            class="overflow-hidden rounded-lg"
            style={{
              width: 188,
              height: 188,
              boxShadow: `0 0 8px ${shadowColor()}`,
            }}
          >
            <Image src={art()} class="size-full" style={{ objectFit: "contain" }} />
          </View>
          <View class="w-full">
            <View
              style={{
                width: "100%",
                height: 25,
                alignItems: "center",
                justifyContent: "flex-end",
              }}
            >
              <Text
                numberOfLines={1}
                style={{ ...textStyle(14, textColor()), width: "100%", textAlign: "center" }}
              >
                {`${t("Artist:")} ${current()?.singer ?? t("Unknown")}`}
              </Text>
            </View>
            <View
              style={{
                width: "100%",
                height: 25,
                alignItems: "center",
                justifyContent: "flex-end",
              }}
            >
              <Text
                numberOfLines={1}
                style={{ ...textStyle(14, textColor()), width: "100%", textAlign: "center" }}
              >
                {`${t("Title:")} ${current()?.songName ?? t("No song")}`}
              </Text>
            </View>
          </View>
        </View>
        {lyrics().length ? (
          <List
            testID="lyrics-list"
            ref={lyricListRef}
            each={lyrics()}
            keyExtractor={(line, index) => `${line.time}:${index}`}
            estimatedItemSize={40}
            fadingEdgeLength={12}
            initialScrollIndex={initialLyricIndex()}
            onScroll={(event) => observeLyricsScroll(event.offset.y)}
            onScrollDragStart={noteManualLyricsScroll}
            class="w-[70%] flex-1"
            contentClass="px-3 pt-1 pb-3"
          >
            {(line, index) => {
              const active = () => activeLyric() === index();
              return (
                <View
                  testID={active() ? "lyric-active" : `lyric-${index()}`}
                  onPress={() => seekTo(line().time)}
                  class="h-10 items-center justify-center rounded-[5px] hover:bg-song-hover"
                >
                  <Text
                    numberOfLines={1}
                    style={textStyle(
                      active() ? 20 : 17,
                      active() ? accentColor() : textColor(),
                      active() ? "600" : "400",
                    )}
                  >
                    {line().text}
                  </Text>
                </View>
              );
            }}
          </List>
        ) : null}
      </View>
    );
  }

  function SettingsPage() {
    const cardClass = "gap-2.5 rounded-lg border border-border bg-panel p-4";
    const changeFollowSystem = () => {
      const next = !followSystem();
      if (next) {
        followSystem.set(true);
        setColorScheme("system");
      } else {
        const currentScheme = colorScheme();
        followSystem.set(false);
        setColorScheme(currentScheme);
      }
    };
    const changeSpectrum = () => {
      const next = !showSpectrum();
      showSpectrum.set(next);
      Music.setSpectrumEnabled(next);
    };
    const checkbox = (checked: boolean, label: string, onPress: () => void) => (
      <NshCheckbox
        checked={checked}
        accessibilityLabel={label}
        onChange={onPress}
        class="items-center justify-center"
        indicatorClass="size-4.5 items-center justify-center rounded-sm border border-checkbox-border bg-transparent checked:border-primary checked:bg-primary"
        indicator={
          checked ? <LucideIcon name="check" size={15} color={token("primary-foreground")} /> : null
        }
      />
    );

    const checkRow = (checked: boolean, label: string, onToggle: () => void) => (
      <View class="flex-row items-center gap-2.5">
        {checkbox(checked, label, onToggle)}
        <Text onPress={onToggle} style={textStyle(14, textColor())}>
          {label}
        </Text>
      </View>
    );

    return (
      <View testID="screen-3" class="flex-1 min-h-0">
        <Scroll
          testID="settings-scroll"
          fadingEdgeLength={12}
          class="flex-1"
          contentClass="p-6 gap-5"
        >
          <View class={cardClass}>
            <Text style={textStyle(12, mutedColor(), "600")}>{t("Playback")}</Text>
            <View class="h-px bg-divider" />
            <View class="gap-1.5">
              <Text style={textStyle(13, secondaryColor())}>{t("Music directory")}</Text>
              <View class="flex-row items-center gap-2">
                <View class="h-8 min-w-0 flex-1 justify-center rounded border border-input-border bg-raised px-3">
                  <Text numberOfLines={1} style={textStyle(13, secondaryColor())}>
                    {directory()}
                  </Text>
                </View>
                <View
                  onPress={() => void chooseDirectory()}
                  class="h-8 flex-row items-center justify-center rounded border border-input-border bg-button px-3 transition-colors duration-120 ease-out hover:bg-hover active:bg-pressed motion-reduce:transition-none"
                >
                  <Text style={textStyle(14, textColor(), "500")}>{t("Browse…")}</Text>
                </View>
              </View>
            </View>
            {checkRow(showSpectrum(), t("Spectrum display"), changeSpectrum)}
          </View>
          <View class={cardClass}>
            <Text style={textStyle(12, mutedColor(), "600")}>{t("Window")}</Text>
            <View class="h-px bg-divider" />
            {checkRow(closeToTray(), t("Keep in system tray when closing"), () =>
              closeToTray.set(!closeToTray()),
            )}
          </View>
          <View class={cardClass}>
            <Text style={textStyle(12, mutedColor(), "600")}>{t("Appearance")}</Text>
            <View class="h-px bg-divider" />
            {checkRow(followSystem(), t("Follow system theme"), changeFollowSystem)}
            <View class="gap-1.5">
              <Text style={textStyle(13, secondaryColor())}>{t("Language")}</Text>
              <View class="flex-row gap-2">
                {[
                  { code: "en", label: languageName("en") },
                  { code: "zh", label: languageName("zh") },
                  { code: "es", label: languageName("es") },
                  { code: "fr", label: languageName("fr") },
                  { code: "de", label: languageName("de") },
                  { code: "ru", label: languageName("ru") },
                ].map((option) => {
                  return (
                    <View
                      testID={`language-${option.code}`}
                      onPress={() => {
                        language.set(option.code as Language);
                      }}
                      class="h-6.5 min-w-0 flex-1 items-center justify-center rounded border border-input-border bg-hover"
                      classList={{
                        "border-primary": language() === option.code,
                        "bg-primary": language() === option.code,
                      }}
                    >
                      <Text
                        numberOfLines={1}
                        classList={{
                          "text-primary-foreground": language() === option.code,
                          "text-foreground": language() !== option.code,
                        }}
                        style={{ fontSize: 14, fontFamily: appFontFamily }}
                      >
                        {option.label}
                      </Text>
                    </View>
                  );
                })}
              </View>
            </View>
          </View>
        </Scroll>
      </View>
    );
  }

  function AboutPage() {
    const aboutLink = (label: string, href: string, testID?: string) => (
      <View
        testID={testID}
        role="link"
        accessibilityLabel={label}
        onPress={() => void openExternalUrl(href)}
      >
        <Text style={{ ...textStyle(14, accentColor()), textDecorationLine: "underline" }}>
          {label}
        </Text>
      </View>
    );

    // State legend mirrors the Slint frontend's `update-state`: 0 idle,
    // 1 checking, 2 up to date, 3 available, 4 downloading, 5 downloaded,
    // 6 failed.
    const updateStatusText = () => {
      const status = updates();
      switch (status.state) {
        case 1:
          return t("Checking for updates...");
        case 2:
          return t("You're up to date.");
        case 3:
          return t("Version {} is available for download.").replace("{}", status.version);
        case 4:
          return t("Downloading update...");
        case 5:
          return t("Update downloaded and ready to install.");
        case 6:
          return t("Update check failed.");
        default:
          return t("Check for the latest version of Zeedle.");
      }
    };

    const updateAction = (label: string, primary: boolean, testID: string, onPress: () => void) => (
      <View
        testID={testID}
        accessibilityLabel={label}
        onPress={onPress}
        class={
          primary
            ? "h-8 w-[190px] items-center justify-center rounded bg-primary px-3"
            : "h-8 w-[190px] items-center justify-center rounded border border-input-border bg-button px-3"
        }
      >
        <Text style={textStyle(13, primary ? token("primary-foreground") : textColor(), "500")}>
          {label}
        </Text>
      </View>
    );

    return (
      <View testID="screen-4" class="flex-1 min-h-0">
        <Scroll class="flex-1" contentClass="items-center p-6">
          <View class="w-[440px] max-w-full items-center gap-2.5">
            <View class="w-full items-center gap-2.5 rounded-lg border border-border bg-panel p-4">
              <Image src={cover} style={{ width: 64, height: 64 }} />
              <Text style={textStyle(20, textColor(), "600")}>Zeedle NSH</Text>
              <Text style={textStyle(13, mutedColor())}>
                {`${t("Version:")} ${appInfo().version ?? ""}`}
              </Text>
              <Text
                numberOfLines={2}
                style={{ ...textStyle(13, secondaryColor()), textAlign: "center" }}
              >
                {t("Music at the speed of a blink, designed for pure simplicity")}
              </Text>
              <View
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  justifyContent: "center",
                  gap: 4,
                }}
              >
                <Text style={textStyle(14, textColor())}>{t("Built by")}</Text>
                {aboutLink("Rodio", "https://github.com/RustAudio/rodio")}
                <Text style={textStyle(14, textColor())}>{t("and")}</Text>
                {aboutLink("NSH", "https://nsh.dev", "about-nsh-link")}
              </View>
              <Text style={textStyle(13, secondaryColor())}>{`${t("Author:")} Jordan Haidee`}</Text>
              {aboutLink("Github", "https://github.com/Jordan-Haidee/Zeedle")}
            </View>
            {updatesSupported ? (
              <View class="mt-1.5 w-full gap-2.5 rounded-lg border border-border bg-panel p-4">
                <Text style={textStyle(12, mutedColor(), "600")}>{t("Updates")}</Text>
                <View class="h-px bg-divider" />
                <Text
                  numberOfLines={2}
                  style={{ ...textStyle(13, secondaryColor()), textAlign: "center" }}
                >
                  {updateStatusText()}
                </Text>
                {updates().state === 6 && updates().error ? (
                  <Text
                    numberOfLines={2}
                    style={{ ...textStyle(12, mutedColor()), textAlign: "center" }}
                  >
                    {updates().error}
                  </Text>
                ) : null}
                {updates().state === 4 ? (
                  <View class="gap-1.5">
                    <View
                      class="h-1.5 w-full justify-center rounded-full bg-track"
                      onLayout={(event) => updateTrackWidth.set(event.bounds.size.width)}
                    >
                      <View
                        class="h-1.5 rounded-full bg-primary"
                        style={{
                          width: (updates().progress / 100) * updateTrackWidth(),
                        }}
                      />
                    </View>
                    <Text style={{ ...textStyle(12, mutedColor()), textAlign: "center" }}>
                      {updates().progressText}
                    </Text>
                  </View>
                ) : null}
                <View class="flex-row flex-wrap items-center justify-center gap-2">
                  {updates().state === 3
                    ? updateAction(t("Download update"), true, "update-download", () =>
                        AppConfig.downloadUpdate(),
                      )
                    : null}
                  {updates().state === 3
                    ? updateAction(
                        t("Release notes"),
                        false,
                        "update-release-notes",
                        () => void openExternalUrl(updates().url),
                      )
                    : null}
                  {updates().state === 5
                    ? updateAction(t("Install update"), true, "update-install", installUpdate)
                    : null}
                </View>
                <View class="flex-row flex-wrap items-center justify-center gap-2">
                  {updates().state !== 1 && updates().state !== 4
                    ? updateAction(t("Check for updates"), false, "update-check", () =>
                        AppConfig.checkForUpdatesNow(),
                      )
                    : null}
                  {updates().state === 3
                    ? updateAction(t("Skip this version"), false, "update-skip", skipUpdateVersion)
                    : null}
                </View>
                <View class="flex-row items-center justify-center gap-2.5">
                  <Switch
                    checked={checkForUpdates()}
                    accessibilityLabel={t("Automatically check for updates")}
                    trackClass="h-5 w-9 rounded-full bg-track checked:bg-primary"
                    thumbClass="size-4 translate-x-0.5 rounded-full bg-primary-foreground transition-transform duration-150 checked:translate-x-4"
                    onChange={({ checked }) => setCheckForUpdates(checked)}
                  />
                  <Text
                    onPress={() => setCheckForUpdates(!checkForUpdates())}
                    style={textStyle(13, secondaryColor())}
                  >
                    {t("Automatically check for updates")}
                  </Text>
                </View>
              </View>
            ) : null}
          </View>
        </Scroll>
      </View>
    );
  }

  function PlayerPanel() {
    return (
      <View class="h-18 min-h-18 bg-page">
        <View
          testID="progress-seek"
          hitSlop={{ top: 8, bottom: 8 }}
          onPress={(event) => seekTo(progressAtX(event?.position.x ?? 0))}
          onLayout={(event) => trackWidth.set(event.bounds.size.width)}
          class="mx-2.5 h-1 justify-center bg-track"
        >
          <ProgressSlider
            position={position}
            duration={duration}
            label={t("Playback progress")}
            onChange={(next) => dragPosition.set(next)}
            onChangeEnd={(next) => seekTo(next)}
          />
        </View>
        <View class="h-17 flex-row items-center">
          <View
            testID="player-song-info"
            class="w-[35%] flex-row items-center gap-0.75"
            onPress={(event) => navigateOnDoubleClick(event, 2)}
          >
            <View class="w-[20%] items-start justify-center pl-2.5">
              <View class="size-10 overflow-hidden rounded">
                <Image src={art()} class="size-10" />
              </View>
            </View>
            <View class="w-[80%]">
              <Text
                numberOfLines={1}
                style={{ ...textStyle(14, textColor()), textAlign: "center" }}
              >
                {current()
                  ? `${current()!.songName} - ${current()!.singer}`
                  : t("No song selected")}
              </Text>
            </View>
          </View>
          <View class="w-[6%] flex-row items-center justify-center">
            <View
              testID="control-repeat"
              accessibilityLabel={t("Repeat current track")}
              accessibilityState={{ selected: mode() !== "random" }}
              onPress={() => mode.set(mode() === "inOrder" ? "recursive" : "inOrder")}
              class="items-center justify-center"
              style={controlStyle(20)}
            >
              <LucideIcon
                name={mode() === "recursive" ? "repeat2" : "repeat"}
                size={18}
                color={mode() !== "random" ? accentColor() : secondaryColor()}
              />
            </View>
          </View>
          <View class="w-[6%] flex-row items-center justify-center">
            <PlayerTransportButton
              testID="control-previous"
              label={t("Previous track")}
              name="skipBack"
              color={secondaryColor()}
              onPress={playPrevious}
              radius={8}
            />
          </View>
          <View class="w-[6%] flex-row items-center justify-center">
            <PlayerTransportButton
              testID="control-play-pause"
              label={paused() ? t("Play") : t("Pause")}
              name={paused() ? "play" : "pause"}
              color={accentColor()}
              onPress={togglePlay}
            />
          </View>
          <View class="w-[6%] flex-row items-center justify-center">
            <PlayerTransportButton
              testID="control-next"
              label={t("Next track")}
              name="skipForward"
              color={secondaryColor()}
              onPress={playNext}
              radius={8}
            />
          </View>
          <View
            style={{
              width: "6%",
              flexDirection: "row",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            <View
              testID="control-shuffle"
              accessibilityLabel={t("Shuffle")}
              accessibilityState={{ selected: mode() === "random" }}
              onPress={() => mode.set("random")}
              class="items-center justify-center"
              style={controlStyle(20)}
            >
              <LucideIcon
                name="shuffle"
                size={18}
                color={mode() === "random" ? accentColor() : secondaryColor()}
              />
            </View>
          </View>
          <View
            testID="player-time"
            class="w-[25%] items-center justify-center"
            onPress={(event) => navigateOnDoubleClick(event, 2)}
          >
            <Text style={textStyle(14, textColor())}>
              {timeLabel(position())} / {timeLabel(duration())}
            </Text>
          </View>
          <View class="w-[10%] items-center justify-center">
            <VolumeControl
              volume={volume}
              volumeLabel={t("Volume")}
              onVolumeChange={(next) => {
                volume.set(next);
                Music.setVolume(next);
              }}
            />
          </View>
        </View>
      </View>
    );
  }

  // The field's own signal, read in the Input's `value` binding: a write to
  // any other signal no longer resets what is being typed (NSH 0.12 rule for
  // a controlled Input), and the edit is stored in the same handler.
  const editField = (label: string, testID: string, field: Signal<string>, flexible = false) => (
    <View style={flexible ? { flex: 1, gap: 4 } : { gap: 4 }}>
      <Text style={textStyle(14, secondaryColor())}>{label}</Text>
      <Input
        autoCorrect={false}
        testID={testID}
        value={field()}
        onChange={({ value: next }) => field.set(next)}
        class="h-8 rounded border border-border bg-raised px-2.5 text-sm text-foreground"
      />
    </View>
  );

  const attachmentPanel = (props: {
    title: string;
    className: string;
    preview: JSX.Element;
    actionLabel: string;
    hint: string;
    onPress: () => void;
  }) => (
    <View class={props.className}>
      <Text style={textStyle(14, textColor(), "600")}>{props.title}</Text>
      {props.preview}
      <View onPress={props.onPress} class="h-8 items-center justify-center rounded bg-raised">
        <Text style={textStyle(13, textColor())}>{props.actionLabel}</Text>
      </View>
      <Text style={textStyle(11, mutedColor())}>{props.hint}</Text>
    </View>
  );

  return (
    <View class="min-h-125 min-w-212.5 flex-1 flex-col overflow-hidden border border-border bg-page">
      <TitleBar class="bg-panel">
        <View class="h-10 flex-1 flex-row items-center pl-2.5">
          <View class="mr-1.5 size-4.5 overflow-hidden rounded">
            <Image src={cover} class="size-4.5" />
          </View>
          <Text style={textStyle(13, textColor(), "600")}>Zeedle NSH</Text>
          <View class="flex-1" />
          <View
            testID="theme-toggle"
            accessibilityLabel={t("Toggle theme")}
            disabled={followSystem()}
            disabledStyle={{ opacity: 0.4 }}
            class="h-10 w-10.5 items-center justify-center hover:bg-hover"
            onPress={() => {
              if (followSystem()) return;
              const next = !light();
              setColorScheme(next ? "light" : "dark");
            }}
          >
            <LucideIcon name={light() ? "sun" : "moon"} size={18} color={secondaryColor()} />
          </View>
          {win.titleBar().right === 0 ? (
            <View style={{ flexDirection: "row", alignItems: "center" }}>
              <View class="h-4 w-px bg-divider" />
              <View
                onPress={() => win.minimize()}
                class="h-10 w-10.5 items-center justify-center hover:bg-hover"
              >
                <LucideIcon name="minus" size={18} color={secondaryColor()} />
              </View>
              <View
                onPress={() =>
                  win.setMode(win.state()?.mode === "maximized" ? "normal" : "maximized")
                }
                class="h-10 w-10.5 items-center justify-center hover:bg-hover"
              >
                <LucideIcon name="square" size={12} color={secondaryColor()} />
              </View>
              <View
                testID="window-close"
                accessibilityLabel={t("Hide window")}
                onPress={handleWindowClose}
                class="h-10 w-10.5 items-center justify-center"
                hoverStyle={{ backgroundColor: "#e81123" }}
              >
                <LucideIcon name="x" size={14} color={secondaryColor()} />
              </View>
            </View>
          ) : null}
        </View>
      </TitleBar>

      <View style={{ flex: 1, minHeight: 0, flexDirection: "row" }}>
        <View class="bg-panel px-1.5 pt-2.25 pb-2.5" style={{ width: expanded() ? 200 : 54 }}>
          <View
            testID="sidebar-toggle"
            focusable={false}
            onPress={() => {
              LayoutAnimation.configureNext({
                duration: 200,
                update: { type: "easeOut" },
                create: { type: "easeOut", property: "opacity", duration: 120 },
                delete: { type: "easeOut", property: "opacity", duration: 120 },
              });
              expanded.set(!expanded());
            }}
            class="mb-2.5 h-9 flex-row items-center justify-start gap-2.5 rounded-lg pl-3.5 pr-2.5 hover:bg-hover"
          >
            <View class="h-4.5 w-5 items-center justify-center">
              <LucideIcon
                name={expanded() ? "panelLeftClose" : "panelLeftOpen"}
                size={18}
                color={secondaryColor()}
              />
            </View>
          </View>
          <View class="h-1.25" />
          <SideButton icon="listMusic" label={t("Gallery")} target={0} />
          <SideButton icon="search" label={t("Search")} target={1} />
          <SideButton icon="captions" label={t("Lyrics")} target={2} />
          <View class="flex-1" />
          <View class="mx-px mb-2 h-px bg-border" />
          <SideButton icon="settings" label={t("Settings")} target={3} />
          <SideButton icon="circleHelp" label={t("About")} target={4} />
        </View>

        <View
          ref={contentPaneRef}
          focusable
          accessibilityLabel={t("Main content")}
          class="relative flex-1 min-h-0 min-w-0 flex-col bg-panel"
        >
          <View class="flex-1 min-h-0 overflow-hidden bg-page" style={contentCornerStyle}>
            {page() === 0 ? <GalleryPage /> : null}
            {page() === 1 ? <SearchPage /> : null}
            {page() === 2 ? <LyricsPage /> : null}
            {page() === 3 ? <SettingsPage /> : null}
            {page() === 4 ? <AboutPage /> : null}
          </View>
          {page() === 0 ? <PlayerPanel /> : null}
          {showSpectrum() ? (
            <View class="pointer-events-none absolute bottom-0 left-0 right-0 z-5 h-15 items-center justify-end">
              <View class="h-15 w-1/2 flex-row items-end opacity-30">
                {spectrumBars().map((bar) => (
                  <View
                    class="flex-1 rounded-[1px] bg-primary"
                    style={{ height: Math.max(0, Math.min(1, bar)) * 60 }}
                  />
                ))}
              </View>
            </View>
          ) : null}
        </View>
      </View>

      {playerError() ? (
        <View
          onPress={() => {
            pageError.set("");
            Music.clearError();
          }}
          style={{
            position: "absolute",
            right: 15,
            bottom: page() === 0 ? 82 : 12,
            width: "80%",
            maxWidth: 334,
            paddingHorizontal: 12,
            paddingVertical: 9,
            flexDirection: "row",
            alignItems: "center",
            gap: 8,
            backgroundColor: dangerSurfaceColor(),
            borderRadius: 7,
            borderWidth: 1,
            borderColor: dangerColor(),
          }}
        >
          <LucideIcon name="circleAlert" size={16} color={dangerColor()} />
          <Text
            numberOfLines={2}
            style={{ ...textStyle(11, dangerTextColor()), flex: 1, minWidth: 0 }}
          >
            {playerError()}
          </Text>
        </View>
      ) : null}

      {editingSong() ? (
        <View class="absolute inset-0 z-20 items-center justify-center p-2.5">
          <View class="h-112.5 w-130 max-h-[96%] max-w-[96%] gap-[7.5px] rounded-lg border border-border bg-page px-4 pt-3.5 pb-4">
            <Text style={textStyle(18, textColor(), "600")}>{t("Edit song metadata")}</Text>
            {editField(t("Song title"), "edit-title", editTitle)}
            <View style={{ flexDirection: "row", gap: 12 }}>
              {editField(t("Artist"), "edit-artist", editArtist, true)}
              {editField(t("Album"), "edit-album", editAlbum, true)}
            </View>
            <View
              style={{ height: 200, minHeight: 200, marginTop: -1, flexDirection: "row", gap: 10 }}
            >
              {attachmentPanel({
                title: t("Album cover"),
                className:
                  "min-w-0 flex-1 gap-1.5 rounded-lg border border-border bg-panel pt-2 pb-2.5 pl-2 pr-2.5",
                preview: (
                  <View class="-mt-px min-h-0 flex-row items-start">
                    <Image src={editCoverPreview()} class="size-25" />
                  </View>
                ),
                actionLabel: t("Select cover image"),
                hint: editCoverPath()
                  ? (editCoverPath().split(/[\\/]/).pop() ?? "")
                  : t("Existing cover will be kept"),
                onPress: () => void chooseAttachment("cover"),
              })}
              {attachmentPanel({
                title: t("Lyrics"),
                className:
                  "min-w-0 flex-1 gap-1.5 rounded-lg border border-border bg-panel px-2.5 pt-2 pb-2.5",
                preview: (
                  <Scroll fadingEdgeLength={12} class="-mt-px h-25 min-h-25 rounded bg-raised p-2">
                    {(editLyricsPreview() || t("No embedded lyrics")).split(/\r?\n/).map((line) => (
                      <Text
                        numberOfLines={1}
                        style={{ ...textStyle(11, textColor()), lineHeight: 13 }}
                      >
                        {line}
                      </Text>
                    ))}
                  </Scroll>
                ),
                actionLabel: t("Select LRC file"),
                hint: editLyricsPath()
                  ? (editLyricsPath().split(/[\\/]/).pop() ?? "")
                  : t("Existing lyrics will be kept"),
                onPress: () => void chooseAttachment("lyrics"),
              })}
            </View>
            {editError() ? <Text style={textStyle(11, dangerColor())}>{editError()}</Text> : null}
            <View class="flex-1" />
            <View class="h-px bg-divider" />
            <View class="flex-row justify-end gap-2">
              <View
                testID="edit-cancel"
                onPress={() => editingSong.set(null)}
                class="h-8 w-17 items-center justify-center rounded bg-raised"
              >
                <Text style={textStyle(13, textColor())}>{t("Cancel")}</Text>
              </View>
              <View
                onPress={() => void saveEdit()}
                class="h-8 w-13.75 items-center justify-center rounded bg-button"
                style={{ opacity: editSaving() ? 0.65 : 1 }}
              >
                <Text style={textStyle(13, textColor(), "500")}>
                  {editSaving() ? t("Saving…") : t("Save")}
                </Text>
              </View>
            </View>
          </View>
        </View>
      ) : null}

      {deleteTarget() ? (
        <View class="absolute inset-0 z-21 items-center justify-center p-5">
          <View class="w-92.5 max-w-full gap-2.75 rounded-lg border border-border bg-page p-5">
            <Text style={textStyle(17, textColor(), "600")}>{t("Delete this song?")}</Text>
            <Text style={textStyle(13, textColor(), "500")}>{deleteTarget()?.songName}</Text>
            <Text numberOfLines={2} style={textStyle(11, secondaryColor())}>
              {t("The audio file will be removed from your device.")}
            </Text>
            <View
              style={{ flexDirection: "row", justifyContent: "flex-end", gap: 8, marginTop: 5 }}
            >
              <View
                testID="delete-cancel"
                onPress={() => deleteTarget.set(null)}
                class="rounded bg-raised px-3.25 py-2"
              >
                <Text style={textStyle(12, secondaryColor(), "500")}>{t("Cancel")}</Text>
              </View>
              <View onPress={() => void confirmDelete()} class="rounded bg-danger px-3.5 py-2">
                <Text style={textStyle(12, token("destructive-foreground"), "600")}>
                  {t("Delete song")}
                </Text>
              </View>
            </View>
          </View>
        </View>
      ) : null}
    </View>
  );
}

export function App() {
  return (
    <Window
      id="main"
      title="Zeedle NSH"
      titleBar={{ style: "hidden", height: 40 }}
      minSize={{ width: 850, height: 500 }}
      maxSize={null}
      closeOnPress={false}
      smoothWheel
    >
      {AppWindow}
    </Window>
  );
}
