use std::{
    cell::Cell,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicI32, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use slint::{Model, ToSharedString, winit_030::WinitWindowAccessor};
use zeedle_core::{
    audio,
    spectrum::{SPECTRUM_INTERVAL, default_spectrum},
};

mod slint_types;
use slint_types::*;
mod config;
use config::Config;
fn is_system_light() -> bool {
    matches!(dark_light::detect(), Ok(dark_light::Mode::Light))
}

#[cfg(test)]
mod headless;
mod utils;

/// Message in channel: ui --> backend
/// Note: messages in the opposite direction (backend --> ui) are sent via slint::invoke_from_event_loop
enum PlayerCommand {
    Play(SongInfo, TriggerSource), // 从头播放某个音频文件
    Pause,                         // 暂停/继续播放
    ChangeProgress(f32),           // 拖拽进度条
    PlayNext,                      // 播放下一首
    PlayPrev,                      // 播放上一首
    SwitchMode(PlayMode),          // 切换播放模式
    RefreshSongList(PathBuf),      // 刷新歌曲列表
    SortSongList(SortKey, bool),   // 刷新歌曲列表
    LoadSongEditMetadata(SongInfo),
    UpdateSongMetadata(PathBuf, String, String, String, Option<PathBuf>, Option<PathBuf>),
    DeleteSong(PathBuf),
    SetLang(String),       // 设置语言
    ChangeVolume(f32),     // 改变音量
    SetShowSpectrum(bool), // 设置是否显示频谱
}

fn apply_language(ui: &MainWindow, lang: &str) {
    let requested = match lang {
        "zh" | "zh-CN" => "zh_CN",
        "en" => "",
        other => other,
    };
    let selected = if let Err(error) = slint::select_bundled_translation(requested) {
        log::warn!("Could not load language {lang:?}: {error}. Falling back to English.");
        if let Err(error) = slint::select_bundled_translation("") {
            log::warn!("Could not select the source language: {error}");
        }
        ""
    } else {
        requested
    };
    ui.global::<DisplayGlobal>().set_lang(selected.into());
}

/// Apply config values that don't depend on a current song.
/// Used for both empty-list startup and normal startup.
fn apply_config_to_ui(ui: &MainWindow, cfg: &Config) {
    // Restore active sidebar page and its expanded state
    ui.set_current_page(cfg.current_page.clamp(0, 4));
    ui.set_sidebar_expanded(cfg.sidebar_expanded);

    let display = ui.global::<DisplayGlobal>();
    display.set_sort_key(cfg.sort_key);
    display.set_sort_ascending(cfg.sort_ascending);
    display.set_last_sort_key(cfg.sort_key);
    apply_language(ui, &cfg.lang);
    display.set_song_dir(cfg.song_dir.to_str().expect("failed to convert Path to String").into());
    display.set_about_info(utils::get_about_info());
    display.set_follow_system_theme(cfg.follow_system_theme);
    display.set_close_to_tray(cfg.close_to_tray);
    display.set_check_for_updates(cfg.check_for_updates);
    display.set_update_supported(cfg!(windows));
    display.set_update_last_checked(i32::try_from(cfg.last_update_check).unwrap_or(i32::MAX));
    display.set_skipped_update_version(cfg.skipped_update_version.as_str().into());
    display.set_app_version(env!("CARGO_PKG_VERSION").into());
    display.set_app_description(utils::get_about_description().into());

    let playback = ui.global::<PlaybackGlobal>();
    playback.set_paused(true);
    playback.set_play_mode(cfg.play_mode);
    playback.set_volume(cfg.volume);
    playback.set_show_spectrum(cfg.show_spectrum);

    if cfg.follow_system_theme {
        let is_light = is_system_light();
        ui.invoke_set_light_theme(is_light);
        log::info!(
            "system theme detected: {}",
            if is_light {
                "light"
            } else {
                "dark"
            }
        );
    } else {
        ui.invoke_set_light_theme(cfg.light_ui);
    }
}

/// Clear song-dependent fields only. Keeps user settings (volume, lang,
/// play_mode, show_spectrum, song_dir, theme) intact.
fn clear_song_state(ui: &MainWindow) {
    let playback = ui.global::<PlaybackGlobal>();
    playback.set_progress(0.0);
    playback.set_duration(0.0);
    playback.set_spectrum(default_spectrum().as_slice().into());
    playback.set_paused(true);
    playback.set_dragging(false);
    playback.set_user_listening(false);

    let display = ui.global::<DisplayGlobal>();
    display.set_album_image(
        slint::Image::load_from_svg_data(zeedle_assets::COVER_SVG)
            .expect("failed to load default image"),
    );
    display.set_current_song(SongInfo {
        id: -1,
        song_path: "".into(),
        song_name: "No song".into(),
        singer: "unknown".into(),
        duration: "00:00".into(),
        duration_secs: 0.,
    });
    display.set_lyrics(Vec::new().as_slice().into());
    display.set_lyric_viewport_y(0.);
    display.set_song_list(Vec::new().as_slice().into());
    display.set_play_history(Vec::<SongInfo>::new().as_slice().into());
    display.set_history_index(0);
}

fn rgba_to_slint_image(rgba: &[u8], width: u32, height: u32) -> slint::Image {
    let mut buffer = slint::SharedPixelBuffer::new(width, height);
    buffer.make_mut_bytes().copy_from_slice(rgba);
    slint::Image::from_rgba8(buffer)
}

fn publish_library(ui: &MainWindow, songs: &[SongInfo]) {
    log::info!("applying library scan: {} songs", songs.len());
    let display = ui.global::<DisplayGlobal>();
    let results = utils::search_songs(display.get_search_query().as_str(), songs);
    display.set_search_results(results.as_slice().into());
    display.set_song_list(songs.into());
    display.set_loading(false);
}

fn load_initial_library(cfg: &Config, ui_weak: slint::Weak<MainWindow>) {
    let songs = utils::read_song_list(&cfg.song_dir, cfg.sort_key, cfg.sort_ascending);
    let saved = cfg.current_song_path.as_deref().and_then(|path| {
        songs.iter().position(|song| std::path::Path::new(song.song_path.as_str()) == path)
    });
    let progress = saved.map_or(0., |_| cfg.progress);
    let viewport = cfg.gallery_viewport_y;
    let directory = cfg.song_dir.clone();
    let selection = songs.get(saved.unwrap_or(0)).map(|song| {
        (
            song.clone(),
            utils::read_album_cover(&song.song_path),
            utils::read_lyrics(&song.song_path),
        )
    });
    let _ = slint::invoke_from_event_loop(move || {
        let Some(ui) = ui_weak.upgrade() else {
            return;
        };
        let display = ui.global::<DisplayGlobal>();
        if std::path::Path::new(display.get_song_dir().as_str()) != directory {
            return;
        }
        publish_library(&ui, &songs);
        let Some((cur_song_info, cover, lyrics)) = selection else {
            return;
        };
        display.set_gallery_viewport_y(viewport);
        let playback = ui.global::<PlaybackGlobal>();
        playback.set_progress(progress);
        playback.set_duration(cur_song_info.duration_secs);
        display.set_current_song(cur_song_info.clone());
        let cover = match cover {
            Some((buffer, width, height)) => {
                let mut pixel_buffer = slint::SharedPixelBuffer::new(width, height);
                let pixel_buffer_data = pixel_buffer.make_mut_bytes();
                pixel_buffer_data.copy_from_slice(&buffer);
                slint::Image::from_rgba8(pixel_buffer)
            }
            None => utils::get_default_album_cover(),
        };
        display.set_album_image(cover);
        display.set_lyrics(lyrics.as_slice().into());
        playback.set_spectrum(default_spectrum().as_slice().into());
        // The restored track is a paused preview, not a user selection:
        // like every frontend it is not recorded into the history.
        audio::play(cur_song_info.song_path.to_string(), false);
        audio::seek(progress);
    });
}

/// The shared core selection mirrored in the UI history model: entries
/// are kept as `SongInfo` rows, the depth counts rows after the current
/// one, which is exactly the core cursor seen from the end.
fn selection_from_model(
    display: &DisplayGlobal,
) -> zeedle_core::playback::PlaybackSelection<String> {
    let history = display.get_play_history();
    let depth = display.get_history_index().max(0) as usize;
    let entries: Vec<String> = history.iter().map(|song| song.song_path.to_string()).collect();
    let cursor = entries.len().saturating_sub(depth);
    zeedle_core::playback::PlaybackSelection::from_parts(entries, cursor)
}

/// Write a core selection back into the history model, resolving each
/// path to its `SongInfo` row (previous entries, the queue, or `extra`).
fn store_selection(
    display: &DisplayGlobal,
    selection: &zeedle_core::playback::PlaybackSelection<String>,
    extra: &[SongInfo],
) {
    let previous: Vec<SongInfo> = display.get_play_history().iter().collect();
    let queue: Vec<SongInfo> = display.get_song_list().iter().collect();
    let (paths, cursor) = selection.parts();
    let entries: Vec<SongInfo> = paths
        .iter()
        .filter_map(|path| {
            previous
                .iter()
                .chain(queue.iter())
                .chain(extra)
                .find(|song| &song.song_path.to_string() == path)
                .cloned()
        })
        .collect();
    let depth = entries.len().saturating_sub(cursor);
    display.set_play_history(entries.as_slice().into());
    display.set_history_index(depth as i32);
}

fn step_track(ui: &MainWindow, forward: bool) {
    use zeedle_core::config::PlayMode as Mode;

    let display = ui.global::<DisplayGlobal>();
    let queue = display.get_song_list();
    let paths: Vec<String> = queue.iter().map(|song| song.song_path.to_string()).collect();
    let current = display.get_current_song().song_path.to_string();
    let mode = match ui.global::<PlaybackGlobal>().get_play_mode() {
        PlayMode::InOrder => Mode::InOrder,
        PlayMode::Random => Mode::Random,
        PlayMode::Recursive => Mode::Recursive,
    };
    let mut selection = selection_from_model(&display);
    if let Some(position) = selection.step(&paths, Some(&current), mode, forward)
        && let Some(song) = queue.row_data(position)
    {
        store_selection(&display, &selection, std::slice::from_ref(&song));
        // Publish the new current song synchronously so a rapid second
        // step builds on it, not on the still-loading previous one.
        display.set_current_song(song.clone());
        ui.invoke_play(song, TriggerSource::Next);
    }
}

fn start_player_backend_thread(
    cfg: Config,
    rx: mpsc::Receiver<PlayerCommand>,
    ui_weak: slint::Weak<MainWindow>,
) {
    thread::spawn(move || {
        log::info!("player thread running...");
        load_initial_library(&cfg, ui_weak.clone());
        while let Ok(cmd) = rx.recv() {
            match cmd {
                PlayerCommand::Play(song_info, _trigger) => {
                    let Some(dura) = audio::load_blocking(song_info.song_path.to_string()) else {
                        continue;
                    };
                    let lyrics = utils::read_lyrics(&song_info.song_path);
                    log::info!("start playing: <{}>", song_info.song_name);
                    let cover = utils::read_album_cover(&song_info.song_path);
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            let display = ui.global::<DisplayGlobal>();
                            // History was already updated on the UI thread
                            // when the play was requested (see on_play and
                            // step_track), as in every other frontend.
                            display.set_current_song(song_info.clone());
                            display.set_lyrics(lyrics.as_slice().into());
                            display.set_lyric_viewport_y(0.);

                            let playback = ui.global::<PlaybackGlobal>();
                            playback.set_paused(false);
                            playback.set_progress(0.0);
                            playback.set_duration(dura);
                            playback.set_user_listening(true);

                            let cover = match cover {
                                Some((buffer, width, height)) => {
                                    let mut pixel_buffer =
                                        slint::SharedPixelBuffer::new(width, height);
                                    let pixel_buffer_data = pixel_buffer.make_mut_bytes();
                                    pixel_buffer_data.copy_from_slice(&buffer);
                                    slint::Image::from_rgba8(pixel_buffer)
                                }
                                None => utils::get_default_album_cover(),
                            };
                            display.set_album_image(cover);

                            log::debug!(
                                "{:?} / {}",
                                display.get_play_history().iter().map(|x| x.id).collect::<Vec<_>>(),
                                display.get_history_index()
                            );
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::Pause => {
                    let player_guard = audio::snapshot();
                    let ui_weak = ui_weak.clone();
                    if player_guard.duration == 0.0
                        || player_guard.position >= player_guard.duration
                    {
                        log::info!("Queue is empty, playing the first song in the list");
                        slint::invoke_from_event_loop(move || {
                            if let Some(ui) = ui_weak.upgrade() {
                                let display = ui.global::<DisplayGlobal>();
                                if let Some(song) = display.get_song_list().iter().next() {
                                    ui.invoke_play(song.clone(), TriggerSource::ClickItem);
                                    ui.global::<PlaybackGlobal>().set_paused(false);
                                } else {
                                    log::warn!("song list is empty, can't play");
                                }
                            }
                        })
                        .unwrap();
                    } else {
                        let paused = audio::set_paused(!player_guard.paused);
                        slint::invoke_from_event_loop(move || {
                            if let Some(ui) = ui_weak.upgrade() {
                                let playback = ui.global::<PlaybackGlobal>();
                                playback.set_paused(paused);
                                playback.set_user_listening(true);
                            }
                        })
                        .unwrap();
                        log::info!("pause/play toggled");
                    }
                }
                PlayerCommand::ChangeProgress(new_progress) => {
                    audio::seek(new_progress);
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            ui.global::<PlaybackGlobal>().set_progress(new_progress);
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::PlayNext | PlayerCommand::PlayPrev => {
                    let forward = matches!(cmd, PlayerCommand::PlayNext);
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            step_track(&ui, forward);
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::SwitchMode(m) => {
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            ui.global::<PlaybackGlobal>().set_play_mode(m);
                            log::info!("play mode switched to <{m:?}>");
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::RefreshSongList(path) => {
                    let new_list = utils::read_song_list(&path, SortKey::BySongName, true);
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            let display = ui.global::<DisplayGlobal>();
                            if std::path::Path::new(display.get_song_dir().as_str()) != path {
                                return;
                            }
                            publish_library(&ui, &new_list);
                            // A rescanned library starts the selection over.
                            display.set_play_history(Vec::<SongInfo>::new().as_slice().into());
                            display.set_history_index(0);
                            display.set_sort_key(SortKey::BySongName);
                            display.set_sort_ascending(true);
                            if let Some(first_song) = new_list.first() {
                                ui.invoke_play(first_song.clone(), TriggerSource::ClickItem);
                            } else {
                                audio::stop();
                                clear_song_state(&ui);
                                log::warn!("song list is empty, cleared song state");
                            }
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::LoadSongEditMetadata(song) => {
                    let result = utils::read_song_edit_metadata(&song.song_path);
                    let ui_weak = ui_weak.clone();
                    match result {
                        Ok(metadata) => {
                            slint::invoke_from_event_loop(move || {
                                if let Some(ui) = ui_weak.upgrade() {
                                    let has_cover = metadata.cover.is_some();
                                    let cover = metadata.cover.map_or_else(
                                        utils::get_default_album_cover,
                                        |cover| {
                                            rgba_to_slint_image(
                                                &cover.rgba,
                                                cover.width,
                                                cover.height,
                                            )
                                        },
                                    );
                                    ui.set_editing_song(song);
                                    ui.set_edit_album(metadata.album.into());
                                    ui.set_edit_cover_preview(cover);
                                    ui.set_edit_has_cover(has_cover);
                                    ui.set_edit_cover_path("".into());
                                    ui.set_edit_cover_name("".into());
                                    ui.set_edit_lyrics_preview(metadata.lyrics.as_str().into());
                                    ui.set_edit_has_lyrics(!metadata.lyrics.trim().is_empty());
                                    ui.set_edit_lyrics_path("".into());
                                    ui.set_edit_lyrics_name("".into());
                                    ui.set_edit_popup_saving(false);
                                    ui.set_edit_popup_error("".into());
                                    ui.set_edit_popup_invalid_input(false);
                                    ui.set_edit_popup_song_missing(false);
                                    ui.invoke_show_song_edit_popup();
                                }
                            })
                            .unwrap();
                        }
                        Err(error) => {
                            let message = error.to_string();
                            slint::invoke_from_event_loop(move || {
                                if let Some(ui) = ui_weak.upgrade() {
                                    ui.set_operation_error_message(message.into());
                                    ui.invoke_show_operation_error();
                                }
                            })
                            .unwrap();
                        }
                    }
                }
                PlayerCommand::UpdateSongMetadata(path, title, artist, album, cover, lyrics) => {
                    let result = utils::write_song_metadata(
                        &path,
                        &title,
                        &artist,
                        &album,
                        cover.as_deref(),
                        lyrics.as_deref(),
                    )
                    .and_then(|()| {
                        let song = utils::read_meta_info(&path)?;
                        let metadata = utils::read_song_edit_metadata(&path)?;
                        Ok((song, metadata))
                    });
                    let ui_weak = ui_weak.clone();
                    match result {
                        Ok((song, metadata)) => {
                            slint::invoke_from_event_loop(move || {
                                if let Some(ui) = ui_weak.upgrade() {
                                    let display = ui.global::<DisplayGlobal>();
                                    let path = song.song_path.clone();
                                    let mut songs: Vec<_> =
                                        display.get_song_list().iter().collect();
                                    let Some(existing) =
                                        songs.iter_mut().find(|item| item.song_path == path)
                                    else {
                                        ui.set_edit_popup_saving(false);
                                        ui.set_edit_popup_song_missing(true);
                                        return;
                                    };
                                    let mut updated_song = song;
                                    updated_song.id = existing.id;
                                    *existing = updated_song.clone();
                                    utils::sort_song_infos(
                                        &mut songs,
                                        display.get_sort_key(),
                                        display.get_sort_ascending(),
                                    );
                                    let current_path = display.get_current_song().song_path;
                                    if path == current_path.as_str()
                                        && let Some(current) =
                                            songs.iter().find(|item| item.song_path == current_path)
                                    {
                                        display.set_current_song(current.clone());
                                        display.set_lyrics(
                                            utils::parse_lyrics(&metadata.lyrics).as_slice().into(),
                                        );
                                        display.set_album_image(metadata.cover.map_or_else(
                                            utils::get_default_album_cover,
                                            |cover| {
                                                rgba_to_slint_image(
                                                    &cover.rgba,
                                                    cover.width,
                                                    cover.height,
                                                )
                                            },
                                        ));
                                    }
                                    display.set_song_list(songs.as_slice().into());
                                    let results = utils::search_songs(
                                        display.get_search_query().as_str(),
                                        &songs,
                                    );
                                    display.set_search_results(results.as_slice().into());
                                    ui.invoke_metadata_saved();
                                }
                            })
                            .unwrap();
                        }
                        Err(error) => {
                            let message = error.to_string();
                            slint::invoke_from_event_loop(move || {
                                if let Some(ui) = ui_weak.upgrade() {
                                    ui.set_edit_popup_saving(false);
                                    ui.set_edit_popup_error(message.into());
                                }
                            })
                            .unwrap();
                        }
                    }
                }
                PlayerCommand::DeleteSong(path) => match std::fs::remove_file(&path) {
                    Ok(()) => {
                        let path_string = path.display().to_string();
                        let ui_weak = ui_weak.clone();
                        slint::invoke_from_event_loop(move || {
                            if let Some(ui) = ui_weak.upgrade() {
                                let display = ui.global::<DisplayGlobal>();
                                let current_song = display.get_current_song();
                                let deleting_current = current_song.song_path == path_string;
                                let mut songs: Vec<_> = display.get_song_list().iter().collect();
                                let Some(removed_index) =
                                    songs.iter().position(|song| song.song_path == path_string)
                                else {
                                    return;
                                };
                                songs.remove(removed_index);
                                utils::sort_song_infos(
                                    &mut songs,
                                    display.get_sort_key(),
                                    display.get_sort_ascending(),
                                );
                                display.set_song_list(songs.as_slice().into());
                                let results = utils::search_songs(
                                    display.get_search_query().as_str(),
                                    &songs,
                                );
                                display.set_search_results(results.as_slice().into());

                                let mut selection = selection_from_model(&display);
                                selection.remove(&path_string);
                                store_selection(&display, &selection, &[]);

                                if deleting_current {
                                    audio::stop();
                                    if let Some(next_song) =
                                        songs.get(removed_index.min(songs.len().saturating_sub(1)))
                                    {
                                        ui.invoke_play(next_song.clone(), TriggerSource::ClickItem);
                                    } else {
                                        clear_song_state(&ui);
                                    }
                                } else if let Some(current) = songs
                                    .iter()
                                    .find(|song| song.song_path == current_song.song_path)
                                {
                                    display.set_current_song(current.clone());
                                }
                            }
                        })
                        .unwrap();
                    }
                    Err(error) => {
                        let message = error.to_string();
                        let ui_weak = ui_weak.clone();
                        slint::invoke_from_event_loop(move || {
                            if let Some(ui) = ui_weak.upgrade() {
                                ui.set_operation_error_message(message.into());
                                ui.invoke_show_operation_error();
                            }
                        })
                        .unwrap();
                    }
                },
                PlayerCommand::SortSongList(key, ascending) => {
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            let display = ui.global::<DisplayGlobal>();
                            let mut song_list: Vec<_> = display.get_song_list().iter().collect();
                            if song_list.is_empty() {
                                log::warn!("song list is empty, can't sort");
                                return;
                            }
                            utils::sort_song_infos(&mut song_list, key, ascending);
                            let new_cur_song = song_list
                                .iter()
                                .find(|x| x.song_path == display.get_current_song().song_path)
                                .unwrap();
                            display.set_current_song(new_cur_song.clone());
                            display.set_sort_key(key);
                            display.set_sort_ascending(ascending);
                            display.set_last_sort_key(key);
                            display.set_song_list(song_list.as_slice().into());
                            log::info!("song list sorted by <{key:?}>, ascending: {ascending}");
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::SetLang(lang) => {
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            apply_language(&ui, &lang);
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::ChangeVolume(v) => {
                    audio::set_volume(v);
                    log::info!("volume changed to: {v}");
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            ui.global::<PlaybackGlobal>().set_volume(v);
                        }
                    })
                    .unwrap();
                }
                PlayerCommand::SetShowSpectrum(show) => {
                    audio::set_spectrum_enabled(show);
                    let ui_weak = ui_weak.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_weak.upgrade() {
                            let playback = ui.global::<PlaybackGlobal>();
                            playback.set_show_spectrum(show);
                            if !show {
                                playback.set_spectrum(default_spectrum().as_slice().into());
                            }
                        }
                    })
                    .unwrap();
                }
            }
        }
    });
}

/// Frontend id used to pick this GUI's release asset on GitHub.
const UPDATE_GUI_ID: &str = "slint";

// Mirror of the `update-state` legend in ui/app.slint (DisplayGlobal).
const UPDATE_IDLE: i32 = 0;
const UPDATE_CHECKING: i32 = 1;
const UPDATE_UP_TO_DATE: i32 = 2;
const UPDATE_AVAILABLE: i32 = 3;
const UPDATE_DOWNLOADING: i32 = 4;
const UPDATE_DOWNLOADED: i32 = 5;
const UPDATE_FAILED: i32 = 6;

/// Check/download state that outlives a single callback invocation.
/// `Arc<Mutex>` (not `Rc`) because results return via
/// `slint::invoke_from_event_loop`, which requires `Send` closures.
#[derive(Clone, Default)]
struct UpdateRuntime {
    available: Arc<std::sync::Mutex<Option<zeedle_core::update::ReleaseInfo>>>,
    installer: Arc<std::sync::Mutex<Option<PathBuf>>>,
}

fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// Persist just the update fields into the shared config file, leaving
/// every other field at its latest on-disk value.
fn persist_update_fields(
    check_for_updates: Option<bool>,
    last_checked: Option<i64>,
    skipped_version: Option<&str>,
) {
    let mut cfg = Config::load();
    if let Some(value) = check_for_updates {
        cfg.check_for_updates = value;
    }
    if let Some(value) = last_checked {
        cfg.last_update_check = u64::try_from(value).unwrap_or(0);
    }
    if let Some(value) = skipped_version {
        cfg.skipped_update_version = value.to_string();
    }
    if let Err(error) = cfg.save() {
        log::error!("failed to save update settings: {error}");
    }
}

fn finish_update_check(
    ui: &MainWindow,
    runtime: &UpdateRuntime,
    result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
    manual: bool,
    respect_skipped: bool,
) {
    use zeedle_core::update::UpdateOutcome;

    let display = ui.global::<DisplayGlobal>();
    let now = zeedle_core::update::now_unix();
    display.set_update_last_checked(i32::try_from(now).unwrap_or(i32::MAX));
    persist_update_fields(None, Some(now as i64), None);
    display.set_update_error("".into());
    match result {
        Ok(UpdateOutcome::UpToDate) => {
            display.set_update_state(if manual {
                UPDATE_UP_TO_DATE
            } else {
                UPDATE_IDLE
            });
        }
        Ok(UpdateOutcome::Available(info)) => {
            let skipped = respect_skipped
                && !display.get_skipped_update_version().is_empty()
                && display.get_skipped_update_version().as_str() == info.version;
            *runtime.available.lock().expect("update runtime lock poisoned") = Some(info.clone());
            display.set_update_version(info.version.as_str().into());
            display.set_update_url(info.html_url.as_str().into());
            display.set_update_state(if skipped {
                UPDATE_IDLE
            } else {
                UPDATE_AVAILABLE
            });
            if skipped {
                log::info!("update {} available but skipped by the user", info.version);
            }
        }
        Err(error) => {
            if manual {
                display.set_update_state(UPDATE_FAILED);
                display.set_update_error(error.to_string().into());
            } else {
                display.set_update_state(UPDATE_IDLE);
                log::warn!("automatic update check failed: {error}");
            }
        }
    }
}

fn spawn_update_check(
    ui_weak: slint::Weak<MainWindow>,
    runtime: UpdateRuntime,
    manual: bool,
    respect_skipped: bool,
) {
    thread::spawn(move || {
        if !manual {
            thread::sleep(Duration::from_millis(3000));
        }
        let result =
            zeedle_core::update::check_for_update(UPDATE_GUI_ID, env!("CARGO_PKG_VERSION"));
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(ui) = ui_weak.upgrade() {
                finish_update_check(&ui, &runtime, result, manual, respect_skipped);
            }
        });
    });
}

/// Kick off the throttled automatic check at startup (Windows only).
fn maybe_auto_check(ui: &MainWindow, runtime: &UpdateRuntime, cfg: &Config) {
    #[cfg(windows)]
    {
        if cfg.check_for_updates
            && zeedle_core::update::should_auto_check(
                zeedle_core::update::now_unix(),
                cfg.last_update_check,
            )
        {
            ui.global::<DisplayGlobal>().set_update_state(UPDATE_CHECKING);
            spawn_update_check(ui.as_weak(), runtime.clone(), false, true);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (ui, runtime, cfg);
    }
}

fn register_update_callbacks(ui: &MainWindow, runtime: &UpdateRuntime) {
    {
        let weak = ui.as_weak();
        let runtime = runtime.clone();
        ui.on_check_for_updates(move || {
            if let Some(ui) = weak.upgrade() {
                ui.global::<DisplayGlobal>().set_update_state(UPDATE_CHECKING);
                spawn_update_check(ui.as_weak(), runtime.clone(), true, false);
            }
        });
    }
    {
        let weak = ui.as_weak();
        let runtime = runtime.clone();
        ui.on_set_check_for_updates(move |enabled| {
            if let Some(ui) = weak.upgrade() {
                ui.global::<DisplayGlobal>().set_check_for_updates(enabled);
            }
            persist_update_fields(Some(enabled), None, None);
            log::info!("automatic update checks {enabled}");
            // Turning the switch on is an explicit request: check now.
            if enabled && let Some(ui) = weak.upgrade() {
                ui.global::<DisplayGlobal>().set_update_state(UPDATE_CHECKING);
                spawn_update_check(ui.as_weak(), runtime.clone(), true, false);
            }
        });
    }
    {
        let weak = ui.as_weak();
        ui.on_skip_update(move || {
            let Some(ui) = weak.upgrade() else {
                return;
            };
            let display = ui.global::<DisplayGlobal>();
            let version = display.get_update_version().to_string();
            display.set_skipped_update_version(version.as_str().into());
            display.set_update_state(UPDATE_IDLE);
            persist_update_fields(None, None, Some(&version));
        });
    }
    {
        let weak = ui.as_weak();
        let runtime = runtime.clone();
        ui.on_download_update(move || {
            let Some(info) =
                runtime.available.lock().expect("update runtime lock poisoned").clone()
            else {
                return;
            };
            let Some(ui) = weak.upgrade() else {
                return;
            };
            let display = ui.global::<DisplayGlobal>();
            display.set_update_state(UPDATE_DOWNLOADING);
            display.set_update_progress(0.0);
            display.set_update_progress_text(
                format!("0.0 MB / {}", format_mb(info.asset_size)).into(),
            );
            display.set_update_error("".into());
            let dest = zeedle_core::update::download_path_for(&info);
            let last_percent = Arc::new(AtomicI32::new(-1));
            let weak_progress = ui.as_weak();
            let weak_download = weak.clone();
            let runtime = runtime.clone();
            thread::spawn(move || {
                let progress = {
                    let last_percent = Arc::clone(&last_percent);
                    let weak_progress = weak_progress.clone();
                    move |downloaded: u64, total: u64| {
                        let percent = downloaded
                            .saturating_mul(100)
                            .checked_div(total)
                            .and_then(|value| i32::try_from(value).ok())
                            .unwrap_or(0);
                        if last_percent.swap(percent, Ordering::SeqCst) == percent {
                            return;
                        }
                        let text = format!(
                            "{} / {} ({}%)",
                            format_mb(downloaded),
                            format_mb(total),
                            percent.max(0)
                        );
                        let weak_progress = weak_progress.clone();
                        let _ = slint::invoke_from_event_loop(move || {
                            if let Some(ui) = weak_progress.upgrade() {
                                let display = ui.global::<DisplayGlobal>();
                                display.set_update_progress(percent.max(0) as f32);
                                display.set_update_progress_text(text.into());
                            }
                        });
                    }
                };
                let result = zeedle_core::update::download_update(&info, &dest, progress);
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = weak_download.upgrade() {
                        let display = ui.global::<DisplayGlobal>();
                        match result {
                            Ok(path) => {
                                *runtime.installer.lock().expect("update runtime lock poisoned") =
                                    Some(path);
                                display.set_update_progress(100.0);
                                display.set_update_state(UPDATE_DOWNLOADED);
                            }
                            Err(error) => {
                                display.set_update_state(UPDATE_FAILED);
                                display.set_update_error(error.to_string().into());
                            }
                        }
                    }
                });
            });
        });
    }
    {
        let weak = ui.as_weak();
        let runtime = runtime.clone();
        ui.on_install_update(move || {
            let Some(path) =
                runtime.installer.lock().expect("update runtime lock poisoned").clone()
            else {
                return;
            };
            let Some(ui) = weak.upgrade() else {
                return;
            };
            save_ui_state(&ui);
            audio::stop();
            match zeedle_core::update::launch_installer(&path) {
                Ok(()) => {
                    log::info!("installer launched, quitting so it can replace the app");
                    slint::quit_event_loop().ok();
                }
                Err(error) => {
                    let display = ui.global::<DisplayGlobal>();
                    display.set_update_state(UPDATE_FAILED);
                    display.set_update_error(error.to_string().into());
                }
            }
        });
    }
}

fn register_ui_callbacks(
    ui: &MainWindow,
    tx: &mpsc::Sender<PlayerCommand>,
    tray_available: bool,
    update_runtime: &UpdateRuntime,
) {
    register_update_callbacks(ui, update_runtime);
    {
        let tx = tx.clone();
        let weak = ui.as_weak();
        ui.on_play(move |song_info: SongInfo, trigger: TriggerSource| {
            log::info!("request to play: <{}> from source <{:?}>", song_info.song_name, trigger);
            if let Some(ui) = weak.upgrade() {
                let display = ui.global::<DisplayGlobal>();
                // A direct choice records into the shared core selection
                // here, synchronously; step_track already applied its
                // pick for Prev/Next/Forward/Replay triggers.
                if matches!(trigger, TriggerSource::ClickItem) {
                    let mut selection = selection_from_model(&display);
                    selection.record(song_info.song_path.to_string());
                    store_selection(&display, &selection, std::slice::from_ref(&song_info));
                }
                display.set_current_song(song_info.clone());
            }
            tx.send(PlayerCommand::Play(song_info, trigger)).expect("failed to send play command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_toggle_play(move || {
            log::info!("request to toggle play/pause");
            tx.send(PlayerCommand::Pause).expect("failed to send pause command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_change_progress(move |new_progress: f32| {
            log::info!("request to change progress to: <{new_progress}>");
            tx.send(PlayerCommand::ChangeProgress(new_progress))
                .expect("failed to send change progress command");
        });
    }
    {
        ui.on_prev_lyric_time(|progress: f32, lyrics: slint::ModelRc<LyricItem>| -> f32 {
            let mut best = 0.0f32;
            for i in 0..lyrics.row_count() {
                if let Some(item) = lyrics.row_data(i)
                    && item.time < progress - 0.5
                    && item.time > best
                {
                    best = item.time;
                }
            }
            best
        });
    }
    {
        ui.on_next_lyric_time(|progress: f32, lyrics: slint::ModelRc<LyricItem>| -> f32 {
            let mut best = 1_000_000_000.0f32;
            for i in 0..lyrics.row_count() {
                if let Some(item) = lyrics.row_data(i)
                    && item.time > progress + 0.5
                    && item.time < best
                {
                    best = item.time;
                }
            }
            if best == 1_000_000_000.0f32 {
                progress
            } else {
                best
            }
        });
    }
    {
        let tx = tx.clone();
        ui.on_play_next(move || {
            log::info!("request to play next");
            tx.send(PlayerCommand::PlayNext).expect("failed to send play next command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_play_prev(move || {
            log::info!("request to play prev");
            tx.send(PlayerCommand::PlayPrev).expect("failed to send play prev command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_switch_mode(move |play_mode| {
            log::info!("request to switch play mode to: {play_mode:?}");
            tx.send(PlayerCommand::SwitchMode(play_mode))
                .expect("failed to send switch mode command");
        });
    }
    {
        let tx = tx.clone();
        let weak = ui.as_weak();
        ui.on_refresh_song_list(move |path| {
            if let Some(ui) = weak.upgrade() {
                ui.global::<DisplayGlobal>().set_loading(true);
            }
            log::info!("request to refresh song list from: {path:?}");
            tx.send(PlayerCommand::RefreshSongList(path.as_str().into()))
                .expect("failed to send refresh song list command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_sort_song_list(move |key, ascending| {
            log::info!("request to sort song list by: {key:?}, ascending: {ascending}");
            tx.send(PlayerCommand::SortSongList(key, ascending))
                .expect("failed to send sort song list command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_set_lang(move |lang| {
            log::info!("request to set language to: {lang}");
            tx.send(PlayerCommand::SetLang(lang.as_str().into()))
                .expect("failed to send set language command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_change_volume(move |v| {
            log::info!("request to change volume to: {v}");
            tx.send(PlayerCommand::ChangeVolume(v)).expect("failed to send change volume command");
        });
    }
    {
        let tx = tx.clone();
        ui.on_set_show_spectrum(move |show| {
            log::info!("request to set show_spectrum to: {show}");
            tx.send(PlayerCommand::SetShowSpectrum(show))
                .expect("failed to send set show_spectrum command");
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_search_songs(move |query| {
            if let Some(ui) = ui_weak.upgrade() {
                let display = ui.global::<DisplayGlobal>();
                let all_songs: Vec<SongInfo> = display.get_song_list().iter().collect();
                let results = utils::search_songs(query.as_str(), &all_songs);
                display.set_search_results(results.as_slice().into());
            }
        });
    }
    {
        let tx = tx.clone();
        ui.on_load_song_edit_metadata(move |song| {
            tx.send(PlayerCommand::LoadSongEditMetadata(song))
                .expect("failed to send song metadata load command");
        });
    }
    {
        let tx = tx.clone();
        let ui_weak = ui.as_weak();
        ui.on_save_song_metadata(move |song, title, artist, album, cover_path, lyrics_path| {
            if title.trim().is_empty() || artist.trim().is_empty() {
                if let Some(ui) = ui_weak.upgrade() {
                    ui.set_edit_popup_saving(false);
                    ui.set_edit_popup_invalid_input(true);
                }
                return;
            }
            log::info!("updating metadata for: {}", song.song_path);
            tx.send(PlayerCommand::UpdateSongMetadata(
                PathBuf::from(song.song_path.as_str()),
                title.to_string(),
                artist.to_string(),
                album.to_string(),
                (!cover_path.is_empty()).then(|| PathBuf::from(cover_path.as_str())),
                (!lyrics_path.is_empty()).then(|| PathBuf::from(lyrics_path.as_str())),
            ))
            .expect("failed to send metadata update command");
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_select_song_cover(move || {
            let Some(path) = rfd::FileDialog::new()
                .add_filter("Cover images", &["png", "jpg", "jpeg"])
                .pick_file()
            else {
                return;
            };
            match utils::load_uploaded_cover(&path) {
                Ok(cover) => {
                    if let Some(ui) = ui_weak.upgrade() {
                        let preview = cover.preview;
                        ui.set_edit_cover_preview(rgba_to_slint_image(
                            &preview.rgba,
                            preview.width,
                            preview.height,
                        ));
                        ui.set_edit_has_cover(true);
                        ui.set_edit_cover_path(path.display().to_string().into());
                        ui.set_edit_cover_name(
                            path.file_name()
                                .and_then(|name| name.to_str())
                                .unwrap_or_default()
                                .into(),
                        );
                        ui.set_edit_popup_error("".into());
                    }
                }
                Err(error) => {
                    if let Some(ui) = ui_weak.upgrade() {
                        ui.set_edit_popup_error(error.to_string().into());
                    }
                }
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_select_song_lyrics(move || {
            let Some(path) = rfd::FileDialog::new().add_filter("LRC", &["lrc"]).pick_file() else {
                return;
            };
            match utils::read_uploaded_lyrics(&path) {
                Ok(lyrics) => {
                    if let Some(ui) = ui_weak.upgrade() {
                        ui.set_edit_lyrics_preview(lyrics.into());
                        ui.set_edit_has_lyrics(true);
                        ui.set_edit_lyrics_path(path.display().to_string().into());
                        ui.set_edit_lyrics_name(
                            path.file_name()
                                .and_then(|name| name.to_str())
                                .unwrap_or_default()
                                .into(),
                        );
                        ui.set_edit_popup_error("".into());
                    }
                }
                Err(error) => {
                    if let Some(ui) = ui_weak.upgrade() {
                        ui.set_edit_popup_error(error.to_string().into());
                    }
                }
            }
        });
    }
    {
        let tx = tx.clone();
        ui.on_delete_song(move |song| {
            log::info!("deleting song file: {}", song.song_path);
            tx.send(PlayerCommand::DeleteSong(PathBuf::from(song.song_path.as_str())))
                .expect("failed to send delete song command");
        });
    }

    tx.send(PlayerCommand::SetShowSpectrum(ui.global::<PlaybackGlobal>().get_show_spectrum()))
        .expect("failed to send initial show_spectrum command");

    {
        let ui_weak = ui.as_weak();
        let tx = tx.clone();
        ui.on_select_song_dir(move || {
            if let Some(path) =
                rfd::FileDialog::new().set_title("Select Music Directory").pick_folder()
            {
                let path_str = path.display().to_string();
                log::info!("music directory selected: {path_str}");
                if let Some(ui) = ui_weak.upgrade() {
                    ui.global::<DisplayGlobal>().set_loading(true);
                    ui.global::<DisplayGlobal>().set_song_dir(path_str.as_str().into());
                }
                tx.send(PlayerCommand::RefreshSongList(path))
                    .expect("failed to send refresh song list command");
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        ui.on_set_follow_system_theme(move |follow| {
            log::info!("request to set follow_system_theme to: {follow}");
            if let Some(ui) = ui_weak.upgrade() {
                ui.global::<DisplayGlobal>().set_follow_system_theme(follow);
                if follow {
                    let is_light = is_system_light();
                    ui.invoke_set_light_theme(is_light);
                    log::info!(
                        "follow system theme enabled, detected: {}",
                        if is_light {
                            "light"
                        } else {
                            "dark"
                        }
                    );
                }
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_set_close_to_tray(move |close_to_tray| {
            if let Some(ui) = ui_weak.upgrade() {
                ui.global::<DisplayGlobal>().set_close_to_tray(close_to_tray);
            }
        });
    }

    // window control callbacks
    let ui_weak = ui.as_weak();
    ui.on_window_minimize(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.window().set_minimized(true);
        }
    });

    let ui_weak = ui.as_weak();
    ui.on_window_maximize(move || {
        if let Some(ui) = ui_weak.upgrade() {
            let window = ui.window();
            window.set_maximized(!window.is_maximized());
        }
    });
    let ui_weak = ui.as_weak();
    ui.on_window_close(move || {
        if let Some(ui) = ui_weak.upgrade() {
            save_ui_state(&ui);
            if tray_available && ui.global::<DisplayGlobal>().get_close_to_tray() {
                let _ = ui.window().hide();
            } else {
                slint::quit_event_loop().ok();
            }
        }
    });

    // pure callback to format duration string
    ui.on_format_duration(|dura| {
        format!("{:02}:{:02}", (dura as u32) / 60, (dura as u32) % 60).to_shared_string()
    });

    ui.on_open_url_in_browser(|url| match open::that(&url) {
        Ok(()) => log::info!("Opened '{url}' successfully."),
        Err(err) => log::warn!("An error occurred when opening '{url}': {err}"),
    });
}

fn build_progress_timer(ui_weak: slint::Weak<MainWindow>) -> slint::Timer {
    let timer = slint::Timer::default();
    // ponytail: local state, no new Slint properties needed
    let mut completed = audio::snapshot().completed;
    let mut last_viewport_y = 0f32;
    let mut scroll_cooldown = 0i32;
    timer.start(slint::TimerMode::Repeated, Duration::from_millis(200), move || {
        if let Some(ui) = ui_weak.upgrade() {
            let playback = ui.global::<PlaybackGlobal>();
            let display = ui.global::<DisplayGlobal>();
            if playback.get_paused() {
                return;
            }
            let player_guard = audio::snapshot();
            // 如果不在拖动进度条，则自增进度条
            if !playback.get_dragging() {
                playback.set_progress(player_guard.position);
            }

            // If user scrolled lyrics view, block auto-scroll for 5 seconds
            let current_y = display.get_lyric_viewport_y();
            if current_y != last_viewport_y && scroll_cooldown == 0 {
                scroll_cooldown = 25; // 25 ticks × 200ms = 5s
            }
            if scroll_cooldown > 0 {
                scroll_cooldown -= 1;
                last_viewport_y = current_y;
                // Skip auto-scroll, let user read at their position
            } else {
                for (idx, item) in display.get_lyrics().iter().enumerate() {
                    let delta = item.time - playback.get_progress();
                    if delta < 0. && delta > -0.20 {
                        let new_y = if idx <= 5 {
                            0.
                        } else {
                            (5_f32 - idx as f32) * display.get_lyric_line_height()
                        };
                        display.set_lyric_viewport_y(new_y);
                        last_viewport_y = new_y;
                        log::debug!("lyric changed to: <{item:?}>");
                        break;
                    }
                }
            }
            // 如果播放完毕，且之前是在播放状态，则自动播放下一首
            if player_guard.completed != completed && playback.get_user_listening() {
                completed = player_guard.completed;
                ui.invoke_play_next();
                log::info!("song ended, auto play next");
            }
        }
    });
    timer
}

fn build_spectrum_timer(ui_weak: slint::Weak<MainWindow>) -> slint::Timer {
    let spectrum_timer = slint::Timer::default();
    spectrum_timer.start(slint::TimerMode::Repeated, SPECTRUM_INTERVAL, move || {
        if let Some(ui) = ui_weak.upgrade() {
            let playback = ui.global::<PlaybackGlobal>();
            if playback.get_paused() || !playback.get_show_spectrum() {
                return;
            }
            playback.set_spectrum(audio::spectrum_now().as_slice().into());
        }
    });
    spectrum_timer
}

fn save_ui_state(ui: &MainWindow) {
    let display = ui.global::<DisplayGlobal>();
    let playback = ui.global::<PlaybackGlobal>();
    let pending = (display.get_loading() && display.get_current_song().song_path.is_empty())
        .then(Config::load);
    if let Err(error) = Config::save(&Config {
        song_dir: display.get_song_dir().as_str().into(),
        current_song_path: pending.as_ref().map_or_else(
            || Some(display.get_current_song().song_path.as_str().into()),
            |cfg| cfg.current_song_path.clone(),
        ),
        progress: pending.as_ref().map_or_else(|| playback.get_progress(), |cfg| cfg.progress),
        play_mode: playback.get_play_mode(),
        sort_key: display.get_sort_key(),
        sort_ascending: display.get_sort_ascending(),
        lang: match display.get_lang().as_str() {
            "zh_CN" => "zh".into(),
            lang => lang.into(),
        },
        light_ui: display.get_light_ui(),
        follow_system_theme: display.get_follow_system_theme(),
        volume: playback.get_volume(),
        show_spectrum: playback.get_show_spectrum(),
        close_to_tray: display.get_close_to_tray(),
        check_for_updates: display.get_check_for_updates(),
        last_update_check: pending.as_ref().map_or_else(
            || u64::try_from(display.get_update_last_checked()).unwrap_or(0),
            |cfg| cfg.last_update_check,
        ),
        skipped_update_version: pending.as_ref().map_or_else(
            || display.get_skipped_update_version().to_string(),
            |cfg| cfg.skipped_update_version.clone(),
        ),
        current_page: ui.get_current_page(),
        sidebar_expanded: ui.get_sidebar_expanded(),
        gallery_viewport_y: pending
            .as_ref()
            .map_or_else(|| display.get_gallery_viewport_y(), |cfg| cfg.gallery_viewport_y),
    }) {
        log::error!("save failed: {error}");
    }
}

fn register_tray_callbacks(ui: &MainWindow, tray: &AppTray, tx: mpsc::Sender<PlayerCommand>) {
    let ui_weak = ui.as_weak();
    tray.on_show_window(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.window().set_minimized(false);
            if let Err(error) = ui.window().show() {
                log::warn!("failed to show window from tray menu: {error}");
            }
        }
    });

    let ui_weak = ui.as_weak();
    tray.on_rescan_songs(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.global::<DisplayGlobal>().set_loading(true);
            let song_dir = ui.global::<DisplayGlobal>().get_song_dir();
            log::info!("request to rescan songs from tray: {song_dir}");
            if let Err(error) = tx.send(PlayerCommand::RefreshSongList(song_dir.as_str().into())) {
                log::error!("failed to send tray rescan command: {error}");
            }
        }
    });

    tray.on_exit_app(|| {
        slint::quit_event_loop().ok();
    });
}

fn build_theme_timer(ui_weak: slint::Weak<MainWindow>) -> slint::Timer {
    let timer = slint::Timer::default();
    timer.start(slint::TimerMode::Repeated, Duration::from_secs(1), move || {
        if let Some(ui) = ui_weak.upgrade() {
            let display = ui.global::<DisplayGlobal>();
            if display.get_follow_system_theme() {
                let is_light = is_system_light();
                let current = display.get_light_ui();
                if current != is_light {
                    ui.invoke_set_light_theme(is_light);
                    log::info!(
                        "system theme changed to: {}",
                        if is_light {
                            "light"
                        } else {
                            "dark"
                        }
                    );
                }
            }
        }
    });
    timer
}

/// Center the window on the current monitor's work area (avoids taskbar/dock).
/// Returns `true` if centering was applied, `false` if the window wasn't ready yet.
fn center_window(ui: &MainWindow) -> bool {
    let result = ui.window().with_winit_window(|w| {
        let window_size = w.inner_size();
        if window_size.width == 0 || window_size.height == 0 {
            return None;
        }
        let monitor = w.current_monitor()?;
        let monitor_size = monitor.size();
        let monitor_pos = monitor.position();
        let x = monitor_pos.x + (monitor_size.width as i32 - window_size.width as i32) / 2;
        let y = monitor_pos.y + (monitor_size.height as i32 - window_size.height as i32) / 2;
        Some((x, y))
    });

    if let Some(Some((x, y))) = result {
        ui.window().set_position(slint::PhysicalPosition::new(x, y));
        log::info!("window centered at ({x}, {y})");
        true
    } else {
        false
    }
}

fn is_runtime_check_argument(mut args: impl Iterator<Item = std::ffi::OsString>) -> bool {
    args.next();
    args.next().is_some_and(|arg| arg == "--check-runtime")
}

pub fn run() {
    if is_runtime_check_argument(std::env::args_os()) {
        return;
    }

    let app_start = Instant::now();

    // when panics happen, auto port errors to log
    std::panic::set_hook(Box::new(|info| {
        log::error!("{info}");
    }));

    // initialize logger
    zeedle_core::logger::init_default_logger(None);
    zeedle_core::set_app_identity("dev.zeedle.slint");

    // prevent multiple instances
    let ins = single_instance::SingleInstance::new("Zeedle Slint").unwrap();
    if !ins.is_single() {
        log::warn!("Zeedle Slint can only run one instance !");
        return;
    }

    let (tx, rx) = mpsc::channel::<PlayerCommand>();

    // 初始化 UI 状态
    let cfg = Config::load();
    let ui = MainWindow::new().expect("failed to create UI");
    // Slint needs an initialized platform and reads the ID when showing the window.
    #[cfg(target_os = "linux")]
    slint::set_xdg_app_id("dev.zeedle.slint").expect("failed to set xdg app id");

    let tray = match AppTray::new() {
        Ok(tray) => Some(tray),
        Err(error) => {
            log::warn!("system tray is unavailable: {error}");
            None
        }
    };
    ui.global::<DisplayGlobal>().set_app_font_family(utils::get_default_font_family().into());
    apply_config_to_ui(&ui, &cfg);

    // 初始化播放器状态
    audio::set_volume(cfg.volume);
    audio::set_spectrum_enabled(cfg.show_spectrum);
    let update_cfg = cfg.clone();
    start_player_backend_thread(cfg, rx, ui.as_weak());
    let update_runtime = UpdateRuntime::default();

    // UI 回调函数定义
    register_ui_callbacks(&ui, &tx, tray.is_some(), &update_runtime);
    maybe_auto_check(&ui, &update_runtime, &update_cfg);
    if let Some(tray) = tray.as_ref() {
        register_tray_callbacks(&ui, tray, tx.clone());
    }

    // UI 定时刷新进度条
    let _progress_timer = build_progress_timer(ui.as_weak());

    // UI 定时刷新频谱
    let _spectrum_timer = build_spectrum_timer(ui.as_weak());

    // UI 定时检测系统主题
    let _theme_timer = build_theme_timer(ui.as_weak());

    // Center window at startup — retry until the window has a non-zero size
    let centered = Rc::new(Cell::new(false));
    let _center_timer = {
        let ui_weak = ui.as_weak();
        let centered_clone = centered.clone();
        let timer = slint::Timer::default();
        timer.start(slint::TimerMode::Repeated, Duration::from_millis(50), move || {
            if centered_clone.get() {
                return;
            }
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            if center_window(&ui) {
                centered_clone.set(true);
            }
        });
        timer
    };

    // 显示 UI，启动事件循环
    log::info!("ui state initialized, take: {:?}", app_start.elapsed());
    ui.run().expect("failed to run UI");

    // 退出前保存状态
    log::info!("saving config...");
    save_ui_state(&ui);
    log::info!("app exited");
}

#[cfg(test)]
mod runtime_check_argument_tests {
    use std::ffi::OsString;

    #[test]
    fn recognizes_the_runtime_check_argument() {
        let args = ["zeedle", "--check-runtime"].into_iter().map(OsString::from);

        assert!(super::is_runtime_check_argument(args));
    }

    #[test]
    fn ignores_other_arguments() {
        let args = ["zeedle", "--help"].into_iter().map(OsString::from);

        assert!(!super::is_runtime_check_argument(args));
    }
}
