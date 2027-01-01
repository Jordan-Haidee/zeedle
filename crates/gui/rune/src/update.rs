//! Windows-only update checking/downloading on top of `zeedle_core::update`,
//! mirroring the Slint frontend. Blocking core calls run through
//! [`State::background`]; download progress is posted back with
//! `AppHandle::update`, throttled to whole percents like the reference.

use std::time::Duration;

use super::*;

fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

impl State {
    /// Whether a check or download is in flight (the UI should keep waking).
    pub fn update_busy(&self) -> bool {
        matches!(self.update_status, UPDATE_CHECKING | UPDATE_DOWNLOADING)
    }

    /// Kick off the throttled automatic check at startup (Windows only).
    pub fn maybe_auto_check(&mut self, tx: &mut Tx) {
        if self.cfg.check_for_updates
            && zeedle_core::update::should_auto_check(
                zeedle_core::update::now_unix(),
                self.cfg.last_update_check,
            )
        {
            self.start_update_check(false, true, tx);
        }
    }

    pub fn start_update_check(&mut self, manual: bool, respect_skipped: bool, tx: &mut Tx) {
        if self.update_busy() {
            return;
        }
        self.update_status = UPDATE_CHECKING;
        self.update_error.clear();
        tx.wake_at(tx.clock() + 0.1);
        self.background(
            move || {
                if !manual {
                    std::thread::sleep(Duration::from_millis(3000));
                }
                zeedle_core::update::check_for_update(UPDATE_GUI_ID, env!("CARGO_PKG_VERSION"))
            },
            move |s, result, _tx| s.finish_update_check(result, manual, respect_skipped),
        );
    }

    fn finish_update_check(
        &mut self,
        result: Result<zeedle_core::update::UpdateOutcome, zeedle_core::update::UpdateError>,
        manual: bool,
        respect_skipped: bool,
    ) {
        use zeedle_core::update::UpdateOutcome;

        self.cfg.last_update_check = zeedle_core::update::now_unix();
        self.save();
        self.update_error.clear();
        match result {
            Ok(UpdateOutcome::UpToDate) => {
                self.update_status = if manual {
                    UPDATE_UP_TO_DATE
                } else {
                    UPDATE_IDLE
                };
            }
            Ok(UpdateOutcome::Available(info)) => {
                let skipped = respect_skipped
                    && !self.cfg.skipped_update_version.is_empty()
                    && self.cfg.skipped_update_version == info.version;
                if skipped {
                    log::info!("update {} available but skipped by the user", info.version);
                }
                self.update_available = Some(info);
                self.update_status = if skipped {
                    UPDATE_IDLE
                } else {
                    UPDATE_AVAILABLE
                };
            }
            Err(error) => {
                if manual {
                    self.update_status = UPDATE_FAILED;
                    self.update_error = error.to_string();
                } else {
                    self.update_status = UPDATE_IDLE;
                    log::warn!("automatic update check failed: {error}");
                }
            }
        }
    }

    pub fn start_update_download(&mut self, tx: &mut Tx) {
        let Some(info) = self.update_available.clone() else {
            return;
        };
        if self.update_busy() || self.update_status == UPDATE_DOWNLOADED {
            return;
        }
        self.update_status = UPDATE_DOWNLOADING;
        self.update_progress = 0;
        self.update_progress_text = format!("0.0 MB / {} (0%)", format_mb(info.asset_size));
        self.update_error.clear();
        tx.wake_at(tx.clock() + 0.1);
        let dest = zeedle_core::update::download_path_for(&info);
        let progress_handle = self.app.clone();
        self.background(
            move || {
                let mut last_percent = -1;
                let progress = |downloaded: u64, total: u64| {
                    let percent = i32::try_from(
                        downloaded.saturating_mul(100).checked_div(total).unwrap_or(0),
                    )
                    .unwrap_or(0)
                    .clamp(0, 100);
                    if percent == last_percent {
                        return;
                    }
                    last_percent = percent;
                    let text =
                        format!("{} / {} ({percent}%)", format_mb(downloaded), format_mb(total));
                    if let Some(handle) = &progress_handle {
                        handle.update(move |s, tx| {
                            if s.update_status == UPDATE_DOWNLOADING {
                                s.update_progress = percent;
                                s.update_progress_text.clone_from(&text);
                            }
                            tx.wake_at(tx.clock() + 0.1);
                        });
                    }
                };
                zeedle_core::update::download_update(&info, &dest, progress)
            },
            move |s, result, _tx| match result {
                Ok(path) => {
                    s.update_installer = Some(path);
                    s.update_progress = 100;
                    s.update_status = UPDATE_DOWNLOADED;
                }
                Err(error) => {
                    s.update_status = UPDATE_FAILED;
                    s.update_error = error.to_string();
                }
            },
        );
    }

    pub fn install_update(&mut self, tx: &mut Tx) {
        let Some(path) = self.update_installer.clone() else {
            return;
        };
        self.save();
        audio::stop();
        match zeedle_core::update::launch_installer(&path) {
            Ok(()) => {
                log::info!("installer launched, quitting so it can replace the app");
                // A real quit: bypasses close-to-tray (which only intercepts
                // close requests) so the installer can replace the files.
                tx.quit();
            }
            Err(error) => {
                self.update_status = UPDATE_FAILED;
                self.update_error = error.to_string();
            }
        }
    }

    pub fn skip_update(&mut self) {
        let version = self.update_available.as_ref().map_or_default(|info| info.version.clone());
        if version.is_empty() {
            return;
        }
        self.cfg.skipped_update_version.clone_from(&version);
        self.update_status = UPDATE_IDLE;
        self.save();
    }

    pub fn set_update_auto_check(&mut self, enabled: bool, tx: &mut Tx) {
        self.cfg.check_for_updates = enabled;
        self.save();
        log::info!("automatic update checks {enabled}");
        // Turning the switch on is an explicit request: check now.
        if enabled {
            self.start_update_check(true, false, tx);
        }
    }
}
