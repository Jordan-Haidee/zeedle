//! Desktop Windows media transport integration. Keep the subscription alive with the window.
use windows::{
    Foundation::TypedEventHandler,
    Media::{
        MediaPlaybackStatus as Status, MediaPlaybackType, SystemMediaTransportControls as Controls,
        SystemMediaTransportControlsButton as Button,
        SystemMediaTransportControlsButtonPressedEventArgs as Args,
    },
    Win32::{Foundation::HWND, System::WinRT::ISystemMediaTransportControlsInterop},
    core::{Result, factory},
};

use super::*;
pub struct Session {
    controls: Controls,
    token: i64,
    last: Option<(rune::machine::Attempt, usize, bool, bool)>,
}
impl Session {
    pub fn new(window: &rune::WindowHandle, handle: AppHandle<State>) -> Option<Self> {
        window
            .with_raw_handle(|raw| {
                let rune::raw_window_handle::RawWindowHandle::Win32(win) = raw.as_raw() else {
                    return None;
                };
                let result = (|| -> Result<Session> {
                    let interop = factory::<Controls, ISystemMediaTransportControlsInterop>()?;
                    // SAFETY: the borrowed window handle is valid throughout this callback.
                    let controls: Controls =
                        unsafe { interop.GetForWindow(HWND(win.hwnd.get() as *mut _))? };
                    controls.SetIsPlayEnabled(true)?;
                    controls.SetIsPauseEnabled(true)?;
                    controls.SetIsStopEnabled(true)?;
                    controls.SetIsNextEnabled(true)?;
                    controls.SetIsPreviousEnabled(true)?;
                    let token = controls.ButtonPressed(
                        &TypedEventHandler::<Controls, Args>::new(move |_, args| {
                            let button = args.ok()?.Button()?;
                            handle.update(move |s, tx| match button {
                                Button::Play if !s.playing => s.toggle(tx),
                                Button::Pause if s.playing => s.toggle(tx),
                                Button::Stop => s.stop(),
                                Button::Next => s.step(true, tx),
                                Button::Previous => s.step(false, tx),
                                _ => {}
                            });
                            Ok(())
                        }),
                    )?;
                    Ok(Session {
                        controls,
                        token,
                        last: None,
                    })
                })();
                result.inspect_err(|e| log::warn!("Windows media controls: {e}")).ok()
            })
            .ok()
            .flatten()
    }
    fn sync(&mut self, s: &State) -> Result<()> {
        let key = (s.scan_id, s.current.unwrap_or(usize::MAX), s.loaded, s.playing);
        if self.last == Some(key) {
            return Ok(());
        }
        self.last = Some(key);
        let c = &self.controls;
        c.SetIsEnabled(s.loaded)?;
        let updater = c.DisplayUpdater()?;
        if let Some(song) = s.song().filter(|_| s.loaded) {
            updater.SetType(MediaPlaybackType::Music)?;
            let props = updater.MusicProperties()?;
            props.SetTitle(&song.song_name.as_str().into())?;
            props.SetArtist(&song.singer.as_str().into())?;
            props.SetAlbumTitle(&s.album.as_str().into())?;
        } else {
            updater.ClearAll()?;
        }
        updater.Update()?;
        c.SetPlaybackStatus(if !s.loaded {
            Status::Stopped
        } else if s.playing {
            Status::Playing
        } else {
            Status::Paused
        })
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.controls.RemoveButtonPressed(self.token);
        let _ = self.controls.SetIsEnabled(false);
    }
}
impl State {
    pub fn sync_media(&mut self) {
        if let Some(mut m) = self.media.take() {
            if let Err(e) = m.sync(self) {
                log::warn!("media update: {e}")
            }
            self.media = Some(m)
        }
    }
    pub fn album_changed(&mut self) {
        if let Some(m) = &mut self.media {
            m.last = None
        }
        self.sync_media()
    }
}
