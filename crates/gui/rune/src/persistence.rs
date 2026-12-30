//! Coalesce changes to the original 250 ms interval. Only the writer touches disk.
use std::{sync::mpsc, time::Duration};

use super::*;

struct Write {
    cfg: Config,
    flush: Option<mpsc::Sender<()>>,
}
pub struct Writer {
    tx: mpsc::Sender<Write>,
    last: Config,
}
impl Writer {
    pub fn start(last: Config) -> Self {
        let (tx, rx) = mpsc::channel::<Write>();
        std::thread::spawn(move || {
            while let Ok(mut job) = rx.recv() {
                while job.flush.is_none() {
                    match rx.recv_timeout(Duration::from_millis(250)) {
                        Ok(next) => job = next,
                        Err(_) => break,
                    }
                }
                if let Err(e) = job.cfg.save() {
                    log::error!("config write failed: {e}")
                }
                if let Some(ack) = job.flush {
                    let _ = ack.send(());
                }
            }
        });
        Self {
            tx,
            last,
        }
    }
    pub fn changed(&mut self, cfg: &Config) {
        self.last.progress = cfg.progress;
        if self.last != *cfg {
            self.last.clone_from(cfg);
            let _ = self.tx.send(Write {
                cfg: cfg.clone(),
                flush: None,
            });
        }
    }
    pub fn flush(&self, cfg: Config) {
        let (ack, wait) = mpsc::channel();
        if self
            .tx
            .send(Write {
                cfg,
                flush: Some(ack),
            })
            .is_ok()
        {
            let _ = wait.recv();
        }
    }
}
