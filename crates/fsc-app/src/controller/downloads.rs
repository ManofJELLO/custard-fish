//! Speech models that aren't downloaded: saying so, and downloading them when
//! the tray's "Download missing models" is chosen. (Those for a language or
//! voice just chosen come by themselves: `fetch_voice`, `fetch_live`.)

use std::time::Duration;

use fsc_core::config::{Config, VoiceConfig};
use fsc_core::ipc::Reply;
use fsc_core::models::{self, ModelFile};
use fsc_core::ui_text::{fill, tr, upper};

use super::Controller;
use crate::AppEvent;
use crate::platform::notify;
use crate::tray_menu::{self, ModelsShown};

/// How the download goes.
pub enum ModelsEvent {
    /// What's missing, looked up again.
    Missing(Vec<ModelFile>),
    /// How far it is, in percent.
    Progress(u32),
    /// How many files came, and what went wrong with the rest.
    Done(usize, Result<(), String>),
}

impl Controller {
    /// The voice settings as they are now: the language and voice may have
    /// been chosen since the start.
    fn voice_now(&self) -> VoiceConfig {
        VoiceConfig { language: self.st.language.clone(), piper_voice: self.st.piper_voice.clone(), ..self.cfg.voice.clone() }
    }

    /// Take what's `missing` into the menu, except what's on its way. Whether
    /// the user is to be told: not of what's only for slower PCs.
    fn take_missing(&mut self, missing: &[ModelFile]) -> bool {
        if matches!(self.st.models, ModelsShown::Fetching(_)) {
            return false;
        }
        let v = self.voice_now();
        let mut coming = Vec::new();
        if self.st.fetching.is_some() {
            coming.extend(models::voice_files(&self.st.voice_name));
        }
        if let Some(code) = self.live_language().filter(|_| self.st.live_fetching.is_some()) {
            coming.extend(models::live_files(code));
        }
        let left: Vec<ModelFile> = missing.iter().filter(|m| !coming.contains(m)).cloned().collect();
        self.st.models = if left.is_empty() { ModelsShown::Here } else { ModelsShown::Missing(models::download_mb(&left)) };
        self.push_tray();
        left.iter().any(|m| !models::spare(&v, m))
    }

    /// The models are loaded, but for these.
    pub(super) fn models_ready(&mut self, missing: &[ModelFile], hears: bool) -> bool {
        let fetched = matches!(self.st.models, ModelsShown::Fetching(100));
        if fetched {
            self.st.models = ModelsShown::Unknown;
        }
        let needed = self.take_missing(missing);
        if needed {
            eprintln!("fsc: not downloaded: {}", missing.iter().map(|m| m.path.display().to_string()).collect::<Vec<_>>().join(", "));
            let item = tr("Download missing models");
            // (Just tried: they've been told why it failed.)
            if !fetched {
                notify(&fill(
                    "Some speech models aren't downloaded, so it may not hear you or speak. To get them, right-click its tray icon and choose “{item}”.",
                    &[("item", item)],
                ));
            }
            self.flash_meta_for(&upper(item), Duration::from_secs(10));
        } else if fetched {
            notify(if hears {
                tr("The speech models are downloaded: you can talk to it now.")
            } else {
                tr("The speech models are downloaded, but couldn't be loaded. The log says why.")
            });
            self.restore_meta();
        }
        needed
    }

    /// Why it can't hear.
    pub(super) fn no_speech_model(&self) -> String {
        match self.st.models {
            ModelsShown::Fetching(_) => upper(&tray_menu::models_label(self.st.models)),
            _ => tr("NO SPEECH MODEL · FSC FETCH-MODELS").into(),
        }
    }

    /// Look again at what's missing, after a download that began by itself.
    pub(super) fn look_for_missing(&self) {
        if cfg!(test) {
            return; // it would be the user's own folder
        }
        let (tx, v) = (self.events.clone(), self.voice_now());
        // (A file may have to be hashed first.)
        std::thread::spawn(move || {
            let _ = tx.send_blocking(AppEvent::Models(ModelsEvent::Missing(models::to_fetch(&v))));
        });
    }

    /// The tray's "Download missing models".
    pub(super) fn fetch_models(&mut self) -> Reply {
        if !self.st.voice.loaded {
            return Reply::err("the voice models are still loading: try again in a moment");
        }
        let clicked = self.asked.is_none_or(|a| a.by != "fsc command");
        // `fsc fetch-models` went by the settings file, which may name other models by now.
        if !clicked && Config::load().is_ok_and(|file| models::required(&file.voice) != models::required(&self.voice_now())) {
            return Reply::err("the settings file names other speech models than these: restart to use them");
        }
        if let ModelsShown::Fetching(pct) = self.st.models {
            return Reply::state(format!("already downloading: {pct}%"));
        }
        // (The command has its say in the terminal.)
        if clicked && !self.headless() && self.st.dictating.is_none() {
            self.st.spot_opened = false; // it stays, wake phrase or not
            self.show(false);
        }
        self.models_progress(0);
        if !cfg!(test) {
            let (tx, v) = (self.events.clone(), self.voice_now());
            std::thread::spawn(move || {
                let send = |e| {
                    let _ = tx.send_blocking(AppEvent::Models(e));
                };
                let (came, got) = models::download_all(&models::to_fetch(&v), |pct| send(ModelsEvent::Progress(pct)));
                send(ModelsEvent::Done(came, got.map_err(|e| format!("{e:#}"))));
            });
        }
        Reply::state("downloading the missing speech models: the tray menu says how far it is")
    }

    fn models_progress(&mut self, pct: u32) {
        self.st.models = ModelsShown::Fetching(pct);
        self.flash_meta_for(&upper(&tray_menu::models_label(self.st.models)), Duration::from_secs(60));
        self.push_tray();
    }

    pub(super) fn models_event(&mut self, e: ModelsEvent) {
        match e {
            ModelsEvent::Missing(files) => {
                self.take_missing(&files);
            }
            ModelsEvent::Progress(pct) => self.models_progress(pct),
            ModelsEvent::Done(_, Ok(())) => {
                eprintln!("fsc: downloaded the missing models");
                // Until they're loaded, which `Ready` says.
                self.models_progress(100);
                self.audio.downloaded(self.voice_now());
            }
            ModelsEvent::Done(came, Err(e)) => {
                eprintln!("fsc: could not download the missing models: {e}");
                if came > 0 {
                    // Those may be all that hearing takes. `Ready` says what's
                    // still missing.
                    self.st.models = ModelsShown::Fetching(100);
                    self.audio.downloaded(self.voice_now());
                } else {
                    self.st.models = ModelsShown::Missing(None);
                    self.look_for_missing();
                }
                self.restore_meta();
                notify(&fill("Couldn't download the speech models: {e}", &[("e", &e)]));
                self.push_tray();
            }
        }
    }
}
