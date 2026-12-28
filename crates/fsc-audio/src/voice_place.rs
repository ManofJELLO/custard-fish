//! Where Supertonic's voices run best on this PC, the graphics or the CPU,
//! kept between starts; and in files of their own the same for Parakeet and
//! Cohere. Finding out means loading them for both, so it's done once for each
//! version of fscd and when the user has the PC analyzed.
//!
//! It's also what gets fscd past graphics it can't use: some drivers end the
//! whole program. What's about to be tried is written down first, so the next
//! start knows how the last one ended.

use crate::supertonic::On;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Ended this often while trying the graphics, and they're left alone. Once
/// may have been the user, quitting.
const ENDED: u32 = 2;

/// Found too slow at this many starts, and it isn't loaded to see any more.
/// Once may have been the PC, busy with something else.
const TOO_SLOW: u32 = 2;

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
struct Kept {
    /// The PC it's about.
    pc: String,
    /// The version of fscd that found it out.
    version: String,
    best: Option<On>,
    /// Times the graphics were tried with nothing heard of it since.
    #[serde(default)]
    tries: u32,
    /// Starts at which it was too slow to be of use: without the graphics
    /// (`voice.gpu`), and where it could use them.
    #[serde(default)]
    slow: [u32; 2],
}

/// What's known, and where it's kept: nowhere in tests.
pub struct Place {
    file: Option<PathBuf>,
    kept: Kept,
    trying: bool,
}

impl Place {
    pub fn read(file: Option<&Path>) -> Self {
        let pc = file.map(|_| format!("{} | {}", fsc_core::system::processor(), crate::stt::gpu_name())).unwrap_or_default();
        Self::read_for(file, pc)
    }

    fn read_for(file: Option<&Path>, pc: String) -> Self {
        let version = env!("CARGO_PKG_VERSION");
        let kept: Option<Kept> = file.and_then(|f| std::fs::read(f).ok()).and_then(|b| serde_json::from_slice(&b).ok());
        let kept = kept.filter(|k| k.pc == pc && k.version == version);
        Self { trying: false, file: file.map(Path::to_path_buf), kept: kept.unwrap_or_else(|| Kept { pc, version: version.into(), ..Kept::default() }) }
    }

    /// What it runs best on. `None`: not known yet.
    pub fn best(&self) -> Option<On> {
        self.kept.best
    }

    /// fscd ended each time it tried the graphics.
    pub fn graphics_end_it(&self) -> bool {
        self.kept.tries >= ENDED
    }

    /// Whatever happens next, it was the graphics being tried.
    pub fn trying(&mut self) {
        self.trying = true;
        self.kept.tries += 1;
        self.write();
    }

    /// Whatever became of it, fscd is still here.
    pub fn tried(&mut self) {
        if std::mem::take(&mut self.trying) {
            self.kept.tries = 0;
            self.write();
        }
    }

    /// Only what was measured: graphics that didn't start may the next time.
    pub fn found(&mut self, best: On) {
        self.kept.best = Some(best);
        self.write();
    }

    /// It's too slow to be of use on this PC. `graphics`: it may use them.
    pub fn too_slow(&self, graphics: bool) -> bool {
        self.kept.slow[usize::from(graphics)] >= TOO_SLOW
    }

    /// Whether it was at this start.
    pub fn was_slow(&mut self, graphics: bool, slow: bool) {
        let times = &mut self.kept.slow[usize::from(graphics)];
        let now = if slow { *times + 1 } else { 0 };
        if std::mem::replace(times, now) != now {
            self.write();
        }
    }

    fn write(&self) {
        let Some(file) = &self.file else { return };
        let written = serde_json::to_vec_pretty(&self.kept).map_err(std::io::Error::from).and_then(|b| {
            file.parent().map_or(Ok(()), std::fs::create_dir_all)?;
            std::fs::write(file, b)
        });
        if let Err(e) = written {
            eprintln!("fsc: couldn't keep where that runs best ({}): {e}", file.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_too_slow_isnt_tried_forever() {
        let file = std::env::temp_dir().join(format!("fsc-voice-slow-{}.json", std::process::id()));
        let read = || Place::read_for(Some(&file), "this".into());
        read().was_slow(true, true);
        assert!(!read().too_slow(true), "the PC may have been busy");
        read().was_slow(true, false);
        read().was_slow(true, true);
        assert!(!read().too_slow(true));
        read().was_slow(true, true);
        assert!(read().too_slow(true) && !read().too_slow(false));
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn it_gets_past_graphics_that_end_it() {
        let file = std::env::temp_dir().join(format!("fsc-voice-place-{}.json", std::process::id()));
        let read = |pc: &str| Place::read_for(Some(&file), pc.into());
        let _ = std::fs::remove_file(&file);
        // Two starts that ended while trying.
        for _ in 0..ENDED {
            let mut p = read("this");
            assert!(p.best().is_none() && !p.graphics_end_it());
            p.trying();
        }
        assert!(read("this").graphics_end_it());
        // Other graphics may do.
        assert!(!read("that").graphics_end_it());

        let mut p = read("that");
        p.trying();
        p.found(On::Graphics);
        p.tried();
        // A quit now and then in between changes nothing.
        let mut p = read("that");
        assert_eq!(p.best(), Some(On::Graphics));
        p.trying();
        let mut p = read("that");
        assert_eq!((p.best(), p.graphics_end_it()), (Some(On::Graphics), false));
        p.trying();
        // The second time: it only ends them if fscd ends.
        p.tried();
        assert!(!read("that").graphics_end_it());
        std::fs::remove_file(&file).unwrap();
    }
}
