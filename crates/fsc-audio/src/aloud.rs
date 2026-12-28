//! A voice whose sound goes elsewhere than this PC's loudspeakers: to a phone.

use anyhow::Result;

use crate::tts::Tts;

pub struct Aloud(Tts);

impl Aloud {
    /// The voice of that name (`fsc_core::voices`), whose files must be there.
    pub fn load(name: &str, rate: f32, gpu: bool) -> Result<Self> {
        let env = crate::environment()?;
        Ok(Self(Tts::load_knowing(&env, name, rate, gpu, crate::voice_place_file().as_deref())?))
    }

    pub fn sample_rate(&self) -> u32 {
        crate::supertonic::SAMPLE_RATE
    }

    /// Say `text`, handing over each part as it's made, until `out` returns
    /// false. `buffered`: seconds of speech still to be played.
    pub fn say(&mut self, text: &str, buffered: f32, out: impl FnMut(Vec<f32>) -> bool) -> Result<()> {
        self.0.synth_parts(text, buffered, out)
    }
}
