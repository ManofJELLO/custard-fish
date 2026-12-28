//! The link between the phone app and the computer: what they say to each
//! other (`message`), the code that pairs them (`code`), the computer's end of
//! the connection (`computer`), which fscd runs, and the phone's (`phone`),
//! which the app calls from Kotlin.
//!
//! The connection is iroh's: QUIC, encrypted, and dialled by the computer's
//! public key, so it needs no address, open port or VPN. It goes directly
//! where it can, otherwise through a relay, which can't read it.

use anyhow::Context;

pub mod code;
#[cfg(feature = "computer")]
pub mod computer;
#[cfg(feature = "phone")]
mod link;
#[cfg(feature = "phone")]
pub mod look;
pub mod message;
#[cfg(feature = "phone")]
pub mod phone;
#[cfg(feature = "phone")]
pub mod quiet;
pub mod sound;
#[cfg(feature = "phone")]
pub mod viz;
#[cfg(feature = "phone")]
pub mod words;

/// The protocol's name and version. A phone and a computer that don't share
/// one can't connect.
pub const ALPN: &[u8] = b"custard-fish/phone/0";

/// The address of a relay.
pub fn relay(address: &str) -> anyhow::Result<iroh::RelayUrl> {
    let wrong = || format!("{address:?} isn't a relay's address: write it like https://relay.example.com");
    let url: iroh::RelayUrl = address.trim().parse().ok().with_context(wrong)?;
    anyhow::ensure!(matches!(url.scheme(), "https" | "http") && url.has_host(), wrong());
    Ok(url)
}

/// One end of the link: with this relay, or iroh's public ones.
#[cfg(any(feature = "computer", feature = "phone"))]
fn endpoint(relay: Option<&iroh::RelayUrl>) -> iroh::endpoint::Builder {
    let builder = iroh::Endpoint::builder(iroh::endpoint::presets::N0);
    match relay {
        Some(r) => builder.relay_mode(iroh::RelayMode::custom([r.clone()])),
        None => builder,
    }
}

#[cfg(feature = "phone")]
uniffi::setup_scaffolding!();

/// Hands iroh the app's context, for the phone's DNS servers. Called once,
/// before `Phone` is made (`Native.kt`).
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_manofjello_custardfish_Native_init<'l>(
    mut env: jni::EnvUnowned<'l>,
    _class: jni::objects::JClass<'l>,
    context: jni::objects::JObject<'l>,
) {
    env.with_env(|env| -> jni::errors::Result<()> {
        let vm = env.get_java_vm()?;
        let context = env.new_global_ref(&context)?;
        // SAFETY: the VM outlives the process, and the reference is never
        // dropped.
        unsafe { iroh::dns::install_android_jni_context(vm.get_raw().cast(), context.as_raw().cast()) };
        std::mem::forget(context);
        Ok(())
    })
    .resolve::<jni::errors::LogErrorAndDefault>();
}
