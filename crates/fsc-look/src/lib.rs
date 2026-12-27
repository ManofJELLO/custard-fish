//! What Custard Fish looks like, wherever it runs: the popup draws with this
//! (`fsc-app`'s `draw`, its QML), and so does the phone app (`fsc-phone`'s
//! `look`). Nothing here draws by itself.

pub mod dotfont;
// HyprCustard's `make style-spec` writes it there.
#[path = "../../fsc-app/src/draw/spec.rs"]
pub mod spec;
pub mod spectrum;
pub mod style;
pub mod viz;
