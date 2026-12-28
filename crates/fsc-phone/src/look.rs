//! What the app looks like: the popup's four styles (its original one, and
//! HyprCustard's three), worked out as qml/Look.qml, Face.qml and Raised.qml
//! work them out on the computer, and from the same numbers (`fsc_look::spec`).
//! The app only draws what's in a `Look`.

use fsc_look::spec;
use fsc_look::style::{NOTHING_RED, Rgb};

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum Style {
    Original,
    Neumorphic,
    Neubrutalism,
    Acrylic,
}

/// How one kind of thing is drawn. Lengths are in dp, colours ARGB.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct Shape {
    pub fill: u32,
    /// What's written on it.
    pub text: u32,
    /// More than half its height: a pill.
    pub radius: f32,
    /// Drawn by `shader`, with what follows. If not: flat, with an outline
    /// (`edge`) and a hard shadow.
    pub soft: bool,
    pub sunk: bool,
    /// Lit from straight above, not from the top left.
    pub glass: bool,
    pub dark: u32,
    pub light: u32,
    pub offset: f32,
    pub blur: f32,
    pub convex: f32,
    pub edge: u32,
    pub edge_width: f32,
    /// How far down and to the right its hard shadow falls.
    pub drop: f32,
    /// How far down and to the right it is itself, with what's on it.
    pub shift: f32,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct Look {
    pub dark: bool,
    /// Behind everything. See-through in acrylic, over the blurred wallpaper.
    pub ground: u32,
    pub text: u32,
    /// Less important, and least.
    pub dim: u32,
    pub faint: u32,
    /// For state only.
    pub accent: u32,
    /// The accent, to be read as text.
    pub accent_text: u32,
    /// Labels on buttons.
    pub bold: bool,
    /// Between two things that stand out: neither's shadow gets to the other.
    /// The same in every style, so that a change of style moves nothing.
    pub gap: f32,
    /// The same between cards, whose shadows are longer.
    pub gap_cards: f32,
    pub card: Shape,
    /// What the visualiser sits in.
    pub well: Shape,
    pub field: Shape,
    pub field_typing: Shape,
    pub button: Shape,
    pub button_down: Shape,
    pub button_off: Shape,
    /// The one that talks.
    pub talk: Shape,
    pub talk_down: Shape,
    pub talk_off: Shape,
    /// The one to press: it sends, or allows.
    pub main: Shape,
    pub main_down: Shape,
    pub main_off: Shape,
    /// One that's chosen among several.
    pub chosen: Shape,
    pub track_on: Shape,
    pub track_off: Shape,
    pub knob_on: Shape,
    pub knob_off: Shape,
}

fn argb(c: Rgb, a: f64) -> u32 {
    let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    byte(a) << 24 | byte(c.0) << 16 | byte(c.1) << 8 | byte(c.2)
}

fn rgb(c: u32) -> Rgb {
    let byte = |at: u32| f64::from(c >> at & 0xff) / 255.0;
    Rgb(byte(16), byte(8), byte(0))
}

const BLACK: Rgb = Rgb(0.0, 0.0, 0.0);
const WHITE: Rgb = Rgb(1.0, 1.0, 1.0);
/// How opaque acrylic's ground is: the wallpaper behind it can be anything,
/// and text has to be read on it.
const TINT: f64 = 0.72;
const PILL: f32 = 99.0;
const RADIUS: f32 = 12.0;
/// HyprCustard's buttons and fields. (Only its smallest buttons, in a line
/// of text, are pills.)
const RADIUS_SMALL: f32 = 8.0;
const GAP: f32 = 22.0;
const GAP_CARDS: f32 = 26.0;

/// The look in `style`. `accent`: another than the app's own red. (Its
/// highest eight bits don't count.)
#[uniffi::export]
pub fn look(style: Style, dark: bool, accent: Option<u32>) -> Look {
    let accent = accent.map_or(NOTHING_RED, rgb);
    let p = Paints::new(style, dark, accent);
    match style {
        Style::Original => original(&p),
        Style::Neubrutalism => brutal(&p),
        Style::Neumorphic | Style::Acrylic => soft(&p, style == Style::Acrylic),
    }
}

/// The colours a style begins with.
struct Paints {
    dark: bool,
    bg: Rgb,
    fg: Rgb,
    accent: Rgb,
}

impl Paints {
    fn new(style: Style, dark: bool, accent: Rgb) -> Self {
        // (The original's are the popup's own: `style::Palette::new`. Shadows
        // need a ground they show on.)
        let (bg, fg) = match (style, dark) {
            (Style::Original, true) => (Rgb(0.03, 0.03, 0.03), Rgb(0.96, 0.96, 0.96)),
            (Style::Original, false) => (Rgb(0.95, 0.95, 0.94), Rgb(0.05, 0.05, 0.05)),
            (_, true) => (Rgb(0.14, 0.15, 0.16), Rgb(0.96, 0.96, 0.96)),
            (_, false) => (Rgb(0.90, 0.90, 0.91), Rgb(0.07, 0.07, 0.08)),
        };
        Self { dark, bg, fg, accent }
    }

    /// A pair of the spec's: what counts on this ground.
    fn of(&self, (on_dark, on_light): (f64, f64)) -> f64 {
        if self.bg.is_dark() { on_dark } else { on_light }
    }

    fn fg(&self, a: f64) -> u32 {
        argb(self.fg, a)
    }

    /// The accent, until it can be read on `ground`.
    fn readable(&self, ground: Rgb) -> Rgb {
        let toward = if ground.is_dark() { 0.02 } else { -0.02 };
        let mut c = self.accent;
        for _ in 0..50 {
            if c.contrast(ground) >= 4.5 {
                break;
            }
            c = c.shade(toward);
        }
        c
    }

    fn on_accent(&self) -> Rgb {
        if self.accent.luma() > 0.6 { Rgb(0.067, 0.067, 0.067) } else { WHITE }
    }
}

/// Flat, without an edge.
fn plain(fill: u32, text: u32, radius: f32) -> Shape {
    Shape {
        fill,
        text,
        radius,
        soft: false,
        sunk: false,
        glass: false,
        dark: 0,
        light: 0,
        offset: 0.0,
        blur: 0.0,
        convex: 0.0,
        edge: 0,
        edge_width: 0.0,
        drop: 0.0,
        shift: 0.0,
    }
}

/// FSC's own: hairlines, and white on black.
fn original(p: &Paints) -> Look {
    let line = |fill: u32, edge: u32, text: u32, radius: f32| Shape { edge, edge_width: 1.0, ..plain(fill, text, radius) };
    let text = p.fg(0.95);
    let (red, on_red) = (argb(p.accent, 1.0), argb(p.on_accent(), 1.0));
    let track = |on: bool| if on { line(red, red, on_red, PILL) } else { line(p.fg(0.04), p.fg(0.3), text, PILL) };
    Look {
        dark: p.dark,
        ground: argb(p.bg, 1.0),
        text,
        dim: p.fg(0.72),
        faint: p.fg(0.5),
        accent: red,
        accent_text: argb(p.readable(p.bg), 1.0),
        bold: false,
        gap: GAP,
        gap_cards: GAP_CARDS,
        card: line(p.fg(0.03), p.fg(0.14), text, 20.0),
        well: plain(0, text, 0.0),
        field: line(p.fg(0.04), p.fg(0.22), text, 24.0),
        field_typing: line(p.fg(0.04), p.fg(0.55), text, 24.0),
        button: line(0, p.fg(0.3), text, PILL),
        button_down: line(p.fg(0.14), p.fg(0.55), text, PILL),
        button_off: line(0, p.fg(0.12), p.fg(0.3), PILL),
        talk: plain(p.fg(1.0), argb(p.bg, 1.0), PILL),
        talk_down: plain(p.fg(0.8), argb(p.bg, 1.0), PILL),
        talk_off: line(p.fg(0.06), p.fg(0.12), p.fg(0.3), PILL),
        main: plain(red, on_red, PILL),
        main_down: plain(argb(p.accent.shade(-0.2), 1.0), on_red, PILL),
        main_off: line(p.fg(0.06), p.fg(0.12), p.fg(0.3), PILL),
        chosen: line(p.fg(0.12), p.fg(0.9), text, PILL),
        track_on: track(true),
        track_off: track(false),
        knob_on: plain(on_red, 0, PILL),
        knob_off: plain(p.fg(0.72), 0, PILL),
    }
}

/// Flat faces, thick black outlines, hard shadows.
fn brutal(p: &Paints) -> Look {
    let ink = p.bg.shade(spec::BRUTAL_INK_SHADE);
    let face = p.bg.shade(p.of(spec::BRUTAL_FACE_SHADE));
    let well = p.bg.shade(p.of(spec::NEU_WELL_SHADE));
    // The app fills the screen: its ground is what the popup's panel is.
    let ground = p.bg.shade(p.of(spec::BRUTAL_FACE_SHADE) * 0.6);
    let pop = p.accent.pop(spec::BRUTAL_POP_FILL_LUMINANCE);
    let text = p.fg(0.95);
    let shape = |fill: Rgb, text: u32, width: f64, drop: f64| Shape {
        edge: argb(ink, 1.0),
        edge_width: width as f32,
        drop: drop as f32,
        ..plain(argb(fill, 1.0), text, spec::BRUTAL_RADIUS as f32)
    };
    // Held, it sits down into its shadow.
    let down = |s: Shape| Shape { shift: s.drop, drop: 0.0, ..s };
    // Greyed out, it lies flat: its shadow would show through.
    let off = shape(ground.mix(face, 0.5), p.fg(0.35), 2.0, 0.0);
    let button = shape(face, text, 2.0, spec::BRUTAL_SHADOW_SMALL);
    let talk = shape(face, text, spec::BRUTAL_INK_WIDTH, spec::BRUTAL_SHADOW);
    let main = shape(pop, argb(BLACK, 1.0), spec::BRUTAL_INK_WIDTH, spec::BRUTAL_SHADOW);
    let field = shape(well, text, spec::BRUTAL_INK_WIDTH, 0.0);
    Look {
        dark: p.dark,
        ground: argb(ground, 1.0),
        text,
        dim: p.fg(0.78),
        faint: p.fg(0.6),
        accent: argb(p.accent.pop(p.of(spec::BRUTAL_POP_TEXT_LUMINANCE)), 1.0),
        accent_text: argb(p.readable(ground), 1.0),
        bold: true,
        gap: GAP,
        gap_cards: GAP_CARDS,
        card: shape(face, text, spec::BRUTAL_INK_WIDTH, spec::BRUTAL_SHADOW),
        well: shape(well, text, spec::BRUTAL_INK_WIDTH, spec::BRUTAL_SHADOW),
        field_typing: Shape { edge: argb(p.accent.pop(spec::BRUTAL_POP_FILL_LUMINANCE), 1.0), ..field.clone() },
        field,
        button_down: down(button.clone()),
        chosen: Shape { shift: 0.0, ..shape(pop, argb(BLACK, 1.0), 2.0, 0.0) },
        button,
        button_off: off.clone(),
        talk_down: down(talk.clone()),
        talk,
        talk_off: Shape { edge_width: spec::BRUTAL_INK_WIDTH as f32, ..off.clone() },
        main_down: down(main.clone()),
        main,
        main_off: Shape { edge_width: spec::BRUTAL_INK_WIDTH as f32, ..off },
        track_on: shape(pop, 0, 2.0, 0.0),
        track_off: shape(well, 0, 2.0, 0.0),
        knob_on: shape(face, 0, 2.0, 0.0),
        knob_off: shape(face, 0, 2.0, 0.0),
    }
}

/// Neumorphic: raised out of the ground, or pressed into it. Acrylic: frosted
/// sheets that float over the wallpaper.
fn soft(p: &Paints, glass: bool) -> Look {
    // Acrylic's coats lie over the ground's own tint.
    let coat = |a: f64| ((a - TINT) / (1.0 - TINT)).max(0.0);
    let frost = TINT + (1.0 - TINT) * p.of(spec::ACRYLIC_CARD_COAT);
    let (face, well) = if glass {
        let well = coat((frost + spec::ACRYLIC_WELL_EXTRA).min(0.95));
        (argb(p.bg.shade(p.of(spec::ACRYLIC_FACE_SHADE)), coat(frost)), argb(p.bg.shade(p.of(spec::ACRYLIC_WELL_SHADE)), well))
    } else {
        (argb(p.bg, 1.0), argb(p.bg.shade(p.of(spec::NEU_WELL_SHADE)), 1.0))
    };
    let text = p.fg(0.95);
    let shade = |by, a| argb(p.bg.shade(p.of(by)), p.of(a));
    let raised = |depth: f64, radius: f32, text: u32| Shape {
        soft: true,
        glass,
        dark: if glass { argb(BLACK, p.of(spec::ACRYLIC_DROP_ALPHA)) } else { shade(spec::NEU_SHADOW_DARK_SHADE, spec::NEU_SHADOW_DARK_ALPHA) },
        light: if glass { argb(WHITE, p.of(spec::ACRYLIC_RIM_ALPHA)) } else { shade(spec::NEU_SHADOW_LIGHT_SHADE, spec::NEU_SHADOW_LIGHT_ALPHA) },
        offset: (depth * if glass { spec::ACRYLIC_DROP_OFFSET } else { 1.0 }) as f32,
        blur: (depth * if glass { spec::ACRYLIC_DROP_BLUR } else { spec::NEU_RAISED_BLUR }) as f32,
        convex: if glass { 0.0 } else { p.of(spec::NEU_CONVEX) as f32 },
        ..plain(face, text, radius)
    };
    let sunk = |fill: u32, radius: f32, text: u32| Shape {
        soft: true,
        sunk: true,
        glass,
        dark: if glass { argb(BLACK, p.of(spec::ACRYLIC_INNER_ALPHA)) } else { shade(spec::NEU_INNER_DARK_SHADE, spec::NEU_INNER_DARK_ALPHA) },
        light: if glass { argb(WHITE, p.of(spec::ACRYLIC_RIM_ALPHA)) } else { shade(spec::NEU_INNER_LIGHT_SHADE, spec::NEU_INNER_LIGHT_ALPHA) },
        offset: (spec::DEPTH_INSET * spec::NEU_SUNK_OFFSET) as f32,
        blur: (spec::DEPTH_INSET * spec::NEU_SUNK_BLUR) as f32,
        ..plain(fill, text, radius)
    };
    // In acrylic the visualiser and the text field are sheets, not wells.
    let hollow = |radius: f32| if glass { raised(spec::DEPTH_SMALL, radius, text) } else { sunk(well, radius, text) };
    // (On whichever is harder to read on: acrylic's sheets are lighter than its ground.)
    let accent = argb(p.readable(if glass && p.dark { p.bg.shade(p.of(spec::ACRYLIC_FACE_SHADE)) } else { p.bg }), 1.0);
    let ring = |s: Shape| Shape { edge: argb(p.accent, 0.7), edge_width: 1.5, ..s };
    let (small, large) = (RADIUS_SMALL, RADIUS);
    let off = |s: Shape| Shape { text: p.fg(0.3), dark: s.dark & 0xff_ffff | s.dark >> 26 << 24, light: s.light & 0xff_ffff | s.light >> 26 << 24, ..s };
    let button = raised(spec::DEPTH_SMALL, small, p.fg(0.85));
    let talk = raised(spec::DEPTH_NORMAL, large, text);
    let track = |on: bool| {
        let s = sunk(if on { argb(p.accent, 0.45) } else { well }, PILL, 0);
        Shape { offset: s.offset * 0.6, blur: s.blur * 0.6, ..s }
    };
    Look {
        dark: p.dark,
        ground: argb(p.bg, if glass { TINT } else { 1.0 }),
        text,
        dim: p.fg(0.72),
        faint: p.fg(0.5),
        accent: argb(p.accent, 1.0),
        accent_text: accent,
        bold: false,
        gap: GAP,
        gap_cards: GAP_CARDS,
        card: raised(spec::DEPTH_NORMAL, large, text),
        well: hollow(large),
        field: hollow(small),
        field_typing: ring(hollow(small)),
        button_down: sunk(well, small, text),
        button_off: off(button.clone()),
        button,
        talk_down: sunk(well, large, text),
        talk_off: off(talk.clone()),
        main: Shape { text: accent, ..talk.clone() },
        main_down: sunk(well, large, accent),
        main_off: off(talk.clone()),
        talk,
        // A sheet lifted above the others in acrylic; pressed in otherwise.
        chosen: Shape { text: accent, ..if glass { raised(spec::DEPTH_NORMAL, small, 0) } else { sunk(well, small, 0) } },
        track_on: track(true),
        track_off: track(false),
        knob_on: Shape { fill: argb(p.accent, 1.0), ..raised(2.0, PILL, 0) },
        knob_off: Shape { fill: argb(p.bg.shade(if glass { 0.3 } else { 0.0 }), 1.0), ..raised(2.0, PILL, 0) },
    }
}

/// The shader that draws a soft shape, in Android's language: HyprCustard's,
/// which draws them on the computer too. Its uniforms are the shader's own;
/// `ground` is what the shape's shadows fall on.
#[uniffi::export]
pub fn shader() -> String {
    let theirs = include_str!("../../fsc-app/shaders/neu.frag");
    let (_, rest) = theirs.split_once("layout(std140, binding = 0) uniform buf {").expect("its uniforms");
    let (uniforms, code) = rest.split_once("};").expect("their end");
    let mut ours = String::new();
    for line in uniforms.lines().map(|l| l.split("//").next().unwrap_or("").trim()).filter(|l| !l.is_empty() && !l.contains("qt_")) {
        ours += &format!("uniform {line}\n");
    }
    ours + &code
        .replace("void main()", "half4 main(float2 at)")
        .replace("qt_TexCoord0 * size", "at")
        .replace("gl_FragCoord.xy", "at")
        .replace("fragColor = c * qt_Opacity", "return half4(c)")
}

/// `text` as dots, 5 wide and 7 high: for each letter its rows from the top,
/// the leftmost dot the highest of the five bits.
#[uniffi::export]
pub fn dots(text: &str) -> Vec<Vec<u8>> {
    text.chars().map(|c| fsc_look::dotfont::glyph(c).to_vec()).collect()
}

/// Every letter of it has its dots.
#[uniffi::export]
pub fn draws(text: &str) -> bool {
    fsc_look::dotfont::draws(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const STYLES: [Style; 4] = [Style::Original, Style::Neumorphic, Style::Neubrutalism, Style::Acrylic];

    /// How far a shape's shadows can be seen, above it and below it.
    fn reach(s: &Shape) -> (f32, f32) {
        // (Where a blurred edge has faded to a twentieth.)
        let faded = 1.65 * s.blur;
        let up = if !s.soft || s.sunk { 0.0 } else if s.glass { faded - s.offset } else { faded + s.offset };
        (up, if !s.soft { s.drop } else if s.sunk { 0.0 } else { faded + s.offset })
    }

    #[test]
    fn shadows_dont_run_into_each_other() {
        for style in STYLES {
            for dark in [true, false] {
                let l = look(style, dark, None);
                let smaller = [&l.button, &l.chosen, &l.field];
                let all = smaller.iter().copied().chain([&l.talk, &l.main, &l.card, &l.well]);
                for a in all {
                    for b in smaller {
                        let between = (reach(a).1 + reach(b).0).min(reach(b).1 + reach(a).0);
                        assert!(between <= l.gap, "{style:?}: {between}");
                    }
                }
                assert!(reach(&l.card).0 + reach(&l.card).1 <= l.gap_cards, "{style:?}");
            }
        }
    }

    #[test]
    fn everything_can_be_read() {
        for style in STYLES {
            for dark in [true, false] {
                // The app's own red, and what a wallpaper may give.
                for accent in [None, Some(0xffa8c7fa), Some(0xff0b57d0)] {
                    let l = look(style, dark, accent);
                    let on = |c: u32, over: Rgb| rgb(c).mix(over, f64::from(c >> 24) / 255.0);
                    let ground = rgb(l.ground);
                    for (what, text, least) in [("text", l.text, 7.0), ("dim", l.dim, 4.5), ("accent", l.accent_text, 4.4)] {
                        let c = on(text, ground).contrast(ground);
                        assert!(c >= least, "{style:?} dark {dark} {accent:?}: {what} {c:.1}");
                    }
                    for (what, s) in [("button", &l.button), ("talk", &l.talk), ("main", &l.main), ("main held", &l.main_down), ("chosen", &l.chosen), ("card", &l.card)] {
                        let face = on(s.fill, ground);
                        let c = on(s.text, face).contrast(face);
                        assert!(c >= 4.0, "{style:?} dark {dark} {accent:?}: {what} {c:.1}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_held_button_only_moves_into_its_shadow() {
        for style in STYLES {
            let l = look(style, true, None);
            for (s, down) in [(&l.button, &l.button_down), (&l.talk, &l.talk_down), (&l.main, &l.main_down)] {
                assert_eq!((s.shift, down.shift + down.drop), (0.0, s.drop), "{style:?}");
            }
        }
    }

    /// HyprCustard's shader may change: nothing of Qt's may be left in ours.
    #[test]
    fn the_shader_is_androids() {
        let s = shader();
        for left in ["qt_", "gl_", "layout", "fragColor", "void main", "#version", "mat4"] {
            assert!(!s.contains(left), "{left}:\n{s}");
        }
        for there in ["uniform vec4 shape;", "uniform float outside;", "half4 main(float2 at)", "return half4(c);"] {
            assert!(s.contains(there), "{there}:\n{s}");
        }
    }

    #[test]
    fn letters_have_dots() {
        let d = dots("Hi ");
        assert_eq!((d.len(), d[0].len(), d[0][3]), (3, 7, 0b11111));
        assert_eq!(d[2], [0; 7]);
    }
}
