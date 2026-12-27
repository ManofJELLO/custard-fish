//! Colours. Foreground, background and accent come from the desktop's Qt
//! palette (qt6ct on Hyprland, the system's on Windows and macOS) and its
//! accent; the built-in monochrome palette is only the fallback. The accent
//! is used only for state.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Dark,
    Light,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rgb(pub f64, pub f64, pub f64);

impl Rgb {
    pub fn from_hex(s: &str) -> Option<Rgb> {
        let s = s.trim().trim_start_matches('#');
        if s.len() != 6 {
            return None;
        }
        let n = u32::from_str_radix(s, 16).ok()?;
        Some(Rgb(
            ((n >> 16) & 0xff) as f64 / 255.0,
            ((n >> 8) & 0xff) as f64 / 255.0,
            (n & 0xff) as f64 / 255.0,
        ))
    }

    pub fn bytes(self) -> [u8; 3] {
        [(self.0 * 255.0) as u8, (self.1 * 255.0) as u8, (self.2 * 255.0) as u8]
    }
}

pub const NOTHING_RED: Rgb = Rgb(0xD7 as f64 / 255.0, 0x19 as f64 / 255.0, 0x21 as f64 / 255.0);

impl Rgb {
    /// Relative luminance, 0 (black) to 1 (white).
    pub fn luma(self) -> f64 {
        0.2126 * self.0 + 0.7152 * self.1 + 0.0722 * self.2
    }

    /// `amount` of `self` over `other`: 1 is all `self`, 0 all `other`.
    pub fn mix(self, other: Rgb, amount: f64) -> Rgb {
        let m = |a: f64, b: f64| a * amount + b * (1.0 - amount);
        Rgb(m(self.0, other.0), m(self.1, other.1), m(self.2, other.2))
    }

    /// Toward white (positive `amount`) or black (negative), as
    /// HyprCustard's styles shade a background.
    pub fn shade(self, amount: f64) -> Rgb {
        if amount >= 0.0 { Rgb(1.0, 1.0, 1.0).mix(self, amount) } else { Rgb(0.0, 0.0, 0.0).mix(self, -amount) }
    }

    /// Dark or light as HyprCustard decides it, so that the same of each pair
    /// of its numbers is picked.
    pub fn is_dark(self) -> bool {
        0.299 * self.0 + 0.587 * self.1 + 0.114 * self.2 < 0.5
    }

    /// Relative luminance as contrast is reckoned with (WCAG).
    pub fn luminance(self) -> f64 {
        let lin = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        0.2126 * lin(self.0) + 0.7152 * lin(self.1) + 0.0722 * lin(self.2)
    }

    /// Between the two, 1 to 21.
    pub fn contrast(self, other: Rgb) -> f64 {
        let (a, b) = (self.luminance(), other.luminance());
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// The same hue at full strength and this luminance, as neubrutalism has
    /// an accent (Look.qml's `_pop`).
    pub fn pop(self, luminance: f64) -> Rgb {
        let (h, s, _) = self.hsl();
        let s = if s < 0.08 { s } else { s.max(crate::spec::BRUTAL_POP_SATURATION) };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..18 {
            let mid = (lo + hi) / 2.0;
            if Rgb::from_hsl(h, s, mid).luminance() < luminance { lo = mid } else { hi = mid }
        }
        Rgb::from_hsl(h, s, (lo + hi) / 2.0)
    }

    /// Hue, saturation and lightness, each 0 to 1.
    fn hsl(self) -> (f64, f64, f64) {
        let Rgb(r, g, b) = self;
        let (max, min) = (r.max(g).max(b), r.min(g).min(b));
        let (l, d) = ((max + min) / 2.0, max - min);
        if d == 0.0 {
            return (0.0, 0.0, l);
        }
        let h = if max == r { ((g - b) / d).rem_euclid(6.0) } else if max == g { (b - r) / d + 2.0 } else { (r - g) / d + 4.0 };
        (h / 6.0, d / (1.0 - (2.0 * l - 1.0).abs()), l)
    }

    fn from_hsl(h: f64, s: f64, l: f64) -> Rgb {
        let a = s * l.min(1.0 - l);
        let f = |n: f64| {
            let k = (n + h * 12.0) % 12.0;
            l - a * (k - 3.0).min(9.0 - k).clamp(-1.0, 1.0)
        };
        Rgb(f(0.0), f(8.0), f(4.0))
    }

    /// `#rrggbb`.
    pub fn hex(self) -> String {
        let [r, g, b] = self.bytes();
        format!("#{r:02x}{g:02x}{b:02x}")
    }
}

/// The desktop's colours, as its toolkit palette has them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SystemColors {
    pub bg: Option<Rgb>,
    pub fg: Option<Rgb>,
    pub accent: Option<Rgb>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Palette {
    pub mode: ThemeMode,
    /// Text, lit dots, icon.
    pub fg: Rgb,
    /// Panel tint (opacity is decided per region by the panel).
    pub bg: Rgb,
    pub accent: Rgb,
    pub error: Rgb,
}

impl Palette {
    pub fn new(mode: ThemeMode, accent: Rgb) -> Self {
        match mode {
            ThemeMode::Dark => Palette {
                mode,
                fg: Rgb(0.96, 0.96, 0.96),
                bg: Rgb(0.03, 0.03, 0.03),
                accent,
                error: NOTHING_RED,
            },
            ThemeMode::Light => Palette {
                mode,
                fg: Rgb(0.05, 0.05, 0.05),
                bg: Rgb(0.95, 0.95, 0.94),
                accent,
                error: NOTHING_RED,
            },
        }
    }

    /// Colours from the desktop's palette. `accent`: the desktop's or the
    /// configured accent; `None` falls back to the palette's own.
    /// `fallback` is used for anything the palette doesn't give.
    pub fn from_system(sys: SystemColors, accent: Option<Rgb>, fallback: ThemeMode) -> Palette {
        let base = Palette::new(fallback, accent.unwrap_or(NOTHING_RED));
        let (bg, fg) = match (sys.bg, sys.fg) {
            (Some(bg), Some(fg)) => (bg, fg),
            // Half a theme would risk unreadable text: all or nothing.
            _ => (base.bg, base.fg),
        };
        let accent = accent.or(sys.accent).unwrap_or(base.accent);
        // No toolkit palette has an error colour.
        let error = base.error;
        let mode = if bg.luma() < 0.5 { ThemeMode::Dark } else { ThemeMode::Light };
        Palette { mode, fg, bg, accent, error }
    }

    /// What goes on the accent: dark text on a light accent, white otherwise.
    pub fn on_accent(&self) -> Rgb {
        if self.accent.luma() > 0.6 { Rgb(0.067, 0.067, 0.067) } else { Rgb(1.0, 1.0, 1.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_accent_at_full_strength_keeps_its_hue() {
        let red = NOTHING_RED.pop(0.42);
        assert!((red.luminance() - 0.42).abs() < 0.001, "{red:?}");
        assert!(red.0 > red.1 && (red.1 - red.2).abs() < 0.1, "{red:?}");
        let grey = Rgb(0.5, 0.5, 0.5).pop(0.1);
        assert!((grey.0 - grey.1).abs() < 1e-9 && (grey.1 - grey.2).abs() < 1e-9);
        let blue = Rgb::from_hsl(0.6, 0.7, 0.4);
        let (h, s, l) = blue.hsl();
        assert!((h - 0.6).abs() < 1e-9 && (s - 0.7).abs() < 1e-9 && (l - 0.4).abs() < 1e-9);
        assert!((Rgb(1.0, 1.0, 1.0).contrast(Rgb(0.0, 0.0, 0.0)) - 21.0).abs() < 1e-6);
    }

    #[test]
    fn palette_from_system() {
        let sys = SystemColors { bg: Some(Rgb(1.0, 1.0, 1.0)), fg: Some(Rgb(0.0, 0.0, 0.0)), accent: Some(Rgb(0.0, 0.0, 1.0)) };
        let p = Palette::from_system(sys, None, ThemeMode::Dark);
        assert_eq!(p.mode, ThemeMode::Light);
        assert_eq!(p.accent, Rgb(0.0, 0.0, 1.0));
        // A pinned or desktop accent wins over the palette's.
        assert_eq!(Palette::from_system(sys, Some(NOTHING_RED), ThemeMode::Dark).accent, NOTHING_RED);
        // Half a palette: the fallback's colours, all of them.
        let half = SystemColors { bg: Some(Rgb(1.0, 1.0, 1.0)), ..Default::default() };
        let p = Palette::from_system(half, None, ThemeMode::Dark);
        assert_eq!((p.bg, p.mode), (Palette::new(ThemeMode::Dark, NOTHING_RED).bg, ThemeMode::Dark));
        assert_eq!(Rgb(0.0, 0.5, 1.0).hex(), "#007fff");
    }
}
