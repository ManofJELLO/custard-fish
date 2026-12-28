//! The code that pairs a phone: which computer to call, a secret that shows
//! the phone was given it, and the relay to use if it isn't one of iroh's.
//! Shown as a QR code.

use anyhow::{Context, Result, bail};
use iroh::{EndpointAddr, EndpointId, RelayUrl};

const PREFIX: &str = "custardfish:0:";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Code {
    pub computer: EndpointId,
    pub secret: [u8; 16],
    pub relay: Option<RelayUrl>,
}

impl Code {
    /// A new secret for this computer.
    pub fn new(computer: EndpointId, relay: Option<RelayUrl>) -> Result<Self> {
        let mut secret = [0; 16];
        getrandom::fill(&mut secret).map_err(|e| anyhow::anyhow!("no random numbers: {e}"))?;
        Ok(Self { computer, secret, relay })
    }

    /// Where to find the computer. (iroh also looks up which relay it's at
    /// now, should that have changed since.)
    pub fn address(&self) -> EndpointAddr {
        let address = EndpointAddr::new(self.computer);
        match &self.relay {
            Some(r) => address.with_relay_url(r.clone()),
            None => address,
        }
    }

    pub fn secret_text(&self) -> String {
        self.secret.iter().map(|b| format!("{b:02x}")).collect()
    }
}

impl std::fmt::Display for Code {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{PREFIX}{}:{}", self.computer, self.secret_text())?;
        self.relay.iter().try_for_each(|r| write!(f, ":{r}"))
    }
}

impl std::str::FromStr for Code {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let rest = s.trim().strip_prefix(PREFIX).context("this isn't a Custard Fish code")?;
        let (computer, secret) = rest.split_once(':').context("the code is cut short")?;
        let (secret, relay) = secret.split_once(':').map_or((secret, None), |(s, r)| (s, Some(r)));
        if secret.len() != 32 || !secret.is_ascii() {
            bail!("the code is cut short");
        }
        let mut bytes = [0; 16];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = u8::from_str_radix(&secret[2 * i..2 * i + 2], 16).context("the code is damaged")?;
        }
        Ok(Self { computer: computer.parse().context("the code is damaged")?, secret: bytes, relay: relay.map(crate::relay).transpose()? })
    }
}

/// Whether two secrets are the same, in the same time wherever they differ.
pub fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_reads_back() {
        for relay in [None, Some("https://relay.example.com"), Some("http://192.168.1.5:3340")] {
            let code = Code::new(iroh::SecretKey::generate().public(), relay.map(|r| crate::relay(r).unwrap())).unwrap();
            assert_eq!(code.to_string().parse::<Code>().unwrap(), code);
            assert_eq!(format!(" {code}\n").parse::<Code>().unwrap(), code);
            assert_eq!(code.address().relay_urls().next(), code.relay.as_ref());
        }
    }

    #[test]
    fn a_damaged_code_is_refused() {
        let text = Code::new(iroh::SecretKey::generate().public(), None).unwrap().to_string();
        for bad in ["", "https://example.com", &text[..text.len() - 1], &text.replace("fish:0", "fish:9"), &format!("{}é", &text[..text.len() - 2]), &format!("{text}:"), &format!("{text}:ftp://example.com")] {
            assert!(bad.parse::<Code>().is_err(), "{bad}");
        }
    }

    #[test]
    fn secrets_compare() {
        assert!(same("ab12", "ab12"));
        assert!(!same("ab12", "ab13"));
        assert!(!same("ab12", "ab1"));
    }
}
