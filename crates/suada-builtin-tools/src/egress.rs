//! Where the tools' requests may go: [`Egress`].

use std::collections::HashSet;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;
use reqwest::{Client, Url};
use url::Host;

use crate::Error;

/// Where a tool's requests may go.
///
/// ```
/// use suada_builtin_tools::Egress;
///
/// let anywhere_public = Egress::public();
/// let own_apis = Egress::only(["api.example.com", "10.0.0.7"])?;
/// # Ok::<(), suada_builtin_tools::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Egress(Reach);

#[derive(Debug, Clone)]
enum Reach {
    Public,
    Only(Arc<HashSet<Host>>),
}

impl Egress {
    /// Any host on the public internet; see [`is_public`]. A name is refused
    /// when any address it resolves to is not public.
    pub const fn public() -> Self {
        Self(Reach::Public)
    }

    /// Only these hosts, at any port: names, matched whole and without
    /// regard to case, or IP addresses. They may be on a private network,
    /// since you named them.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidHost`] for an entry that would match nothing, such as
    /// a URL or `*.example.com`.
    pub fn only(hosts: impl IntoIterator<Item = impl AsRef<str>>) -> Result<Self, Error> {
        let hosts = hosts
            .into_iter()
            .map(|host| parse_host(host.as_ref()))
            .collect::<Result<_, _>>()?;
        Ok(Self(Reach::Only(Arc::new(hosts))))
    }

    /// Whether a request for `url` may be made, as far as can be said before
    /// its host is resolved.
    pub(crate) fn check(&self, url: &Url) -> Result<(), Refused> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(Refused::Scheme);
        }
        let host = url.host().ok_or(Refused::Scheme)?;
        match &self.0 {
            Reach::Public => match host {
                Host::Ipv4(ip) if !is_public(ip.into()) => Err(Refused::NotPublic),
                Host::Ipv6(ip) if !is_public(ip.into()) => Err(Refused::NotPublic),
                _ => Ok(()),
            },
            Reach::Only(hosts) if hosts.contains(&without_dot(host.to_owned())) => Ok(()),
            Reach::Only(_) => Err(Refused::NotListed),
        }
    }

    /// A client that cannot leave these bounds by the name of a host.
    /// `redirects` must keep it in them by its URL ([`check`](Self::check)).
    pub(crate) fn client(&self, redirects: Policy) -> Result<Client, Error> {
        let names = Names {
            only_public: matches!(self.0, Reach::Public),
        };
        Client::builder()
            .redirect(redirects)
            // Through a proxy only the proxy's address would be checked.
            .no_proxy()
            // The URL before a redirect is not the next host's business.
            .referer(false)
            .dns_resolver(Arc::new(names))
            .build()
            .map_err(Error::Client)
    }
}

fn parse_host(entry: &str) -> Result<Host, Error> {
    // `Host::parse` wants brackets around an IPv6 address.
    if let Ok(ip) = entry.parse::<Ipv6Addr>() {
        return Ok(Host::Ipv6(ip));
    }
    let invalid = || Error::InvalidHost(entry.to_owned());
    let host = without_dot(Host::parse(entry).map_err(|_| invalid())?);
    let matches_nothing = match &host {
        // A wildcard, or an empty part.
        Host::Domain(name) => name.contains('*') || name.split('.').any(str::is_empty),
        // `10.0.0` is read as 10.0.0.0, which is hardly what was meant.
        Host::Ipv4(_) => {
            let ip = entry.strip_suffix('.').unwrap_or(entry);
            ip.parse::<Ipv4Addr>().is_err()
        }
        Host::Ipv6(_) => false,
    };
    if matches_nothing {
        return Err(invalid());
    }
    Ok(host)
}

/// `example.com.` is `example.com`.
fn without_dot(host: Host) -> Host {
    match host {
        Host::Domain(mut name) => {
            if name.ends_with('.') {
                name.pop();
            }
            Host::Domain(name)
        }
        ip => ip,
    }
}

/// Why a request was not made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refused {
    Scheme,
    NotPublic,
    NotListed,
    Unresolved,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Scheme => "only http and https URLs are allowed",
            // Not which address: that would map the network for the model.
            Self::NotPublic => "its host is not on the public internet",
            Self::NotListed => "its host is not one this tool may call",
            Self::Unresolved => "its host name could not be resolved",
        })
    }
}

impl std::error::Error for Refused {}

/// Resolves names as the system does. The connection is made to the
/// addresses given here, so what was checked is what is dialed.
struct Names {
    only_public: bool,
}

impl Resolve for Names {
    fn resolve(&self, name: Name) -> Resolving {
        let only_public = self.only_public;
        Box::pin(async move {
            // The port is set by the caller.
            let found = tokio::net::lookup_host((name.as_str(), 0))
                .await
                .map_err(|_| Refused::Unresolved)?
                .collect();
            let addrs = if only_public { vet(found)? } else { found };
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}

/// Refuses a name with any address that is not public: which of them is
/// dialed is not ours to say.
fn vet(found: Vec<SocketAddr>) -> Result<Vec<SocketAddr>, Refused> {
    if found.iter().all(|addr| is_public(addr.ip())) {
        Ok(found)
    } else {
        Err(Refused::NotPublic)
    }
}

/// Whether `ip` is an address of the public internet: not of this machine, a
/// private network, a cloud's metadata service, nor reserved. An IPv6
/// address that stands for an IPv4 one (mapped, or NAT64's well-known
/// prefix) is judged by that one.
///
/// ```
/// use suada_builtin_tools::is_public;
///
/// assert!(is_public("93.184.216.34".parse()?));
/// assert!(!is_public("169.254.169.254".parse()?));
/// # Ok::<(), std::net::AddrParseError>(())
/// ```
pub fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => !SPECIAL_V4
            .iter()
            .any(|&(net, len)| (ip.to_bits() ^ u32::from_be_bytes(net)).leading_zeros() >= len),
        IpAddr::V6(ip) => match ip.segments() {
            [0, 0, 0, 0, 0, 0xffff, hi, lo] | [0x64, 0xff9b, 0, 0, 0, 0, hi, lo] => {
                let bits = (u32::from(hi) << 16) | u32::from(lo);
                is_public(Ipv4Addr::from_bits(bits).into())
            }
            // Global unicast, the one block public addresses are given from:
            // whatever is made special outside it is refused too.
            [first, ..] => {
                first & 0xe000 == 0x2000
                    && !SPECIAL_V6
                        .iter()
                        .any(|&(net, len)| (ip.to_bits() ^ net.to_bits()).leading_zeros() >= len)
            }
        },
    }
}

/// Blocks that are not public, by IANA's registry of special-purpose
/// addresses.
const SPECIAL_V4: [([u8; 4], u32); 16] = [
    ([0, 0, 0, 0], 8),        // "this" network
    ([10, 0, 0, 0], 8),       // private
    ([100, 64, 0, 0], 10),    // shared by carriers' NAT
    ([127, 0, 0, 0], 8),      // loopback
    ([168, 63, 129, 16], 32), // Azure's host agent, in public space
    ([169, 254, 0, 0], 16),   // link-local, clouds' metadata
    ([172, 16, 0, 0], 12),    // private
    ([192, 0, 0, 0], 24),     // protocol assignments
    ([192, 0, 2, 0], 24),     // documentation
    ([192, 88, 99, 0], 24),   // 6to4 relays, deprecated
    ([192, 168, 0, 0], 16),   // private
    ([198, 18, 0, 0], 15),    // benchmarking
    ([198, 51, 100, 0], 24),  // documentation
    ([203, 0, 113, 0], 24),   // documentation
    ([224, 0, 0, 0], 4),      // multicast
    ([240, 0, 0, 0], 4),      // reserved, broadcast
];

/// The same within global unicast (`2000::/3`).
const SPECIAL_V6: [(Ipv6Addr, u32); 4] = [
    // Protocol assignments, Teredo among them.
    (Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0), 23),
    // Documentation.
    (Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 0), 32),
    // 6to4, which holds an IPv4 address.
    (Ipv6Addr::new(0x2002, 0, 0, 0, 0, 0, 0, 0), 16),
    // Documentation.
    (Ipv6Addr::new(0x3fff, 0, 0, 0, 0, 0, 0, 0), 20),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn url(text: &str) -> Url {
        text.parse().unwrap()
    }

    #[test]
    fn only_addresses_of_the_public_internet_are_public() {
        // The first half is what Go's guard refuses; the second what it lets
        // through (logged to its backlog).
        let refused = [
            "0.0.0.0",
            "10.0.0.1",
            "100.64.0.1",
            "100.100.100.200",
            "127.0.0.1",
            "127.255.255.254",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.255",
            "192.0.2.1",
            "192.168.1.1",
            "198.51.100.7",
            "203.0.113.9",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "fc00::1",
            "fd00:ec2::254",
            "fe80::1",
            // Not in Go.
            "168.63.129.16",
            "192.0.0.192",
            "192.88.99.1",
            "198.18.0.1",
            "198.19.255.255",
            "::127.0.0.1",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b:1::a00:1",
            "100::1",
            "2001::1",
            "2001:db8::1",
            "2002:a9fe:a9fe::",
            "3fff::1",
            "5f00::1",
            "fec0::1",
            "ff02::1",
        ];
        for ip in refused {
            assert!(!is_public(ip.parse().unwrap()), "{ip}");
        }
        let public = [
            "1.1.1.1",
            "93.184.216.34",
            "100.63.255.255",
            "100.128.0.1",
            "168.63.129.17",
            "172.15.0.1",
            "172.32.0.1",
            "192.0.1.1",
            "198.17.0.1",
            "198.20.0.1",
            "223.255.255.255",
            "::ffff:1.1.1.1",
            "64:ff9b::101:101",
            "2001:200::1",
            "2606:4700:4700::1111",
            "2a00:1450:4001:81b::200e",
        ];
        for ip in public {
            assert!(is_public(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn urls_are_judged_by_the_address_they_mean() {
        let egress = Egress::public();
        for refused in [
            "http://127.0.0.1/",
            "http://2130706433/",
            "http://0x7f.1/",
            "http://0177.0.0.1/",
            "http://[::1]/",
            "http://[::ffff:10.0.0.1]/",
            "http://user@169.254.169.254/latest/meta-data",
        ] {
            assert_eq!(egress.check(&url(refused)), Err(Refused::NotPublic));
        }
        for scheme in ["ftp://example.com/", "file:///etc/passwd", "data:,x"] {
            assert_eq!(egress.check(&url(scheme)), Err(Refused::Scheme));
        }
        assert_eq!(egress.check(&url("https://example.com/")), Ok(()));
    }

    #[test]
    fn a_name_is_refused_for_any_private_address() {
        let addrs = |all: [&str; 2]| {
            all.map(|ip| SocketAddr::new(ip.parse().unwrap(), 0))
                .to_vec()
        };
        for mixed in [["1.1.1.1", "10.0.0.1"], ["::1", "2606:4700::1"]] {
            assert_eq!(vet(addrs(mixed)), Err(Refused::NotPublic), "{mixed:?}");
        }
        assert!(vet(addrs(["1.1.1.1", "2606:4700::1"])).is_ok());
    }

    #[test]
    fn a_list_is_matched_by_whole_hosts() {
        let egress = Egress::only([
            "API.example.com",
            "10.0.0.7",
            "::1",
            "[fd00::1]",
            "dotted.org.",
            "10.0.0.7.",
        ])
        .unwrap();
        for ok in [
            "https://api.EXAMPLE.com:8443/x",
            "https://api.example.com./",
            "https://dotted.org/",
            "http://10.0.0.7/",
            "http://10.0.0.7/",
            "http://[::1]:80/",
            "http://[fd00::1]/",
        ] {
            assert_eq!(egress.check(&url(ok)), Ok(()), "{ok}");
        }
        for refused in [
            "https://example.com/",
            "https://evil.api.example.com/",
            "https://api.example.com.evil.org/",
            "https://api.example.com@evil.org/",
            "http://10.0.0.8/",
        ] {
            assert_eq!(egress.check(&url(refused)), Err(Refused::NotListed));
        }
        let nothing = Egress::only([""; 0]).unwrap();
        assert!(nothing.check(&url("https://example.com/")).is_err());
    }

    #[test]
    fn an_entry_that_would_match_nothing_is_an_error() {
        for entry in [
            "https://example.com",
            "example.com:443",
            "a/b",
            "*.example.com",
            "*",
            ".example.com",
            "a..b",
            "10.0.0",
            "",
        ] {
            assert!(
                matches!(Egress::only([entry]), Err(Error::InvalidHost(e)) if e == entry),
                "{entry}"
            );
        }
    }
}
