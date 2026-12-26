//! What the tools do alike with a response, or the lack of one.

use std::io::{self, Write};
use std::time::Duration;

use flate2::write::GzDecoder;
use reqwest::Response;
use reqwest::header::CONTENT_ENCODING;
use suada_tools::ToolError;

#[cfg(feature = "_net")]
use crate::egress::Refused;

/// How the tools name themselves to a server, unless told otherwise.
#[cfg(feature = "_net")]
pub(crate) const AGENT: &str = concat!(
    "Mozilla/5.0 (compatible; suada/",
    env!("CARGO_PKG_VERSION"),
    ")"
);

/// What was read of a body.
pub(crate) struct Read {
    /// Its start, up to a limit.
    pub bytes: Vec<u8>,
    /// There was more.
    pub is_cut: bool,
    /// It could not be decompressed.
    pub is_damaged: bool,
}

impl Read {
    /// The bytes, and whether there were more.
    #[cfg(any(feature = "read-url", feature = "web-search"))]
    pub(crate) fn undamaged(self, tool: &str) -> Result<(Vec<u8>, bool), ToolError> {
        if self.is_damaged {
            return Err(ToolError::other(format!(
                "{tool}: the compressed body is damaged"
            )));
        }
        Ok((self.bytes, self.is_cut))
    }
}

/// Reads a body, up to `max` bytes once decompressed. `tool` and `timeout`
/// are for the error.
pub(crate) async fn read_body(
    mut response: Response,
    max: usize,
    tool: &str,
    timeout: Duration,
) -> Result<Read, ToolError> {
    let encoding = response.headers().get(CONTENT_ENCODING);
    let is_gzip = encoding.is_some_and(|encoding| {
        let encoding = encoding.as_bytes();
        encoding.eq_ignore_ascii_case(b"gzip") || encoding.eq_ignore_ascii_case(b"x-gzip")
    });
    let start = Start {
        bytes: Vec::new(),
        max,
        is_full: false,
    };
    // Decompressed here: reqwest's own switch would be on for every client
    // in the program, those of the providers' streams included.
    let mut body = if is_gzip {
        Body::Gzip(Gzip::new(start))
    } else {
        Body::Plain(start)
    };
    let mut written = Ok(());
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| failure(tool, err, timeout))?
    {
        written = match &mut body {
            Body::Plain(start) => start.write_all(&chunk),
            Body::Gzip(gzip) => gzip.write(&chunk),
        };
        if written.is_err() {
            break;
        }
    }
    if let Body::Gzip(gzip) = &mut body
        && written.is_ok()
    {
        written = gzip.finish();
    }
    let start = match &mut body {
        Body::Plain(start) => start,
        Body::Gzip(gzip) => gzip.member.get_mut(),
    };
    Ok(Read {
        bytes: std::mem::take(&mut start.bytes),
        is_cut: start.is_full,
        // What is full fails too.
        is_damaged: written.is_err() && !start.is_full,
    })
}

enum Body {
    Plain(Start),
    Gzip(Gzip),
}

/// Decompresses the members of a gzip body, and passes over what follows
/// them, as `gzip` and browsers do: some servers pad.
struct Gzip {
    member: Box<GzDecoder<Start>>,
    is_empty: bool,
    /// A member came to its end.
    has_whole: bool,
    /// Past the last member.
    is_over: bool,
}

impl Gzip {
    fn new(start: Start) -> Self {
        Self {
            member: Box::new(GzDecoder::new(start)),
            is_empty: true,
            has_whole: false,
            is_over: false,
        }
    }

    fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        self.is_empty &= bytes.is_empty();
        while !bytes.is_empty() && !self.is_over {
            match self.member.write(bytes) {
                // It takes no more: its end was before.
                Ok(0) => {
                    self.member.try_finish()?;
                    let start = std::mem::take(self.member.get_mut());
                    *self.member = GzDecoder::new(start);
                    self.has_whole = true;
                }
                Ok(used) => bytes = bytes.get(used..).unwrap_or_default(),
                Err(_) if self.is_past_end() => self.is_over = true,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Whether no other member began after a whole one.
    fn is_past_end(&self) -> bool {
        self.has_whole && self.member.header().is_none()
    }

    fn finish(&mut self) -> io::Result<()> {
        if self.is_empty || self.is_past_end() {
            return Ok(());
        }
        self.member.try_finish()
    }
}

/// Keeps the first `max` bytes written, and fails at the next one, so that
/// a small body cannot grow without end when decompressed.
#[derive(Default)]
struct Start {
    bytes: Vec<u8>,
    max: usize,
    is_full: bool,
}

impl Write for Start {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let room = self.max - self.bytes.len();
        let fits = bytes.get(..room).unwrap_or(bytes);
        self.bytes.extend_from_slice(fits);
        if fits.is_empty() && !bytes.is_empty() {
            self.is_full = true;
            return Err(io::ErrorKind::StorageFull.into());
        }
        Ok(fits.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// What to tell the model of a request that got no answer, or half of one.
pub(crate) fn failure(tool: &str, err: reqwest::Error, timeout: Duration) -> ToolError {
    #[cfg(feature = "_net")]
    if let Some(refused) = refusal(&err) {
        let message = format!("{tool}: not requested: {refused}");
        return match refused {
            // A wrong name, or the network: it cannot be told which.
            Refused::Unresolved => ToolError::other(message),
            _ => ToolError::user(message),
        };
    }
    // The URL may hold what should not be in a log.
    let err = err.without_url();
    if err.is_connect() {
        ToolError::transient(format!(
            "{tool}: could not connect to the host, or its certificate was refused"
        ))
    } else if err.is_timeout() {
        ToolError::timeout(&format!("{tool} request"), timeout)
    } else if err.is_builder() {
        ToolError::permanent(format!("{tool}: the request cannot be sent as configured"))
    } else if err.is_redirect() {
        ToolError::permanent(format!("{tool}: too many redirects"))
    } else {
        // Not "transient": the request may have been carried out.
        ToolError::other(format!("{tool}: the connection failed during the request"))
    }
    .with_source(err)
}

/// The [`Refused`] under an error of the client,
/// from its resolver or its redirect policy.
#[cfg(feature = "_net")]
fn refusal(err: &reqwest::Error) -> Option<Refused> {
    let mut cause = std::error::Error::source(err);
    while let Some(err) = cause {
        if let Some(refused) = err.downcast_ref() {
            return Some(*refused);
        }
        cause = err.source();
    }
    None
}

/// The charset a `Content-Type` names.
#[cfg(feature = "_net")]
pub(crate) fn charset(content_type: &str) -> Option<&'static encoding_rs::Encoding> {
    content_type.split(';').skip(1).find_map(|param| {
        let (name, value) = param.split_once('=')?;
        let label = value.trim().trim_matches(['"', '\'']);
        name.trim()
            .eq_ignore_ascii_case("charset")
            .then(|| encoding_rs::Encoding::for_label(label.as_bytes()))?
    })
}

/// [`decode`]s what must be text to be of use: `None` for bytes with a NUL,
/// which no text has.
#[cfg(feature = "_net")]
pub(crate) fn decode_text(
    bytes: Vec<u8>,
    charset: Option<&'static encoding_rs::Encoding>,
    cut: bool,
) -> Option<String> {
    decode(bytes, charset, cut).filter(|text| !text.contains('\0'))
}

/// `bytes` as text: by `charset`, or a byte order mark, or as UTF-8. `None`
/// when they are neither. `cut` says the end is missing, so a character may
/// be cut in two there.
#[cfg(feature = "_net")]
pub(crate) fn decode(
    bytes: Vec<u8>,
    charset: Option<&'static encoding_rs::Encoding>,
    cut: bool,
) -> Option<String> {
    let marked = encoding_rs::Encoding::for_bom(&bytes).map(|(encoding, _)| encoding);
    if let Some(encoding) = marked.or(charset) {
        let (text, _, _) = encoding.decode(&bytes);
        let mut text = text.into_owned();
        if cut && text.ends_with(char::REPLACEMENT_CHARACTER) {
            text.pop();
        }
        return Some(text);
    }
    match String::from_utf8(bytes) {
        Ok(text) => Some(text),
        Err(err) => {
            let whole = err.utf8_error().valid_up_to();
            if !cut || err.utf8_error().error_len().is_some() {
                return None;
            }
            let mut bytes = err.into_bytes();
            bytes.truncate(whole);
            String::from_utf8(bytes).ok()
        }
    }
}

#[cfg(all(test, feature = "_net"))]
mod tests {
    use super::*;

    #[test]
    fn text_is_read_in_its_charset() {
        let latin = charset("text/html; Charset=\"ISO-8859-1\"");
        assert_eq!(
            decode(b"caf\xe9".to_vec(), latin, false).as_deref(),
            Some("café")
        );
        assert!(charset("text/html; charset=klingon").is_none());
        assert!(charset("text/html").is_none());
        let utf16 = b"\xff\xfeh\0i\0".to_vec();
        assert_eq!(decode(utf16, None, false).as_deref(), Some("hi"));
        assert_eq!(decode(b"\x89PNG\r\n".to_vec(), None, false), None);
    }

    #[test]
    fn a_character_cut_in_two_is_left_out() {
        let half = "xin chào".as_bytes()[..7].to_vec();
        assert_eq!(half.last(), Some(&0xc3));
        assert_eq!(decode(half.clone(), None, true).as_deref(), Some("xin ch"));
        let utf8 = charset("a/b;charset=utf-8");
        assert_eq!(decode(half.clone(), utf8, true).as_deref(), Some("xin ch"));
        assert_eq!(decode(half, None, false), None, "not cut, so not text");
    }
}
