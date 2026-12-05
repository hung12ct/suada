//! Incremental `text/event-stream` decoding, per the WHATWG HTML standard
//! (§9.2 "Server-sent events"), shared by every streaming provider.
//!
//! The decoder is a lending iterator: [`SseDecoder::next_event`] returns an
//! [`SseEvent`] that borrows the decoder's own buffers, so decoding a
//! stream allocates only when a line or an event outgrows every one before
//! it. Callers parse `data` in place and drop the event before asking for
//! the next.

/// One dispatched event. Borrowed from the decoder; valid until the next
/// call to [`SseDecoder::next_event`] or [`SseDecoder::push`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SseEvent<'a> {
    /// The `event:` field, or `"message"` when the event set none.
    pub event: &'a str,
    /// The `data:` lines, joined with `\n`.
    pub data: &'a str,
}

/// Turns arbitrary byte chunks of an event stream into events.
///
/// Feed bytes with [`push`](Self::push) as they arrive, then drain complete
/// events with [`next_event`](Self::next_event) until it returns `None`.
/// Chunk boundaries may fall anywhere, inside a line or between the `\r`
/// and `\n` of a line break.
///
/// `id:` and `retry:` fields are read and ignored: no provider here
/// reconnects a dropped stream. As the standard requires, an event still
/// incomplete when the stream ends is discarded, and invalid UTF-8 decodes
/// as U+FFFD.
///
/// Decoding is linear in the bytes received, however the chunks split a
/// long line. An event may hold at most
/// [`with_max_event_size`](Self::with_max_event_size) bytes (16 MiB by
/// default), so a broken or hostile server cannot grow the buffer without
/// bound.
///
/// ```
/// use suada_llm::sse::SseDecoder;
///
/// let mut decoder = SseDecoder::new();
/// decoder.push(b"event: ping\ndata: {\"n\":1}\n\ndata: a\nda")?;
/// let ev = decoder.next_event().unwrap();
/// assert_eq!((ev.event, ev.data), ("ping", "{\"n\":1}"));
/// assert!(decoder.next_event().is_none()); // the second event is incomplete
/// decoder.push(b"ta: b\n\n")?;
/// let ev = decoder.next_event().unwrap();
/// assert_eq!((ev.event, ev.data), ("message", "a\nb"));
/// # Ok::<(), suada_llm::sse::EventTooLarge>(())
/// ```
#[derive(Debug)]
pub struct SseDecoder {
    /// Received bytes; `buf[start..]` is not yet consumed.
    buf: Vec<u8>,
    start: usize,
    /// `buf[start..scanned]` holds no line break: the next search starts
    /// at `scanned`, so a line split over many chunks is scanned once.
    scanned: usize,
    /// The most bytes one event may span, buffered line and fields.
    max_event: usize,
    /// Fields of the event being assembled.
    event: String,
    data: String,
    /// The previous call returned an event that still borrows the field
    /// buffers; clear them before reading on.
    dispatched: bool,
    /// The last line ended in a `\r` at the very end of the buffer, so a
    /// `\n` opening the next chunk belongs to that line break.
    skip_lf: bool,
    /// Whether the leading byte-order mark has been looked for.
    bom_checked: bool,
}

/// The default for [`SseDecoder::with_max_event_size`].
const DEFAULT_MAX_EVENT: usize = 16 << 20;

impl Default for SseDecoder {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            start: 0,
            scanned: 0,
            max_event: DEFAULT_MAX_EVENT,
            event: String::new(),
            data: String::new(),
            dispatched: false,
            skip_lf: false,
            bom_checked: false,
        }
    }
}

impl SseDecoder {
    /// An empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Caps one event, its pending line and the fields read so far, at
    /// `bytes`.
    #[must_use]
    pub const fn with_max_event_size(mut self, bytes: usize) -> Self {
        self.max_event = bytes;
        self
    }

    /// Appends a chunk of the stream.
    ///
    /// # Errors
    ///
    /// [`EventTooLarge`] when the event being received outgrows the cap:
    /// the stream cannot be decoded further.
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), EventTooLarge> {
        if self.start > 0 {
            // Only the unconsumed tail (a partial line) moves.
            self.buf.drain(..self.start);
            self.scanned = self.scanned.saturating_sub(self.start);
            self.start = 0;
        }
        let pending = self.buf.len() + chunk.len() + self.event.len() + self.data.len();
        if pending > self.max_event {
            return Err(EventTooLarge {
                limit: self.max_event,
            });
        }
        self.buf.extend_from_slice(chunk);
        Ok(())
    }

    /// The next complete event, or `None` until more bytes arrive.
    pub fn next_event(&mut self) -> Option<SseEvent<'_>> {
        if self.dispatched {
            self.event.clear();
            self.data.clear();
            self.dispatched = false;
        }
        self.strip_bom();
        while let Some((line_end, next)) = self.next_line_break() {
            let line = self.start..line_end;
            self.start = next;
            if line.is_empty() {
                if self.data.is_empty() {
                    // A blank line with no data resets the event name only.
                    self.event.clear();
                    continue;
                }
                // Every data line appended a `\n`; the last one is not data.
                self.data.pop();
                self.dispatched = true;
                let event = if self.event.is_empty() {
                    "message"
                } else {
                    &self.event
                };
                return Some(SseEvent {
                    event,
                    data: &self.data,
                });
            }
            let text = String::from_utf8_lossy(self.buf.get(line).unwrap_or_default());
            apply_field(&text, &mut self.event, &mut self.data);
        }
        None
    }

    /// Finds the next line break at or after `start`: the end of the line
    /// and the index just past the break. `None` when no full line is
    /// buffered.
    fn next_line_break(&mut self) -> Option<(usize, usize)> {
        if self.skip_lf && self.start < self.buf.len() {
            self.skip_lf = false;
            if self.buf.get(self.start) == Some(&b'\n') {
                self.start += 1;
            }
        }
        let from = self.scanned.max(self.start);
        let rest = self.buf.get(from..)?;
        let Some(offset) = rest.iter().position(|&b| b == b'\n' || b == b'\r') else {
            self.scanned = self.buf.len();
            return None;
        };
        let end = from + offset;
        let mut next = end + 1;
        if self.buf.get(end) == Some(&b'\r') {
            match self.buf.get(next) {
                Some(b'\n') => next += 1,
                Some(_) => {}
                None => self.skip_lf = true,
            }
        }
        Some((end, next))
    }

    /// Drops a UTF-8 byte-order mark at the very start of the stream.
    fn strip_bom(&mut self) {
        const BOM: &[u8] = b"\xEF\xBB\xBF";
        if self.bom_checked || self.buf.len() < BOM.len() && BOM.starts_with(&self.buf) {
            // Already done, or too few bytes yet to tell.
            return;
        }
        self.bom_checked = true;
        if self.buf.starts_with(BOM) {
            self.start = BOM.len();
        }
    }
}

/// An event outgrew [`SseDecoder::with_max_event_size`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("sse: event exceeds {limit} bytes")]
#[non_exhaustive]
pub struct EventTooLarge {
    /// The cap.
    pub limit: usize,
}

/// Applies one non-empty line to the event being assembled.
fn apply_field(line: &str, event: &mut String, data: &mut String) {
    if line.starts_with(':') {
        return; // comment
    }
    let (field, value) = match line.split_once(':') {
        Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
        None => (line, ""),
    };
    match field {
        "event" => {
            event.clear();
            event.push_str(value);
        }
        "data" => {
            data.push_str(value);
            data.push('\n');
        }
        _ => {} // id, retry, and unknown fields
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_all(chunks: &[&[u8]]) -> Vec<(String, String)> {
        let mut decoder = SseDecoder::new();
        let mut out = Vec::new();
        for chunk in chunks {
            decoder.push(chunk).unwrap();
            while let Some(ev) = decoder.next_event() {
                out.push((ev.event.to_owned(), ev.data.to_owned()));
            }
        }
        out
    }

    fn pairs(events: &[(&str, &str)]) -> Vec<(String, String)> {
        events
            .iter()
            .map(|(e, d)| ((*e).to_owned(), (*d).to_owned()))
            .collect()
    }

    #[test]
    fn decodes_fields_per_the_standard() {
        let stream = b": comment\n\
            event: a\ndata: one\ndata:two\n\n\
            data\n\n\
            id: 7\nretry: 10\nevent: b\nunknown: x\ndata:  spaced\n\n\
            event: dropped\n\n\
            data: after reset\n\n";
        let want = pairs(&[
            ("a", "one\ntwo"),
            ("message", ""),
            ("b", " spaced"),
            ("message", "after reset"),
        ]);
        assert_eq!(decode_all(&[stream]), want);
    }

    #[test]
    fn every_split_point_decodes_the_same() {
        let stream: &[u8] =
            b"\xEF\xBB\xBFevent: x\r\ndata: caf\xC3\xA9\r\n\r\ndata: y\rdata: z\r\rdata: w\n\n";
        let want = pairs(&[("x", "café"), ("message", "y\nz"), ("message", "w")]);
        assert_eq!(decode_all(&[stream]), want);
        for split in 0..=stream.len() {
            let (a, b) = stream.split_at(split);
            assert_eq!(decode_all(&[a, b]), want, "split at {split}");
        }
        let bytes: Vec<&[u8]> = stream.chunks(1).collect();
        assert_eq!(decode_all(&bytes), want, "byte at a time");
    }

    #[test]
    fn incomplete_trailing_event_is_not_dispatched() {
        assert_eq!(
            decode_all(&[b"data: a\n\ndata: b\n"]),
            pairs(&[("message", "a")])
        );
    }

    #[test]
    fn invalid_utf8_decodes_lossily() {
        assert_eq!(
            decode_all(&[b"data: \xFF\n\n"]),
            pairs(&[("message", "\u{FFFD}")])
        );
    }

    #[test]
    fn an_event_past_the_cap_is_refused() {
        let mut decoder = SseDecoder::new().with_max_event_size(16);
        decoder.push(b"data: 0123456789").unwrap();
        assert!(decoder.next_event().is_none());
        assert_eq!(decoder.push(b"abcdef\n"), Err(EventTooLarge { limit: 16 }));
        // Small events keep flowing under the cap.
        let mut decoder = SseDecoder::new().with_max_event_size(16);
        for _ in 0..100 {
            decoder.push(b"data: ok\n\n").unwrap();
            assert_eq!(decoder.next_event().map(|e| e.data), Some("ok"));
        }
    }

    #[test]
    fn a_line_split_into_many_chunks_is_scanned_once() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"data: ").unwrap();
        for _ in 0..1000 {
            decoder.push(b"x").unwrap();
            assert!(decoder.next_event().is_none());
            // Everything buffered has been searched for a line break.
            assert_eq!(decoder.scanned, decoder.buf.len());
        }
        decoder.push(b"\r").unwrap();
        decoder.push(b"\n\r\n").unwrap();
        assert_eq!(decoder.next_event().map(|e| e.data.len()), Some(1000));
    }

    #[test]
    fn a_bom_after_the_start_is_data() {
        assert_eq!(
            decode_all(&[b"data: a\n\n\xEF\xBB\xBFdata: b\n\n"]),
            pairs(&[("message", "a")]),
            "a mid-stream BOM is part of a field name, so the line is ignored"
        );
    }
}
