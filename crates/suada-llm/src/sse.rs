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
/// ```
/// use suada_llm::sse::SseDecoder;
///
/// let mut decoder = SseDecoder::new();
/// decoder.push(b"event: ping\ndata: {\"n\":1}\n\ndata: a\nda");
/// let ev = decoder.next_event().unwrap();
/// assert_eq!((ev.event, ev.data), ("ping", "{\"n\":1}"));
/// assert!(decoder.next_event().is_none()); // the second event is incomplete
/// decoder.push(b"ta: b\n\n");
/// let ev = decoder.next_event().unwrap();
/// assert_eq!((ev.event, ev.data), ("message", "a\nb"));
/// ```
#[derive(Debug, Default)]
pub struct SseDecoder {
    /// Received bytes; `buf[start..]` is not yet consumed.
    buf: Vec<u8>,
    start: usize,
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

impl SseDecoder {
    /// An empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a chunk of the stream.
    pub fn push(&mut self, chunk: &[u8]) {
        if self.start > 0 {
            // Only the unconsumed tail (a partial line) moves.
            self.buf.drain(..self.start);
            self.start = 0;
        }
        self.buf.extend_from_slice(chunk);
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
        let rest = self.buf.get(self.start..)?;
        let offset = rest.iter().position(|&b| b == b'\n' || b == b'\r')?;
        let end = self.start + offset;
        let mut next = end + 1;
        if rest.get(offset) == Some(&b'\r') {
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
            decoder.push(chunk);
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
    fn a_bom_after_the_start_is_data() {
        assert_eq!(
            decode_all(&[b"data: a\n\n\xEF\xBB\xBFdata: b\n\n"]),
            pairs(&[("message", "a")]),
            "a mid-stream BOM is part of a field name, so the line is ignored"
        );
    }
}
