//! SSE decoding cost per event, the inner loop of every streaming call.
//! Run with `cargo bench -p suada-llm`.

// clippy's test exemption covers `#[test]` fns, not benches.
#![expect(clippy::unwrap_used)]

use std::fmt::Write as _;

use divan::{AllocProfiler, Bencher, black_box};
use suada_llm::sse::SseDecoder;

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

/// A realistic Anthropic text stream: `n` text deltas between the framing
/// events.
fn transcript(n: usize) -> Vec<u8> {
    let mut s = String::from(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n\
         event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    );
    for i in 0..n {
        let _ = write!(
            s,
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"token {i} of the answer \"}}}}\n\n"
        );
    }
    s.push_str("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
    s.into_bytes()
}

/// Decodes 1000 delta events delivered in network-sized chunks; divan
/// reports per-iteration time and allocations, so divide by ~1000 for the
/// per-event cost.
#[divan::bench(args = [64, 1024, 16 * 1024])]
fn decode_1000_events(bencher: Bencher<'_, '_>, chunk: usize) {
    let bytes = transcript(1000);
    bencher.bench_local(|| {
        let mut decoder = SseDecoder::new();
        let mut events = 0usize;
        for piece in bytes.chunks(chunk) {
            decoder.push(piece).unwrap();
            while let Some(ev) = decoder.next_event() {
                events += black_box(ev.data.len()) & 1;
            }
        }
        events
    });
}

/// One 4 MiB `data:` line (a huge tool input or a hostile server) in
/// network-sized chunks: must stay linear in the bytes received.
#[divan::bench(args = [1024, 16 * 1024])]
fn decode_one_4mib_line(bencher: Bencher<'_, '_>, chunk: usize) {
    let mut bytes = b"data: ".to_vec();
    bytes.resize(4 << 20, b'x');
    bytes.extend_from_slice(b"\n\n");
    bencher.bench_local(|| {
        let mut decoder = SseDecoder::new();
        let mut len = 0;
        for piece in bytes.chunks(chunk) {
            decoder.push(piece).unwrap();
            while let Some(ev) = decoder.next_event() {
                len += black_box(ev.data.len());
            }
        }
        len
    });
}
