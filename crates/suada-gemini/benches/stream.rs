//! One streamed call, from request build to the last delta, against a
//! server in another thread. The time includes loopback I/O; the
//! allocations are the adapter's and the HTTP client's.
//! Run with `cargo bench -p suada-gemini`.

// clippy's test exemption covers `#[test]` fns, not benches.
#![expect(clippy::unwrap_used)]

use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::net::{TcpListener, TcpStream};

use divan::{AllocProfiler, Bencher, black_box};
use futures_util::StreamExt as _;
use suada_core::{GenerateRequest, LlmProvider as _, Message};
use suada_gemini::Gemini;

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

/// An answer of `n` text chunks, then the finish. Subtract the runs of two
/// sizes for the cost per chunk.
fn transcript(n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        write!(
            s,
            "data: {{\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":\"token {i} \"}}]}},\"index\":0}}],\"modelVersion\":\"gemini-3.8-flash\",\"responseId\":\"r1\"}}\r\n\r\n"
        )
        .unwrap();
    }
    s.push_str("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\"}]},\"finishReason\":\"STOP\",\"index\":0}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":9}}\r\n\r\n");
    s
}

/// Answers every request on one connection with `body`.
fn serve(mut conn: TcpStream, body: &str) {
    let reply = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut buf = [0; 16 * 1024];
    // The request is one small JSON body, so it ends at its last brace.
    let mut last = 0;
    while let Ok(n @ 1..) = conn.read(&mut buf) {
        last = buf.get(n - 1).copied().unwrap_or(last);
        if last == b'}' && conn.write_all(reply.as_bytes()).is_err() {
            return;
        }
    }
}

#[divan::bench(args = [0, 1000])]
fn stream(bencher: Bencher<'_, '_>, chunks: usize) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let body = transcript(chunks);
    // Ends with the process.
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            serve(conn.unwrap(), &body);
        }
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let llm = Gemini::builder()
        .api_key("k")
        .base_url(&url)
        .build()
        .unwrap();
    let messages = [Message::system("You are terse."), Message::user("hi")];
    bencher.bench_local(|| {
        runtime.block_on(async {
            let req = GenerateRequest::new(&messages);
            let mut deltas = llm.stream(&req);
            while let Some(delta) = deltas.next().await {
                black_box(delta.unwrap());
            }
        });
    });
}
