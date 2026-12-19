//! One streamed call through each API, from request build to the last
//! delta, against a server in another thread. The time includes loopback
//! I/O; the allocations are the adapter's and the HTTP client's.
//! Run with `cargo bench -p suada-openai`.

// clippy's test exemption covers `#[test]` fns, not benches.
#![expect(clippy::unwrap_used)]

use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::net::{TcpListener, TcpStream};

use divan::{AllocProfiler, Bencher, black_box};
use futures_util::StreamExt as _;
use suada_core::{GenerateRequest, LlmProvider as _, Message};
use suada_openai::{Api, OpenAi};

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

/// An answer of `n` text deltas. Subtract the runs of two sizes for the cost
/// per event.
fn transcript(api: Api, n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        match api {
            Api::ChatCompletions => write!(
                s,
                "data: {{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"token {i} \"}},\"finish_reason\":null}}]}}\n\n"
            ),
            _ => write!(
                s,
                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"token {i} \"}}\n\n"
            ),
        }
        .unwrap();
    }
    s.push_str(match api {
        Api::ChatCompletions => "data: [DONE]\n\n",
        _ => "data: {\"type\":\"response.completed\",\"response\":{}}\n\n",
    });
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

fn run(bencher: Bencher<'_, '_>, api: Api, n: usize) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let body = transcript(api, n);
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
    let llm = OpenAi::compat("bench", url).model("m").api(api);
    let llm = llm.build().unwrap();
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

#[divan::bench(args = [0, 1000])]
fn chat(bencher: Bencher<'_, '_>, deltas: usize) {
    run(bencher, Api::ChatCompletions, deltas);
}

#[divan::bench(args = [0, 1000])]
fn responses(bencher: Bencher<'_, '_>, deltas: usize) {
    run(bencher, Api::Responses, deltas);
}
