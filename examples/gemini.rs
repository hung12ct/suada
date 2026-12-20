//! A voice question answered by an agent on Gemini. The endpoint here is a
//! small server in this process that plays three recorded replies (a
//! transcript, a tool call with its thought signature, then the answer), so
//! the example runs offline; everything else is what a program talking to
//! Google writes.
//!
//! Run with `cargo run -p suada-examples --example gemini`.
//! Against Google, drop `base_url` and set `GEMINI_API_KEY`; for Vertex AI
//! use `Gemini::vertex()` with credentials (feature `gemini-adc`).

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::sync::Arc;

use suada::audio::{Clip, TranscribeOptions, Transcriber as _};
use suada::gemini::{DEFAULT_MODEL, Gemini};
use suada::prelude::*;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

/// What the endpoint answers, one reply per request: the media type, then
/// the body.
const REPLIES: [(&str, &str); 3] = [
    (
        "application/json",
        r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"What is the weather in Hanoi?"}]},"finishReason":"STOP"}]}"#,
    ),
    (
        "text/event-stream",
        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"weather\",\"args\":{\"city\":\"Hanoi\"}},\"thoughtSignature\":\"c2lnLTE=\"}]},\"finishReason\":\"STOP\"}]}\r\n\r\n",
    ),
    (
        "text/event-stream",
        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"It is 21°C and clear in Hanoi.\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":80,\"candidatesTokenCount\":9,\"thoughtsTokenCount\":40}}\r\n\r\n",
    ),
];

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WeatherArgs {
    /// The city to look up.
    city: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let base_url = format!("http://{}", listener.local_addr()?);
    let server = tokio::spawn(serve(listener));

    // The voice question becomes text before it reaches the agent, so the
    // audio is paid for once, not with every later turn.
    let transcriber = Gemini::builder()
        .api_key("demo")
        .base_url(&base_url)
        .build_transcriber(DEFAULT_MODEL)?;
    let clip = Clip::new("audio/webm;codecs=opus", vec![0_u8; 64]);
    let options = TranscribeOptions {
        language: Some("en".into()),
        ..TranscribeOptions::default()
    };
    let question = transcriber.transcribe(&clip, &options).await?.text;
    println!("heard: {question}");

    let weather = FnTool::new(
        "weather",
        "Current weather for a city",
        |args: WeatherArgs, _: ToolCx| async move {
            println!("tool: weather({})", args.city);
            Ok::<_, ToolError>(ToolOutput::text(format!("{}: 21°C, clear", args.city)))
        },
    )?;
    let mut tools = Registry::builder();
    tools.register(weather)?;
    let llm = Gemini::builder()
        .api_key("demo")
        .base_url(&base_url)
        .build()?;
    let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
        .tools(tools.build()?)
        .build();
    // The call's thought signature goes back with the tool result, as
    // Gemini 3 requires; the adapter keeps it on the stored call.
    println!(
        "answer: {}",
        agent.answer("demo", Message::user(question)).await?
    );
    server.await??;
    Ok(())
}

/// Answers one request per recorded reply, each on its own connection.
async fn serve(listener: TcpListener) -> std::io::Result<()> {
    for (media_type, body) in REPLIES {
        let (mut socket, _) = listener.accept().await?;
        read_request(&mut socket).await?;
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: {media_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        socket.write_all(head.as_bytes()).await?;
        socket.write_all(body.as_bytes()).await?;
        socket.shutdown().await?;
    }
    Ok(())
}

/// Reads one request to the end of its body.
async fn read_request(socket: &mut (impl tokio::io::AsyncRead + Unpin)) -> std::io::Result<()> {
    let mut request = Vec::new();
    loop {
        let text = String::from_utf8_lossy(&request);
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let length = head.lines().find_map(|line| {
                let (name, value) = line.split_once(':')?;
                let is_length = name.eq_ignore_ascii_case("content-length");
                is_length.then(|| value.trim().parse::<usize>().ok())?
            });
            if body.len() >= length.unwrap_or(0) {
                return Ok(());
            }
        }
        if socket.read_buf(&mut request).await? == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
    }
}
