//! An agent on an OpenAI-compatible endpoint. The endpoint here is a small
//! server in this process that streams two recorded replies (a tool call,
//! then the answer), so the example runs offline; everything else is what a
//! program talking to Ollama, vLLM, Groq or `OpenRouter` writes.
//!
//! Run with `cargo run -p suada-examples --example openai_compat`.
//! For `OpenAI` itself use `OpenAi::builder()`, which reads `OPENAI_API_KEY`.

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::sync::Arc;

use suada::prelude::*;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

/// What the endpoint streams, one reply per request.
const REPLIES: [&str; 2] = [
    r#"data: {"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":"}}]}}]}

data: {"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Hanoi\"}"}}]},"finish_reason":"tool_calls"}]}

data: [DONE]

"#,
    r#"data: {"id":"2","choices":[{"index":0,"delta":{"content":"It is 21°C "}}]}

data: {"id":"2","choices":[{"index":0,"delta":{"content":"and clear in Hanoi."},"finish_reason":"stop"}]}

data: [DONE]

"#,
];

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WeatherArgs {
    /// The city to look up.
    city: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let base_url = format!("http://{}/v1", listener.local_addr()?);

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

    // Ollama, for one, is `OpenAi::compat("ollama", "http://localhost:11434/v1")`.
    let llm = OpenAi::compat("local", base_url).model("demo").build()?;
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(Arc::new(llm), sessions)
        .tools(tools.build()?)
        .build();

    // Both end together: the server once it has answered twice.
    let answer = agent.answer("demo", Message::user("Weather in Hanoi?"));
    let (answer, served) = tokio::join!(answer, serve(listener));
    served?;
    println!("answer: {}", answer?);
    Ok(())
}

/// Answers one request per recorded reply, each on its own connection.
async fn serve(listener: TcpListener) -> std::io::Result<()> {
    for reply in REPLIES {
        let (mut socket, _) = listener.accept().await?;
        read_request(&mut socket).await?;
        let head =
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
        socket.write_all(head.as_bytes()).await?;
        socket.write_all(reply.as_bytes()).await?;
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
