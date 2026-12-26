//! The built-in tools: the model looks for a page, reads it, reads a file
//! and calls an API, and is kept from the private network.
//!
//! ```sh
//! cargo run -p suada-examples --example builtin_tools
//! ```

#![expect(clippy::print_stdout, reason = "the example's output")]

use std::sync::Arc;

use suada::BoxFuture;
use suada::builtin::{
    Egress, FileRead, HttpRequest, ReadUrl, SearchBackend, SearchHit, SearchQuery, SearchResults,
    WebSearch,
};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

/// Finds one page. `Tavily::new(key)` searches the web instead.
struct OnePage(String);

impl SearchBackend for OnePage {
    fn search<'a>(&'a self, _: &'a SearchQuery) -> BoxFuture<'a, Result<SearchResults, ToolError>> {
        Box::pin(async move {
            let hit = SearchHit {
                title: "Opening hours".into(),
                url: self.0.clone(),
                text: "When the shop is open.".into(),
                published: None,
            };
            Ok(SearchResults {
                answer: None,
                hits: vec![hit],
            })
        })
    }
}

/// Answers every request with one page.
async fn serve(listener: TcpListener) -> std::io::Result<()> {
    const PAGE: &str = "<title>Hours</title><h1>Open</h1><ul><li>Mon&ndash;Fri<li>9 to 5</ul>";
    loop {
        let (mut stream, _) = listener.accept().await?;
        // One read takes in a request this small.
        let _ = stream.read(&mut [0; 4096]).await?;
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            PAGE.len()
        );
        stream.write_all((head + PAGE).as_bytes()).await?;
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let page = format!("http://{}/hours", listener.local_addr()?);
    let server = tokio::spawn(serve(listener));

    let mut tools = Registry::builder();
    tools.register(WebSearch::new(OnePage(page.clone()))?)?;
    // This machine is refused unless named, as here for the example's server.
    tools.register(ReadUrl::new(Egress::only(["127.0.0.1"])?)?)?;
    // Each call would wait for a person; these can only reach public hosts.
    tools.register(HttpRequest::new(Egress::public())?.with_confirmation(false))?;
    tools.register(FileRead::new(env!("CARGO_MANIFEST_DIR"))?)?;

    let calls = [
        ("web_search", r#"{"query":"opening hours"}"#.to_owned()),
        ("read_url", format!(r#"{{"url":"{page}"}}"#)),
        ("http_request", format!(r#"{{"url":"{page}"}}"#)),
        (
            "file_read",
            r#"{"path":"Cargo.toml","max_lines":3}"#.to_owned(),
        ),
        ("file_read", r#"{"path":"../Cargo.toml"}"#.to_owned()),
    ];
    let turns = calls
        .iter()
        .zip(1..)
        .map(|((tool, args), id)| Turn::tool_calls([ToolCall::new(id.to_string(), *tool, args)]))
        .chain([Turn::text("We are open Monday to Friday, 9 to 5.")]);
    let llm = Arc::new(ScriptedProvider::new(turns));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(tools.build()?)
        .build();

    let answer = agent.answer("s1", Message::user("When are you open?"));
    println!("{}\n", answer.await?);
    for message in sessions.history("s1").await? {
        if message.role == Role::Tool {
            println!("--- {}\n", message.content.trim_end());
        }
    }
    server.abort();
    Ok(())
}
