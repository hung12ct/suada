//! An in-process HTTP server that plays scripted replies, for tests that
//! drive a provider over a real socket.

#![expect(unreachable_pub, reason = "included by test crates as a module")]

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};

#[derive(Debug, Clone)]
pub struct Captured {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    /// The body as JSON, or as a string when it is not JSON (a multipart
    /// form).
    pub body: Value,
}

/// Serves `responses` in order, one per connection, recording requests.
pub async fn stub(responses: Vec<Value>) -> (String, Arc<Mutex<Vec<Captured>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&log);
    tokio::spawn(async move {
        for i in 0.. {
            let Ok((conn, _)) = listener.accept().await else {
                return;
            };
            let reply = responses.get(i).cloned();
            serve(conn, reply, &seen).await;
        }
    });
    (url, log)
}

async fn serve(mut conn: TcpStream, reply: Option<Value>, log: &Mutex<Vec<Captured>>) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        let n = conn.read(&mut chunk).await.unwrap();
        assert_ne!(n, 0, "client closed before sending headers");
        buf.extend_from_slice(&chunk[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8(buf[..head_end].to_vec()).unwrap();
    let mut lines = head.split("\r\n");
    let mut request_line = lines.next().unwrap().split(' ');
    let (method, path) = (request_line.next().unwrap(), request_line.next().unwrap());
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(": "))
        .map(|(k, v)| (k.to_ascii_lowercase(), v.to_owned()))
        .collect();
    let len: usize = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .map_or(0, |(_, v)| v.parse().unwrap());
    let mut body = buf[head_end..].to_vec();
    while body.len() < len {
        let n = conn.read(&mut chunk).await.unwrap();
        body.extend_from_slice(&chunk[..n]);
    }
    log.lock().unwrap().push(Captured {
        method: method.to_owned(),
        path: path.to_owned(),
        headers,
        body: serde_json::from_slice(&body)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).into_owned())),
    });

    let reply = reply.unwrap_or_else(|| json!({"status": 599, "body": ""}));
    let status = reply["status"].as_u64().unwrap();
    let text = reply["body"].as_str().unwrap();
    let mut out = format!(
        "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n",
        text.len()
    );
    for (k, v) in reply["headers"].as_object().into_iter().flatten() {
        write!(out, "{k}: {}\r\n", v.as_str().unwrap()).unwrap();
    }
    out.push_str("\r\n");
    out.push_str(text);
    conn.write_all(out.as_bytes()).await.unwrap();
    conn.shutdown().await.unwrap();
}
