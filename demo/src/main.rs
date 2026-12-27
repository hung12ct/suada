//! Serves the cockpit on this machine: `cargo run -p suada-demo`.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "tells where to point the browser, or why it cannot"
)]

use std::process::ExitCode;
use std::time::Duration;

use suada_demo::agent::Cockpit;
use suada_demo::model::Model;
use suada_demo::server;
use suada_demo::traces::Traces;
use tokio::net::TcpListener;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;
use tracing_subscriber::{EnvFilter, Layer as _};

/// Between two words of the scripted model.
const PACE: Duration = Duration::from_millis(18);

#[tokio::main]
async fn main() -> ExitCode {
    match serve().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprint!("suada demo: {err}");
            let mut cause = err.source();
            while let Some(err) = cause {
                eprint!(": {err}");
                cause = err.source();
            }
            eprintln!();
            ExitCode::FAILURE
        }
    }
}

async fn serve() -> Result<(), suada_demo::Error> {
    let traces = Traces::default();
    let log = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::registry()
        .with(traces.layer())
        .with(tracing_subscriber::fmt::layer().with_filter(log))
        .init();

    let port = match std::env::var("PORT") {
        Ok(port) => port
            .parse::<u16>()
            .map_err(|err| format!("PORT is {port:?}: {err}"))?,
        Err(_) => 8888,
    };
    let cockpit = Cockpit::new(Model::from_env(PACE)?, traces)?;
    // This machine only: whoever reaches the port can spend the API key.
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    println!("suada demo ({}) on http://localhost:{port}", cockpit.model);

    // Not a graceful shutdown: it would wait for open chats, and a chat can
    // wait on a person.
    tokio::select! {
        served = axum::serve(listener, server::router(cockpit)) => served?,
        stop = tokio::signal::ctrl_c() => stop?,
    }
    Ok(())
}
