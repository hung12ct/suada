//! The tools the demo adds to suada's own: notes the model keeps, a report
//! it saves once a person agrees, and a made-up search engine for the
//! scripted model.

use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use suada::BoxFuture;
use suada::builtin::{SearchBackend, SearchHit, SearchQuery, SearchResults};
use suada::memory::{MemoryError, Note, NoteStore};
use suada::prelude::*;
use suada::tools::RegistryBuilder;

use crate::Error;

#[derive(Deserialize, JsonSchema)]
struct RememberArgs {
    /// Names the fact, e.g. "user.units". The same key replaces it.
    key: String,
    /// The fact, in one sentence.
    content: String,
}

#[derive(Deserialize, JsonSchema)]
struct ForgetArgs {
    /// The key it was remembered under.
    key: String,
}

#[derive(Deserialize, JsonSchema)]
struct ReportArgs {
    /// The report's title.
    title: String,
    /// The report, in markdown.
    body: String,
}

/// Registers `remember` and `forget`, over the notes of the session they
/// are called from. Nothing reads them back: the agent puts the notes into
/// each request itself.
///
/// # Errors
///
/// When a tool of either name is registered.
pub(crate) fn register_notes(
    tools: &mut RegistryBuilder,
    notes: &Arc<dyn NoteStore>,
) -> Result<(), Error> {
    let store = Arc::clone(notes);
    tools.register(FnTool::new(
        "remember",
        "Keep a fact for the rest of this conversation: a preference, a name, a finding.",
        move |args: RememberArgs, cx: ToolCx| {
            let store = Arc::clone(&store);
            async move {
                let note = Note::new(args.key, args.content);
                store.put(&cx.session_key, note).await.map_err(failed)?;
                Ok(ToolOutput::text("remembered"))
            }
        },
    )?)?;
    let store = Arc::clone(notes);
    tools.register(FnTool::new(
        "forget",
        "Drop a fact kept with remember.",
        move |args: ForgetArgs, cx: ToolCx| {
            let store = Arc::clone(&store);
            async move {
                store
                    .delete(&cx.session_key, &args.key)
                    .await
                    .map_err(failed)?;
                Ok(ToolOutput::text("forgotten"))
            }
        },
    )?)?;
    Ok(())
}

fn failed(err: MemoryError) -> ToolError {
    ToolError::transient("the note store failed").with_source(err)
}

/// `save_report`, which a person must approve. The demo keeps nothing: the
/// report is in the call, and the page shows it from there.
///
/// # Errors
///
/// None in practice: only when the schema cannot be derived.
pub(crate) fn save_report() -> Result<impl Tool + 'static, Error> {
    let tool = FnTool::new(
        "save_report",
        "Save a finished report for the user. They are asked first.",
        |args: ReportArgs, _: ToolCx| async move {
            let words = args.body.split_whitespace().count();
            Ok::<_, ToolError>(ToolOutput::text(format!(
                "saved {:?}, {words} words",
                args.title
            )))
        },
    )?;
    Ok(tool.with_confirmation(true))
}

/// Finds the same two pages whatever is asked.
#[derive(Debug)]
pub(crate) struct MadeUpSearch;

impl SearchBackend for MadeUpSearch {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> BoxFuture<'a, Result<SearchResults, ToolError>> {
        let hit = |title: &str, path: &str, text: String| SearchHit {
            title: title.to_owned(),
            url: format!("https://example.com/{path}"),
            text,
            published: None,
        };
        let hits = vec![
            hit(
                "Async in production",
                "async-in-production",
                format!(
                    "A year of running it, and what it says on {:?}.",
                    query.text
                ),
            ),
            hit(
                "Runtimes compared",
                "runtimes-compared",
                "tokio 2 KB, goroutines 4 KB, threads 64 KB per connection.".to_owned(),
            ),
        ];
        Box::pin(std::future::ready(Ok(SearchResults { answer: None, hits })))
    }
}
