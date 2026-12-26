//! Rule-based model selection: [`Router`] sends each request to the first
//! provider whose [`RouteCondition`] matches the conversation.

use std::fmt;
use std::sync::Arc;

use suada_core::{
    BoxStream, Delta, GenerateRequest, LlmCapabilities, LlmError, LlmProvider, Message,
    ModelTarget, Role,
};

/// Decides from the conversation whether a route handles the request.
///
/// Any `Fn(&[Message]) -> bool` is a condition; the functions in this
/// module build the common ones.
pub trait RouteCondition: Send + Sync {
    /// Whether this route takes a request carrying `messages`.
    fn matches(&self, messages: &[Message]) -> bool;
}

impl<F: Fn(&[Message]) -> bool + Send + Sync> RouteCondition for F {
    fn matches(&self, messages: &[Message]) -> bool {
        self(messages)
    }
}

struct Route {
    condition: Box<dyn RouteCondition>,
    provider: Arc<dyn LlmProvider>,
}

/// A provider that forwards each request to the first route whose
/// condition matches, or to the fallback when none does.
///
/// Typical use: a cheap model for short or simple turns, a strong one for
/// everything else.
///
/// ```
/// # #[cfg(feature = "fake")] {
/// use std::sync::Arc;
/// use suada_llm::fake::ScriptedProvider;
/// use suada_llm::router::{self, Router};
///
/// let strong = Arc::new(ScriptedProvider::new([]));
/// let fast = Arc::new(ScriptedProvider::new([]));
/// let llm = Router::new(strong)
///     .route(router::tokens_under(500), fast.clone())
///     .route(router::last_message_contains(["summarize", "tldr"]), fast);
/// # }
/// ```
pub struct Router {
    routes: Vec<Route>,
    fallback: Arc<dyn LlmProvider>,
}

impl Router {
    /// A router that sends everything to `fallback` until routes are
    /// added.
    pub fn new(fallback: Arc<dyn LlmProvider>) -> Self {
        Self {
            routes: Vec::new(),
            fallback,
        }
    }

    /// Adds a route. Routes are tried in the order added; the first match
    /// wins.
    #[must_use]
    pub fn route(
        mut self,
        condition: impl RouteCondition + 'static,
        provider: Arc<dyn LlmProvider>,
    ) -> Self {
        self.routes.push(Route {
            condition: Box::new(condition),
            provider,
        });
        self
    }

    /// The provider that would handle `messages`.
    pub fn select(&self, messages: &[Message]) -> &dyn LlmProvider {
        self.routes
            .iter()
            .find(|r| r.condition.matches(messages))
            .map_or(&*self.fallback, |r| &*r.provider)
    }
}

impl fmt::Debug for Router {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Router")
            .field("routes", &self.routes.len())
            .finish_non_exhaustive()
    }
}

impl LlmProvider for Router {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.select(req.messages).stream(req)
    }

    /// The intersection over the fallback and every route: the route is
    /// picked per request, so a feature holds only if every member has it.
    /// A member that declares nothing counts as supporting nothing;
    /// under-reporting costs a caller a spurious rejection, over-reporting
    /// a wrong answer nothing in the logs explains.
    fn capabilities(&self) -> Option<LlmCapabilities> {
        let of = |p: &dyn LlmProvider| p.capabilities().unwrap_or(LlmCapabilities::NONE);
        Some(self.routes.iter().fold(of(&*self.fallback), |acc, r| {
            acc.intersect(of(&*r.provider))
        }))
    }

    fn target<'a>(&'a self, req: &GenerateRequest<'_>) -> Option<ModelTarget<'a>> {
        self.select(req.messages).target(req)
    }
}

/// Matches when the estimated token count is below `threshold`, at four
/// bytes per token over message text and tool-call arguments (each
/// rounded down, as the Go reference counts).
pub fn tokens_under(threshold: usize) -> impl RouteCondition {
    move |messages: &[Message]| {
        let total: usize = messages
            .iter()
            .map(|m| {
                m.content.len() / 4
                    + m.tool_calls
                        .iter()
                        .map(|c| c.arguments.len() / 4)
                        .sum::<usize>()
            })
            .sum();
        total < threshold
    }
}

/// Matches conversations with fewer than `n` messages.
pub fn message_count_under(n: usize) -> impl RouteCondition {
    move |messages: &[Message]| messages.len() < n
}

/// Matches when the most recent user message contains any keyword, ignoring
/// case. Earlier user messages are not consulted.
pub fn last_message_contains<S: AsRef<str>>(
    keywords: impl IntoIterator<Item = S>,
) -> impl RouteCondition {
    let keywords: Box<[String]> = keywords
        .into_iter()
        .map(|k| k.as_ref().to_lowercase())
        .collect();
    move |messages: &[Message]| {
        messages
            .iter()
            .rfind(|m| m.role == Role::User)
            .is_some_and(|m| {
                let content = m.content.to_lowercase();
                keywords.iter().any(|k| content.contains(k.as_str()))
            })
    }
}

/// Matches when any system message contains `keyword`, ignoring case.
/// Useful to route sub-agents by their declared role.
pub fn system_prompt_contains(keyword: &str) -> impl RouteCondition {
    let keyword = keyword.to_lowercase();
    move |messages: &[Message]| {
        messages
            .iter()
            .any(|m| m.role == Role::System && m.content.to_lowercase().contains(&keyword))
    }
}

/// Always matches: makes a provider a second fallback.
pub fn always() -> impl RouteCondition {
    |_: &[Message]| true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_message_contains_reads_only_the_latest_user_message() {
        let cond = last_message_contains(["TLDR"]);
        let msgs = [
            Message::user("tldr please"),
            Message::assistant("..."),
            Message::user("more"),
            Message::assistant("tldr"),
        ];
        assert!(!cond.matches(&msgs));
        assert!(cond.matches(&msgs[..2]));
        assert!(!cond.matches(&[]));
    }

    #[test]
    fn a_router_answers_for_the_member_it_picks() {
        let member = |model: &str| {
            Arc::new(crate::fake::ScriptedProvider::new([]).with_target("anthropic", model))
        };
        let router = Router::new(member("big")).route(tokens_under(10), member("small"));
        for (text, model) in [("hi".to_owned(), "small"), ("x".repeat(100), "big")] {
            let messages = [Message::user(text)];
            let request = GenerateRequest::new(&messages);
            assert_eq!(router.target(&request).unwrap().model, model);
        }
    }

    #[test]
    fn router_is_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<Router>();
    }
}
