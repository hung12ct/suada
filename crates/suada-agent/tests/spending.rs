//! Run cost, budgets and the thinking budget where they deliberately depart
//! from Go, or where the Go fixtures cannot show the behavior: cache
//! pricing, the compactor's and critique rounds' spend, a session out of
//! budget before its run starts, a retry that would overspend, and the
//! order of the run's closing events.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{StreamExt as _, stream};
use suada_agent::{
    Agent, AgentError, BudgetLimit, BudgetTracker, Compactor, ModelPricing, Reflection, RetryPolicy,
};
use suada_core::event::{Event, EventKind, RunCostEvent};
use suada_core::{
    BoxStream, Delta, GenerateRequest, LlmError, LlmProvider, Message, SessionManager as _,
    TokenUsage, ToolCall,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::fake::FakeTool;
use suada_tools::{Registry, ToolOutput};

fn kinds(events: &[Event]) -> Vec<&str> {
    events.iter().map(Event::wire_type).collect()
}

fn run_cost(events: &[Event]) -> Option<&RunCostEvent> {
    events.iter().find_map(|e| match &e.kind {
        EventKind::RunCost(c) => Some(c),
        _ => None,
    })
}

fn tokens(n: u64) -> Arc<BudgetTracker> {
    Arc::new(BudgetTracker::new(BudgetLimit::Tokens(n)))
}

fn sessions() -> Arc<InMemorySessions> {
    Arc::new(InMemorySessions::new().with_system_prompt("You are terse."))
}

/// A server overloaded after billing `usage` for the attempt.
fn busy_after(usage: TokenUsage) -> Turn {
    Turn::func(move |_| {
        let busy = LlmError::Status {
            provider: "test".into(),
            status: 529,
            message: "overloaded".into(),
            kind: None,
            code: None,
            request_id: None,
            retry_after: None,
        };
        Box::pin(stream::iter([Ok(Delta::Usage(usage)), Err(busy)]))
    })
}

#[tokio::test]
async fn cache_tokens_are_priced_at_their_own_rates() {
    // Go v0.48 bills every prompt token at the input rate.
    let usage = TokenUsage::new(10_000, 500).with_cache(8_000, 1_000);
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.").with_usage(usage)]));
    let agent = Agent::builder(llm, sessions())
        .pricing("sonnet", ModelPricing::new(3.0, 15.0))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    let cost = run_cost(&events).unwrap();
    // 1000 plain x 3 + 8000 read x 0.30 + 1000 written x 3.75 + 500 x 15
    // = 3000 + 2400 + 3750 + 7500 = 16650 per million.
    assert!((cost.usd - 0.016_65).abs() < 1e-12, "{}", cost.usd);
    assert_eq!(cost.model.as_deref(), Some("sonnet"));
    assert_eq!(cost.usage.cache_read_tokens, 8_000);
}

#[tokio::test]
async fn the_compactor_is_charged_at_its_own_price() {
    // Go reports the summarizer's usage on `compacted` only: the run's
    // cost and a budget never see it.
    let summarizer =
        ScriptedProvider::new([Turn::text("the summary").with_usage(TokenUsage::new(2_000, 100))]);
    let llm = Arc::new(
        ScriptedProvider::new([]).with_default(Turn::text("ok").with_usage(TokenUsage::new(10, 1))),
    );
    let budget = Arc::new(BudgetTracker::unlimited());
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .history_window(NonZeroUsize::new(2).unwrap())
        .compactor(Compactor::new(Arc::new(summarizer)).with_pricing(ModelPricing::new(1.0, 5.0)))
        .pricing("sonnet", ModelPricing::new(3.0, 15.0))
        .budget(Arc::clone(&budget))
        .build();
    for input in ["u0", "u1"] {
        agent.answer("s", Message::user(input)).await.unwrap();
    }
    let events: Vec<Event> = agent.run("s", Message::user("u2")).collect().await;
    assert_eq!(
        kinds(&events),
        ["compacted", "content", "usage", "run_cost", "done"]
    );
    let cost = run_cost(&events).unwrap();
    assert_eq!(cost.usage.total_tokens, 2_100 + 11);
    // Summary: 2000 x 1 + 100 x 5 = 2500; answer: 10 x 3 + 1 x 15 = 45.
    assert!((cost.usd - 2_545.0 / 1e6).abs() < 1e-15, "{}", cost.usd);
    // Two earlier runs at 11 tokens each, then this one.
    assert_eq!(budget.spent("s").usage.total_tokens, 11 + 11 + 2_111);
}

#[tokio::test]
async fn a_session_out_of_budget_stores_nothing() {
    // Go saves the input, then the guard fails the first call: the
    // session keeps an unanswered user message.
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("first").with_usage(TokenUsage::new(90, 20)),
        Turn::text("never sent"),
    ]));
    let sessions = sessions();
    let agent = Agent::builder(llm.clone(), sessions.clone())
        .budget(tokens(100))
        .build();
    agent.answer("s", Message::user("one")).await.unwrap();
    let before = sessions.history("s").await.unwrap();

    let err = agent.answer("s", Message::user("two")).await.unwrap_err();
    let AgentError::BudgetExhausted { session, spent, .. } = &err else {
        panic!("{err:?}");
    };
    assert_eq!((session.as_str(), spent.usage.total_tokens), ("s", 110));
    assert_eq!(
        err.to_string(),
        r#"agent: token budget exhausted for session "s" (spent 110 of 100)"#
    );
    assert_eq!(sessions.history("s").await.unwrap(), before);
    assert_eq!(llm.turns_taken(), 1);
    // Another session has its own budget.
    assert_eq!(
        agent.answer("t", Message::user("hi")).await.unwrap(),
        "never sent"
    );
}

#[tokio::test(start_paused = true)]
async fn a_retry_that_would_overspend_ends_the_run_instead() {
    // The failed attempt billed enough to spend the budget: no retry, and
    // none announced. (Go retries a hook's rejection like any error,
    // waiting each time.)
    let llm = Arc::new(ScriptedProvider::new([
        busy_after(TokenUsage::new(150, 0)),
        Turn::text("never sent"),
    ]));
    let agent = Agent::builder(llm.clone(), sessions())
        .retry(RetryPolicy::new(3).with_base_delay(Duration::from_millis(10)))
        .budget(tokens(100))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    assert_eq!(kinds(&events), ["session_created", "usage", "error"]);
    let EventKind::Error(e) = &events[2].kind else {
        unreachable!()
    };
    assert!(e.message.starts_with("agent: token budget exhausted"));
    assert_eq!(llm.turns_taken(), 1);
}

#[tokio::test]
async fn a_spent_budget_stops_the_critique_and_keeps_the_answer() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("draft").with_usage(TokenUsage::new(150, 0)),
        Turn::text("never sent"),
    ]));
    let sessions = sessions();
    let agent = Agent::builder(llm.clone(), sessions.clone())
        .reflect(Reflection::new(NonZeroU32::new(2).unwrap()))
        .budget(tokens(100))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    // No "reflect pass" is announced: only why the critique stopped.
    assert_eq!(
        kinds(&events),
        ["session_created", "content", "usage", "thought", "done"]
    );
    let EventKind::Thought(t) = &events[3].kind else {
        unreachable!()
    };
    assert!(
        t.message
            .ends_with(r#"agent: token budget exhausted for session "s" (spent 150 of 100)"#),
        "{}",
        t.message
    );
    assert_eq!(llm.turns_taken(), 1);
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().content, "draft");
}

#[tokio::test]
async fn a_dollar_budget_counts_billed_and_estimated_calls() {
    let llm = Arc::new(ScriptedProvider::new([
        // Billed by the provider: $0.006.
        Turn::text("a").with_usage(TokenUsage::new(10, 1).with_cost_usd(0.006)),
        // Estimated: 1000 x 3 + 100 x 15 = $0.0045, $0.0105 in all.
        Turn::text("b").with_usage(TokenUsage::new(1_000, 100)),
        Turn::text("never sent"),
    ]));
    let budget = Arc::new(BudgetTracker::new(BudgetLimit::Usd(0.01)));
    let agent = Agent::builder(llm, sessions())
        .pricing("sonnet", ModelPricing::new(3.0, 15.0))
        .budget(Arc::clone(&budget))
        .build();
    agent.answer("s", Message::user("1")).await.unwrap();
    agent.answer("s", Message::user("2")).await.unwrap();
    let err = agent.answer("s", Message::user("3")).await.unwrap_err();
    assert!(matches!(err, AgentError::BudgetExhausted { .. }), "{err:?}");
    assert!((budget.spent("s").usd - 0.0105).abs() < 1e-12);
    // Resetting the session lets it run again.
    budget.reset("s");
    assert_eq!(
        agent.answer("s", Message::user("4")).await.unwrap(),
        "never sent"
    );
}

/// A scripted provider that records each request's thinking budget.
struct Thinking {
    inner: ScriptedProvider,
    budgets: Mutex<Vec<Option<NonZeroU32>>>,
}

impl LlmProvider for Thinking {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.budgets.lock().unwrap().push(req.thinking_budget);
        self.inner.stream(req)
    }
}

#[tokio::test]
async fn critique_rounds_think_like_the_main_call() {
    // Go hints only the main calls; a critique without it sends other
    // thinking settings, which costs the provider's cached prefix.
    let llm = Arc::new(Thinking {
        inner: ScriptedProvider::new([Turn::text("draft"), Turn::text("better")]),
        budgets: Mutex::default(),
    });
    let budget = NonZeroU32::new(2048).unwrap();
    let agent = Agent::builder(llm.clone(), sessions())
        .reflect(Reflection::new(NonZeroU32::MIN))
        .thinking_budget(budget)
        .build();
    assert_eq!(
        agent.answer("s", Message::user("hi")).await.unwrap(),
        "better"
    );
    assert_eq!(*llm.budgets.lock().unwrap(), [Some(budget), Some(budget)]);
}

#[tokio::test]
async fn a_call_is_charged_even_if_the_run_is_dropped_while_reporting_it() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("Hi.").with_usage(TokenUsage::new(40, 10))
    ]));
    let budget = Arc::new(BudgetTracker::unlimited());
    let agent = Agent::builder(llm, sessions())
        .budget(Arc::clone(&budget))
        .build();
    let mut run = agent.run("s", Message::user("hi"));
    while let Some(event) = run.next().await {
        if matches!(event.kind, EventKind::Usage(_)) {
            break;
        }
    }
    drop(run);
    assert_eq!(budget.spent("s").usage.total_tokens, 50);
}

#[tokio::test]
async fn a_corrupted_restored_spend_neither_refunds_nor_locks_out() {
    let budget = BudgetTracker::new(BudgetLimit::Usd(1.0));
    let mut corrupted = suada_agent::Spend {
        usd: f64::NAN,
        ..Default::default()
    };
    budget.charge("s", corrupted);
    corrupted.usd = -5.0;
    budget.charge("s", corrupted);
    assert_eq!(budget.spent("s").usd, 0.0);
    let real = suada_agent::Spend {
        usd: 0.5,
        ..Default::default()
    };
    budget.charge("s", real);
    assert_eq!(budget.spent("s").usd, 0.5);
}

#[tokio::test]
async fn a_run_is_refunded_from_its_cost_event() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("Hi.").with_usage(TokenUsage::new(1_000, 100))
    ]));
    let budget = Arc::new(BudgetTracker::default());
    let agent = Agent::builder(llm, sessions())
        .pricing("sonnet", ModelPricing::new(3.0, 15.0))
        .budget(Arc::clone(&budget))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    assert!((budget.spent("s").usd - 0.0045).abs() < 1e-15);
    budget.rewind("s", run_cost(&events).unwrap().into());
    assert_eq!(budget.spent("s"), suada_agent::Spend::default());
}

/// An agent with a two-message window whose compactor bills `summary`,
/// after two exchanges: the third run compacts at its start.
async fn compacting_on_budget(
    summary: TokenUsage,
    budget: &Arc<BudgetTracker>,
) -> (Agent, Arc<ScriptedProvider>, Arc<InMemorySessions>) {
    let summarizer = ScriptedProvider::new([Turn::text("the summary").with_usage(summary)]);
    let llm = Arc::new(
        ScriptedProvider::new([]).with_default(Turn::text("ok").with_usage(TokenUsage::new(10, 1))),
    );
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm.clone(), sessions.clone())
        .history_window(NonZeroUsize::new(2).unwrap())
        .compactor(Compactor::new(Arc::new(summarizer)))
        .budget(Arc::clone(budget))
        .build();
    for input in ["u0", "u1"] {
        agent.answer("s", Message::user(input)).await.unwrap();
    }
    (agent, llm, sessions)
}

#[tokio::test]
async fn a_summary_that_spends_the_budget_is_kept_without_the_input() {
    // 22 tokens before; the summary takes 550 more.
    let budget = tokens(100);
    let (agent, llm, sessions) = compacting_on_budget(TokenUsage::new(500, 50), &budget).await;
    let before = llm.turns_taken();
    let events: Vec<Event> = agent.run("s", Message::user("u2")).collect().await;
    assert_eq!(kinds(&events), ["compacted", "error"]);
    assert_eq!(llm.turns_taken(), before, "no main call");
    let stored = sessions.history("s").await.unwrap();
    assert!(
        stored.iter().any(|m| m.compaction.is_some()),
        "the summary is kept"
    );
    assert!(
        stored.iter().all(|m| m.content != "u2"),
        "the input is not stored"
    );
    assert_eq!(budget.spent("s").usage.total_tokens, 22 + 550);
}

#[tokio::test]
async fn a_mid_run_summary_is_stored_even_if_the_next_call_is_over_budget() {
    // Six tool rounds against a four-message window: the turn outgrows it
    // and is summarized mid-run, which spends the budget.
    let lookup = FakeTool::new("lookup").with_script(|args| Ok(ToolOutput::text(args)));
    let mut tools = Registry::builder();
    tools.register(lookup).unwrap();
    let turns = (0..6)
        .map(|i| {
            Turn::tool_calls([ToolCall::new(
                format!("c{i}"),
                "lookup",
                format!(r#"{{"n":{i}}}"#),
            )])
        })
        .chain([Turn::text("never sent")]);
    let summarizer = ScriptedProvider::new([])
        .with_default(Turn::text("rounds so far").with_usage(TokenUsage::new(1000, 10)));
    let sessions = sessions();
    let agent = Agent::builder(Arc::new(ScriptedProvider::new(turns)), sessions.clone())
        .tools(tools.build().unwrap())
        .history_window(NonZeroUsize::new(4).unwrap())
        .compactor(Compactor::new(Arc::new(summarizer)))
        .budget(tokens(100))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("task")).collect().await;
    assert_eq!(kinds(&events).last(), Some(&"error"));
    let compacted = events
        .iter()
        .find_map(|e| match &e.kind {
            EventKind::Compacted(c) => Some(c.index),
            _ => None,
        })
        .unwrap();
    let stored = sessions.history("s").await.unwrap();
    assert!(
        stored
            .get(compacted)
            .is_some_and(|m| m.compaction.is_some()),
        "the announced record is stored at its index"
    );
}
