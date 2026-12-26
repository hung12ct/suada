//! What a run hands down to the agents its tools run: a [`Lineage`] rides
//! on every [`ToolCx`](suada_tools::ToolCx), and a worker's run starts from
//! a child of it (Go: values on `ctx`).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use suada_tools::ToolCx;

use crate::approval::Approver;
use crate::budget::BudgetTracker;
use crate::content::ContentCapture;
use crate::cost::ModelPricing;
use crate::dynamic::DynamicContext;
use crate::verdict::VerdictHooks;

/// The settings a worker takes from the run that called it, where it has
/// none of its own. Built once per agent; merged per worker run.
#[derive(Clone, Default)]
pub(crate) struct Inherited {
    /// The agent's own name; never its caller's.
    pub(crate) name: Option<String>,
    pub(crate) dynamic: Option<Arc<dyn DynamicContext>>,
    pub(crate) approver: Option<Arc<dyn Approver>>,
    /// How long a prompt waits for the approver.
    pub(crate) approval_timeout: Option<Duration>,
    /// The model's name and rates. A worker without its own is estimated at
    /// its caller's, so its spend counts against a dollar budget.
    pub(crate) pricing: Option<(String, ModelPricing)>,
    /// Every budget the run's calls are charged to: its agent's, and those
    /// of the agents above it.
    pub(crate) budgets: Vec<Arc<BudgetTracker>>,
    /// Whether what is said is recorded on the run's spans. A worker's
    /// answer is its caller's tool result, so it follows its caller.
    pub(crate) capture: Option<ContentCapture>,
    /// Who hears of the run's verdicts: its agent's hooks, and those of
    /// the agents above it.
    pub(crate) verdicts: VerdictHooks,
}

impl Inherited {
    /// These settings, with what is missing taken from `caller`. Budgets
    /// and verdict hooks add up: a worker's own limit does not lift its
    /// caller's, nor its own audit its caller's.
    fn under(&self, caller: &Self) -> Self {
        let mut merged = self.clone();
        if merged.dynamic.is_none() {
            merged.dynamic.clone_from(&caller.dynamic);
        }
        if merged.approver.is_none() {
            merged.approver.clone_from(&caller.approver);
            merged.approval_timeout = merged.approval_timeout.or(caller.approval_timeout);
        }
        if merged.pricing.is_none() {
            merged.pricing.clone_from(&caller.pricing);
        }
        merged.capture = merged.capture.or(caller.capture);
        merged.verdicts.extend(&caller.verdicts);
        for budget in &caller.budgets {
            if !merged.budgets.iter().any(|b| Arc::ptr_eq(b, budget)) {
                merged.budgets.push(Arc::clone(budget));
            }
        }
        merged
    }
}

impl fmt::Debug for Inherited {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the dynamic context and approver are trait objects.
        f.debug_struct("Inherited")
            .field("name", &self.name)
            .field("dynamic_context", &self.dynamic.is_some())
            .field("approver", &self.approver.is_some())
            .field("approval_timeout", &self.approval_timeout)
            .field("pricing", &self.pricing)
            .field("budgets", &self.budgets)
            .field("capture", &self.capture)
            .field("verdicts", &self.verdicts)
            .finish()
    }
}

/// Where a run sits: which session it works on, and for whom.
#[derive(Debug)]
pub(crate) struct Lineage {
    /// The run's own session key. A worker's is made up for the run.
    pub(crate) key: Arc<str>,
    /// The session the user is on: the key of the run at the top of the
    /// chain. Budgets, the memory scope, the dynamic context and tools go
    /// by it.
    pub(crate) owner: Arc<str>,
    /// The worker chain, outermost first (`subagent:a>subagent:b`); `None`
    /// for a run the host started.
    pub(crate) source: Option<Arc<str>>,
    pub(crate) settings: Arc<Inherited>,
}

impl Lineage {
    /// A run the host starts on `key`.
    pub(crate) fn root(key: impl Into<Arc<str>>, settings: &Arc<Inherited>) -> Self {
        let key = key.into();
        Self {
            owner: Arc::clone(&key),
            key,
            source: None,
            settings: Arc::clone(settings),
        }
    }

    /// A worker's run for `owner`, with the worker's `settings` only.
    pub(crate) fn worker(
        owner: Arc<str>,
        source: &Arc<str>,
        key: impl Into<Arc<str>>,
        settings: &Arc<Inherited>,
    ) -> Self {
        Self {
            key: key.into(),
            owner,
            source: Some(Arc::clone(source)),
            settings: Arc::clone(settings),
        }
    }

    /// A worker's run called from this one.
    pub(crate) fn child(&self, source: &Arc<str>, key: String, settings: &Inherited) -> Self {
        let source = match &self.source {
            Some(outer) => format!("{outer}>{source}").into(),
            None => Arc::clone(source),
        };
        Self {
            key: key.into(),
            owner: Arc::clone(&self.owner),
            source: Some(source),
            settings: Arc::new(settings.under(&self.settings)),
        }
    }

    /// A worker's run started from this one to go on without it. It does
    /// not take the approver: the user may be gone when it would ask.
    pub(crate) fn background(&self, source: &Arc<str>, key: String, settings: &Inherited) -> Self {
        let left = Inherited {
            approver: None,
            approval_timeout: None,
            ..(*self.settings).clone()
        };
        Self {
            settings: Arc::new(settings.under(&left)),
            ..self.child(source, key, settings)
        }
    }

    /// Whether the run is a worker's. Its history lives in the run alone:
    /// nothing is stored, so nothing is left behind however it ends.
    pub(crate) const fn is_worker(&self) -> bool {
        self.source.is_some()
    }

    /// The name of the worker that runs; `None` for a run the host
    /// started.
    pub(crate) fn worker_name(&self) -> Option<&str> {
        let own = self.source.as_deref()?.rsplit('>').next()?;
        Some(own.strip_prefix("subagent:").unwrap_or(own))
    }

    /// What the agent that runs goes by: its own name, else the worker's.
    pub(crate) fn agent_name(&self) -> Option<&str> {
        self.settings.name.as_deref().or_else(|| self.worker_name())
    }
}

/// The name of the agent whose run makes the tool call `cx` is for: its
/// [`name`](crate::AgentBuilder::name), or its worker name. For tools and
/// middleware that report who called.
pub fn calling_agent(cx: &ToolCx) -> Option<&str> {
    cx.host::<Lineage>()?.agent_name()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::BudgetLimit;

    #[test]
    fn a_worker_keeps_its_own_settings_and_takes_the_rest() {
        let shared = Arc::new(BudgetTracker::new(BudgetLimit::Tokens(10)));
        let own = Arc::new(BudgetTracker::unlimited());
        let caller = Inherited {
            name: Some("caller".into()),
            dynamic: Some(Arc::new(|_: &str| Some("caller".to_owned()))),
            approval_timeout: Some(Duration::from_secs(1)),
            pricing: Some(("big".into(), ModelPricing::new(1.0, 1.0))),
            budgets: vec![Arc::clone(&shared)],
            ..Inherited::default()
        };
        let worker = Inherited {
            pricing: Some(("small".into(), ModelPricing::new(0.1, 0.1))),
            budgets: vec![own, shared],
            ..Inherited::default()
        };
        let merged = worker.under(&caller);
        assert_eq!(merged.name, None, "a worker is not its caller");
        assert_eq!(merged.dynamic.unwrap().render("k").unwrap(), "caller");
        assert_eq!(merged.pricing.unwrap().0, "small");
        assert_eq!(merged.approval_timeout, Some(Duration::from_secs(1)));
        assert_eq!(merged.budgets.len(), 2, "a shared budget is charged once");
    }

    #[test]
    fn a_chain_names_every_hop_and_keeps_the_owner() {
        let settings = Arc::new(Inherited::default());
        let root = Lineage::root("user", &settings);
        assert!(!root.is_worker());
        let a = root.child(&"subagent:a".into(), "k1".into(), &settings);
        let b = a.child(&"subagent:b".into(), "k2".into(), &settings);
        assert_eq!(b.source.as_deref(), Some("subagent:a>subagent:b"));
        assert_eq!((&*b.owner, &*b.key), ("user", "k2"));
        assert_eq!((root.worker_name(), b.worker_name()), (None, Some("b")));
    }
}
