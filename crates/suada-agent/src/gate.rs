//! What decides whether a tool call runs: the permission policy, the
//! approval gate, and plan mode, configured once per agent. The gate
//! itself runs in [`turn`](crate::turn)'s waves.

use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use serde_json::value::RawValue;
use suada_core::ToolSpec;
use suada_tools::Registry;

use crate::approval::{Approver, PlanApprover};
use crate::permission::{Permission, PermissionPolicy};
use crate::text;

/// How an agent decides on tool calls that need approval.
#[derive(Default)]
pub(crate) struct GateConfig {
    pub(crate) permissions: Option<Box<dyn PermissionPolicy>>,
    pub(crate) approver: Option<Box<dyn Approver>>,
    /// How long a prompt waits for the approver.
    pub(crate) timeout: Option<Duration>,
    /// Calls that need approval end the run instead of waiting.
    pub(crate) defer: bool,
    pub(crate) plan_approver: Option<Box<dyn PlanApprover>>,
}

impl GateConfig {
    /// The policy's decision on a call; [`Permission::Prompt`] without one.
    pub(crate) fn permission(&self, tool: &str, arguments: &str) -> Permission {
        self.permissions
            .as_ref()
            .map_or(Permission::Prompt, |p| p.check(tool, arguments))
    }
}

impl fmt::Debug for GateConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the policy and approvers are trait objects.
        f.debug_struct("GateConfig")
            .field("permissions", &self.permissions.is_some())
            .field("approver", &self.approver.is_some())
            .field("timeout", &self.timeout)
            .field("defer", &self.defer)
            .field("plan_approver", &self.plan_approver.is_some())
            .finish()
    }
}

/// The sessions in plan mode, and the tool list their requests carry.
#[derive(Default)]
pub(crate) struct PlanModes {
    /// How many sessions are in plan mode: zero spares the lock on every
    /// model and tool call of an agent that never uses plan mode.
    count: AtomicUsize,
    sessions: Mutex<HashSet<String>>,
    /// The agent's tools plus `exit_plan_mode`, built on first use.
    specs: OnceLock<Vec<ToolSpec>>,
}

impl PlanModes {
    pub(crate) fn is_on(&self, key: &str) -> bool {
        self.count.load(Ordering::Acquire) > 0 && self.lock().contains(key)
    }

    pub(crate) fn set(&self, key: &str, on: bool) {
        let mut sessions = self.lock();
        if on {
            if !sessions.contains(key) {
                sessions.insert(key.to_owned());
            }
        } else {
            sessions.remove(key);
        }
        self.count.store(sessions.len(), Ordering::Release);
    }

    /// The tools a request in plan mode offers: the agent's, and
    /// `exit_plan_mode` unless a tool of that name is registered.
    pub(crate) fn specs<'r>(&'r self, tools: &'r Registry) -> &'r [ToolSpec] {
        if tools.get(text::EXIT_PLAN_MODE).is_some() {
            return tools.specs();
        }
        self.specs.get_or_init(|| with_plan_tool(tools))
    }

    fn lock(&self) -> MutexGuard<'_, HashSet<String>> {
        // Each critical section is one set operation.
        self.sessions.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// `tools`' definitions and `exit_plan_mode`'s.
/// The tools a request in plan mode offers from `tools`, a subset of the
/// agent's (a run's selection), built afresh: [`PlanModes`] caches only the
/// agent's list.
pub(crate) fn plan_specs_of(tools: &Registry) -> Vec<ToolSpec> {
    if tools.get(text::EXIT_PLAN_MODE).is_some() {
        return tools.specs().to_vec();
    }
    with_plan_tool(tools)
}

fn with_plan_tool(tools: &Registry) -> Vec<ToolSpec> {
    let mut specs = Vec::with_capacity(tools.len() + 1);
    specs.extend_from_slice(tools.specs());
    // A constant that parses; the fallback keeps E4 without a panic.
    if let Ok(parameters) = RawValue::from_string(text::EXIT_PLAN_MODE_PARAMETERS.to_owned()) {
        specs.push(ToolSpec::new(
            text::EXIT_PLAN_MODE,
            text::EXIT_PLAN_MODE_DESCRIPTION,
            parameters,
        ));
    }
    specs
}

impl fmt::Debug for PlanModes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanModes")
            .field("sessions", &self.count.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_mode_is_per_session() {
        let modes = PlanModes::default();
        assert!(!modes.is_on("a"));
        modes.set("a", true);
        modes.set("a", true);
        assert!(modes.is_on("a") && !modes.is_on("b"));
        modes.set("b", false);
        modes.set("a", false);
        assert!(!modes.is_on("a"));
        assert_eq!(modes.count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn plan_mode_offers_exit_plan_mode_once() {
        let modes = PlanModes::default();
        let tools = Registry::default();
        let specs = modes.specs(&tools);
        assert_eq!(specs.len(), 1);
        let exit = &specs[0];
        assert_eq!(exit.name, text::EXIT_PLAN_MODE);
        let schema: serde_json::Value = serde_json::from_str(exit.parameters.get()).unwrap();
        assert_eq!(schema["required"][0], "plan");
    }
}
