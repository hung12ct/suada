//! [`PermissionPolicy`]: which tool calls run, ask first, or never run.

use std::sync::Arc;

use crate::error::AgentError;

/// What a [`PermissionPolicy`] decides for one tool call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Permission {
    /// No opinion: the call asks for approval if its tool
    /// [requires confirmation](suada_tools::ToolDescriptor::requires_confirmation),
    /// and runs otherwise.
    #[default]
    Prompt,
    /// Runs without asking, even when its tool requires confirmation.
    Allow,
    /// Never runs: the model reads that the policy refused it, which it
    /// should not retry.
    Deny,
    /// Asks for approval even though its tool does not require it, so a
    /// tool that is harmless for most arguments can still be gated on the
    /// few that are not.
    Confirm,
}

/// Decides, before approval is asked, whether a tool call may run. The
/// loop consults it for every call (with
/// [`<output_of:>`](crate::AgentBuilder::tool_chaining_hint) references
/// already resolved), including calls it would start early (see
/// [`speculative_tools`](crate::AgentBuilder::speculative_tools)): only a
/// call the policy neither denies nor gates starts early. It runs on the
/// loop's task, so it must be quick.
///
/// Implemented for closures, and by [`PermissionRules`]:
///
/// ```
/// use suada_agent::Permission;
///
/// let read_only = |tool: &str, _arguments: &str| {
///     if tool.starts_with("read_") { Permission::Allow } else { Permission::Deny }
/// };
/// # let _: &dyn suada_agent::PermissionPolicy = &read_only;
/// ```
pub trait PermissionPolicy: Send + Sync {
    /// The decision for a call of `tool` with `arguments` (JSON text).
    fn check(&self, tool: &str, arguments: &str) -> Permission;
}

impl<F> PermissionPolicy for F
where
    F: Fn(&str, &str) -> Permission + Send + Sync,
{
    fn check(&self, tool: &str, arguments: &str) -> Permission {
        self(tool, arguments)
    }
}

impl<T: PermissionPolicy + ?Sized> PermissionPolicy for Arc<T> {
    fn check(&self, tool: &str, arguments: &str) -> Permission {
        (**self).check(tool, arguments)
    }
}

/// A [`PermissionPolicy`] from patterns: deny rules first, then allow
/// rules, then confirm rules; the first match decides, and a call no rule
/// matches gets [`Permission::Prompt`].
///
/// A pattern is `tool`, matching every call of the tool, or `tool(glob)`,
/// matching calls whose arguments, as the model wrote the JSON text, match
/// `glob`: `*` stands for any run of characters, `?` for one character,
/// and everything else for itself. `tool()` is refused as ambiguous: write
/// `tool` or `tool(*)`.
///
/// Rules match the raw JSON text, so they are a convenience, not a
/// sandbox: spacing, key order or a JSON escape (`"rm -r\u0066"`) gets a
/// call past a deny rule written for one spelling. Gate dangerous tools
/// with [`requires_confirmation`](suada_tools::ToolDescriptor::requires_confirmation)
/// or a [`PermissionPolicy`] that parses the arguments.
///
/// ```
/// use suada_agent::{Permission, PermissionPolicy as _, PermissionRules};
///
/// let rules = PermissionRules::new()
///     .allow([r#"shell(*"git status"*)"#])?
///     .deny(["shell(*rm -rf*)", "drop_table"])?
///     .confirm([r#"write_file(*"/etc/*"*)"#])?;
/// assert_eq!(rules.check("shell", r#"{"cmd":"git status"}"#), Permission::Allow);
/// assert_eq!(rules.check("shell", r#"{"cmd":"rm -rf /"}"#), Permission::Deny);
/// assert_eq!(rules.check("write_file", r#"{"path":"/etc/hosts"}"#), Permission::Confirm);
/// assert_eq!(rules.check("write_file", r#"{"path":"notes.md"}"#), Permission::Prompt);
/// # Ok::<(), suada_agent::AgentError>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PermissionRules {
    deny: Vec<Rule>,
    allow: Vec<Rule>,
    confirm: Vec<Rule>,
}

impl PermissionRules {
    /// Rules that match nothing.
    pub const fn new() -> Self {
        Self {
            deny: Vec::new(),
            allow: Vec::new(),
            confirm: Vec::new(),
        }
    }

    /// Adds patterns whose calls run without asking.
    ///
    /// # Errors
    ///
    /// [`AgentError::InvalidPermissionRule`] for a malformed pattern; no
    /// pattern of the call is added then.
    pub fn allow<I>(mut self, patterns: I) -> Result<Self, AgentError>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        Rule::parse_into(&mut self.allow, patterns)?;
        Ok(self)
    }

    /// Adds patterns whose calls never run. Deny rules win over the others.
    ///
    /// # Errors
    ///
    /// As for [`allow`](Self::allow).
    pub fn deny<I>(mut self, patterns: I) -> Result<Self, AgentError>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        Rule::parse_into(&mut self.deny, patterns)?;
        Ok(self)
    }

    /// Adds patterns whose calls ask for approval. An allow rule matching
    /// the same call wins, so a broad confirm rule can be narrowed.
    ///
    /// # Errors
    ///
    /// As for [`allow`](Self::allow).
    pub fn confirm<I>(mut self, patterns: I) -> Result<Self, AgentError>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        Rule::parse_into(&mut self.confirm, patterns)?;
        Ok(self)
    }
}

impl PermissionPolicy for PermissionRules {
    fn check(&self, tool: &str, arguments: &str) -> Permission {
        let matches = |rules: &[Rule]| rules.iter().any(|r| r.matches(tool, arguments));
        if matches(&self.deny) {
            Permission::Deny
        } else if matches(&self.allow) {
            Permission::Allow
        } else if matches(&self.confirm) {
            Permission::Confirm
        } else {
            Permission::Prompt
        }
    }
}

/// One parsed pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Rule {
    tool: String,
    /// `None` matches any arguments.
    glob: Option<Vec<char>>,
}

impl Rule {
    /// Parses `tool` or `tool(glob)`; the glob runs to the last `)`, so it
    /// may hold parentheses itself.
    fn parse(pattern: &str) -> Result<Self, AgentError> {
        let invalid = |reason| AgentError::InvalidPermissionRule {
            rule: pattern.to_owned(),
            reason,
        };
        let text = pattern.trim();
        if text.is_empty() {
            return Err(invalid("empty rule"));
        }
        let Some((tool, rest)) = text.split_once('(') else {
            if text.contains(')') {
                return Err(invalid("')' without '('"));
            }
            return Ok(Self {
                tool: text.to_owned(),
                glob: None,
            });
        };
        let Some(glob) = rest.strip_suffix(')') else {
            return Err(invalid("missing closing ')'"));
        };
        let tool = tool.trim();
        if tool.is_empty() {
            return Err(invalid("empty tool name"));
        }
        if glob.is_empty() {
            return Err(invalid(
                "empty argument pattern; use the tool name, or `(*)`",
            ));
        }
        Ok(Self {
            tool: tool.to_owned(),
            glob: Some(glob.chars().collect()),
        })
    }

    fn parse_into<I>(rules: &mut Vec<Self>, patterns: I) -> Result<(), AgentError>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let parsed = patterns
            .into_iter()
            .map(|p| Self::parse(p.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        rules.extend(parsed);
        Ok(())
    }

    fn matches(&self, tool: &str, arguments: &str) -> bool {
        self.tool == tool
            && self
                .glob
                .as_deref()
                .is_none_or(|g| glob_match(g, arguments))
    }
}

/// Whether `text` matches `pattern`, where `*` is any run of characters
/// and `?` one character. Backtracks to the last `*` only, so it runs in
/// time linear in both lengths times the stars, with no allocation. (Go
/// matches bytes, so its `?` cannot match a non-ASCII character.)
fn glob_match(pattern: &[char], text: &str) -> bool {
    // The character at byte offset `at` of `text`.
    let char_at = |at: usize| text.get(at..).and_then(|rest| rest.chars().next());
    let (mut p, mut t) = (0, 0);
    // Where the last `*` was, and the byte offset of the text it covers up
    // to.
    let mut star: Option<(usize, usize)> = None;
    while let Some(c) = char_at(t) {
        match pattern.get(p) {
            Some('*') => {
                star = Some((p, t));
                p += 1;
            }
            Some(&want) if want == '?' || want == c => {
                p += 1;
                t += c.len_utf8();
            }
            _ => match star {
                Some((sp, st)) => {
                    // The star swallows one more character.
                    let next = st + char_at(st).map_or(1, char::len_utf8);
                    star = Some((sp, next));
                    p = sp + 1;
                    t = next;
                }
                None => return false,
            },
        }
    }
    pattern
        .get(p..)
        .is_some_and(|rest| rest.iter().all(|&c| c == '*'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glob(pattern: &str, text: &str) -> bool {
        glob_match(&pattern.chars().collect::<Vec<_>>(), text)
    }

    #[test]
    fn glob_matches_stars_and_single_characters() {
        assert!(glob("*", ""));
        assert!(glob("a*c", "abbbc"));
        assert!(glob("a*c", "ac"));
        assert!(!glob("a*c", "abd"));
        assert!(glob("*rm ?rf*", r#"{"cmd":"rm -rf /"}"#));
        assert!(glob("a*b*c", "a_b_b_c"));
        assert!(!glob("a?c", "ac"));
        // `?` is one character, not one byte.
        assert!(glob("caf?", "café"));
    }

    #[test]
    fn deny_wins_then_allow_then_confirm() {
        let rules = PermissionRules::new()
            .allow(["shell", r#"write(*"/tmp/*"*)"#])
            .unwrap()
            .deny([r"shell(*rm*)"])
            .unwrap()
            .confirm(["write"])
            .unwrap();
        assert_eq!(rules.check("shell", r#"{"cmd":"rm x"}"#), Permission::Deny);
        assert_eq!(rules.check("shell", r#"{"cmd":"ls"}"#), Permission::Allow);
        assert_eq!(
            rules.check("write", r#"{"path":"/tmp/a"}"#),
            Permission::Allow
        );
        assert_eq!(
            rules.check("write", r#"{"path":"/var/a"}"#),
            Permission::Confirm
        );
        assert_eq!(rules.check("read", "{}"), Permission::Prompt);
    }

    #[test]
    fn malformed_patterns_are_refused_whole() {
        for (pattern, reason) in [
            ("  ", "empty rule"),
            ("shell(*rm*", "missing closing ')'"),
            ("shell)", "')' without '('"),
            (
                "shell()",
                "empty argument pattern; use the tool name, or `(*)`",
            ),
            ("(x)", "empty tool name"),
        ] {
            let err = PermissionRules::new().deny(["ok", pattern]).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!("agent: invalid permission rule {pattern:?}: {reason}")
            );
        }
        // A glob may hold parentheses; it runs to the last `)`.
        let rules = PermissionRules::new().deny(["f(*(x)*)"]).unwrap();
        assert_eq!(rules.check("f", "a(x)b"), Permission::Deny);
    }
}
