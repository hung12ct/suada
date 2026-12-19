//! The system prompt a store reads into every history.

use suada_core::{Message, Role};

/// Marks the prompt version in the system message, as an HTML comment the
/// model ignores and an operator can grep stored sessions for (Go's
/// `promptVersionPrefix`).
const VERSION_OPEN: &str = "<!-- prompt-version:";
const VERSION_CLOSE: &str = " -->\n";

/// A store's system prompt, already stamped with its version.
#[derive(Debug, Clone, Default)]
pub(crate) struct SystemPrompt {
    text: Option<String>,
    version: Option<String>,
    /// `text` with the version stamp, what reads put in.
    stamped: Option<String>,
}

impl SystemPrompt {
    pub(crate) fn set_text(&mut self, text: String) {
        self.text = Some(text);
        self.restamp();
    }

    pub(crate) fn set_version(&mut self, version: String) {
        self.version = Some(version).filter(|v| !v.is_empty());
        self.restamp();
    }

    fn restamp(&mut self) {
        self.stamped = self.text.as_ref().map(|text| match &self.version {
            Some(version) => format!("{VERSION_OPEN}{version}{VERSION_CLOSE}{text}"),
            None => text.clone(),
        });
    }

    /// The prompt reads put in, if any.
    pub(crate) fn text(&self) -> Option<&str> {
        self.stamped.as_deref()
    }

    /// Whether a read of `stored` puts the prompt in front of it, rather
    /// than over its head.
    pub(crate) fn prepends(&self, stored: &[Message]) -> bool {
        self.text.is_some() && stored.first().is_none_or(Message::is_compaction)
    }

    /// `history` as a read returns it: a stored system message at the head
    /// has its text replaced by the prompt, so a changed prompt reaches
    /// existing sessions; a compaction record there keeps its summary,
    /// with the prompt read in front; an empty history is the prompt alone.
    /// Without a prompt, `history` is returned as stored.
    pub(crate) fn apply(&self, history: &mut Vec<Message>) {
        let Some(prompt) = self.text() else { return };
        match history.first_mut() {
            Some(first) if first.is_compaction() => {
                history.insert(0, Message::system(prompt));
            }
            Some(first) if first.role == Role::System => {
                first.content.clear();
                first.content.push_str(prompt);
            }
            Some(_) => {}
            None => history.push(Message::system(prompt)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_version_stamps_the_prompt_and_an_empty_one_does_not() {
        let mut prompt = SystemPrompt::default();
        prompt.set_version("v3".into());
        assert_eq!(prompt.text(), None, "a version alone puts in nothing");
        prompt.set_text("Be terse.".into());
        assert_eq!(prompt.text(), Some("<!-- prompt-version:v3 -->\nBe terse."));
        prompt.set_version(String::new());
        assert_eq!(prompt.text(), Some("Be terse."));
    }
}
