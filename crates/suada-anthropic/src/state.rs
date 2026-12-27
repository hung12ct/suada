//! The [`ProviderState`] this adapter keeps on an assistant message: the
//! reply's content blocks in order, so signed thinking blocks go back to
//! the API exactly where the model wrote them.
//!
//! Current models expect the previous assistant turn's thinking blocks
//! back during a tool loop, unchanged and in place, and check that the
//! conversation before each block is the one that produced it. The answer
//! text and tool calls already live on the [`Message`]; the state records
//! text verbatim (to keep the block boundaries) and tool calls by ID only.
//!
//! The data is a JSON array:
//! `[{"type":"thinking","thinking":"…","signature":"…"},
//!   {"type":"redacted_thinking","data":"…"},
//!   {"type":"text","text":"…"}, {"type":"tool_use","id":"toolu_…"},
//!   {"type":"prefix","data":"…"}]`, the last being the
//! [`Fingerprint`](crate::binding::Fingerprint) of the request that was
//! answered. A `{"type":"restart"}` in front says that the API refused the
//! thinking before this reply: none of it goes back again.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use suada_core::{Message, ProviderState};

use crate::PROVIDER;
use crate::binding::Fingerprint;

/// One recorded block, as written.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Recorded<'a> {
    /// The reply answered a request resent without thinking.
    Restart,
    Thinking {
        thinking: &'a str,
        signature: &'a str,
    },
    RedactedThinking {
        data: &'a str,
    },
    Text {
        text: &'a str,
    },
    ToolUse {
        id: &'a str,
    },
    /// The fingerprint of the request the reply answered.
    Prefix {
        data: Fingerprint,
    },
}

/// How the data of a reply with [`Recorded::Restart`] begins.
const RESTART: &[u8] = br#"[{"type":"restart"}"#;

/// Whether the API refused the thinking before `msg`. Without decoding it:
/// a request asks this of every message.
pub(crate) fn restarts(msg: &Message) -> bool {
    msg.provider_state
        .as_ref()
        .is_some_and(|s| s.provider == PROVIDER && s.data.starts_with(RESTART))
}

/// Encodes `blocks` as state, or `None` when they hold no thinking: the
/// message alone then says everything the API needs back. A restart is kept
/// all the same.
pub(crate) fn encode(blocks: &[Recorded<'_>]) -> Option<ProviderState> {
    let thinks = blocks.iter().any(|b| {
        matches!(
            b,
            Recorded::Thinking { .. } | Recorded::RedactedThinking { .. }
        )
    });
    let blocks = match blocks {
        _ if thinks => blocks,
        [restart @ Recorded::Restart, ..] => std::slice::from_ref(restart),
        _ => return None,
    };
    // Serializing borrowed strings into a Vec cannot fail.
    let data = serde_json::to_vec(blocks).ok()?;
    Some(ProviderState::new(PROVIDER, data))
}

/// One recorded block, as read back. Flat rather than a tagged enum so the
/// strings borrow from the message (signatures run to kilobytes).
#[derive(Debug, Deserialize)]
pub(crate) struct Stored<'a> {
    #[serde(rename = "type", borrow)]
    pub(crate) kind: Cow<'a, str>,
    #[serde(default, borrow)]
    pub(crate) thinking: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    pub(crate) signature: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    pub(crate) data: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    pub(crate) text: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    pub(crate) id: Option<Cow<'a, str>>,
}

/// The recorded blocks of `msg`, when it carries state this adapter wrote
/// and that still decodes.
pub(crate) fn decode(msg: &Message) -> Option<Vec<Stored<'_>>> {
    let state = msg
        .provider_state
        .as_ref()
        .filter(|s| s.provider == PROVIDER)?;
    serde_json::from_slice(&state.data).ok()
}
