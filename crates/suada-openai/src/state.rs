//! The [`ProviderState`] this adapter keeps on an assistant message: the
//! model's reasoning, which the API that wrote it wants back in place.
//!
//! The data is a JSON object tagged with the API, so a reply from one is
//! never replayed to the other:
//!
//! - `{"api":"chat","details":[…]}` or
//!   `{"api":"chat","field":"reasoning_content","text":"…"}`: what a
//!   compatible endpoint streamed beside the answer, under its own name.
//! - `{"api":"responses","items":[…]}`: the reply's output items in order,
//!   reasoning verbatim, text and calls by what identifies them.

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use suada_core::{Message, ProviderState};

use crate::config::Settings;
use crate::wire::Str;

/// The state a message may carry, as written.
#[derive(Debug, Serialize)]
#[serde(tag = "api", rename_all = "lowercase")]
pub(crate) enum Written<'a> {
    Chat {
        #[serde(skip_serializing_if = "<[_]>::is_empty")]
        details: &'a [serde_json::Map<String, serde_json::Value>],
        #[serde(skip_serializing_if = "Option::is_none")]
        field: Option<&'static str>,
        #[serde(skip_serializing_if = "str::is_empty")]
        text: &'a str,
    },
    Responses {
        items: &'a [Item],
    },
}

/// One output item of a Responses reply.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Item {
    /// The item as received.
    Reasoning {
        item: Box<RawValue>,
    },
    Message {
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        phase: Option<String>,
        text: String,
    },
    FunctionCall {
        id: String,
        call_id: String,
    },
}

/// The state as read back, flat so its strings borrow from the message.
#[derive(Debug, Deserialize)]
pub(crate) struct Stored<'a> {
    #[serde(borrow)]
    pub(crate) api: Str<'a>,
    #[serde(default, borrow)]
    pub(crate) details: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(crate) field: Option<Str<'a>>,
    #[serde(default, borrow)]
    pub(crate) text: Option<Str<'a>>,
    #[serde(default, borrow)]
    pub(crate) items: Vec<StoredItem<'a>>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct StoredItem<'a> {
    #[serde(rename = "type", borrow)]
    pub(crate) kind: Str<'a>,
    #[serde(default, borrow)]
    pub(crate) item: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(crate) id: Option<Str<'a>>,
    #[serde(default, borrow)]
    pub(crate) call_id: Option<Str<'a>>,
    #[serde(default, borrow)]
    pub(crate) phase: Option<Str<'a>>,
    #[serde(default, borrow)]
    pub(crate) text: Option<Str<'a>>,
}

impl Written<'_> {
    pub(crate) fn encode(&self, settings: &Settings) -> Option<ProviderState> {
        // Serializing strings and JSON into a Vec cannot fail.
        let data = serde_json::to_vec(self).ok()?;
        Some(ProviderState::new(settings.provider.as_ref(), data))
    }
}

/// The state of `msg`, when this endpoint wrote it through `api` and it
/// still decodes.
pub(crate) fn decode<'a>(settings: &Settings, api: &str, msg: &'a Message) -> Option<Stored<'a>> {
    let state = msg
        .provider_state
        .as_ref()
        .filter(|s| s.provider == settings.provider)?;
    serde_json::from_slice::<Stored<'_>>(&state.data)
        .ok()
        .filter(|stored| &*stored.api == api)
}
