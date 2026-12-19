//! The Responses API.

pub(crate) mod request;
pub(crate) mod response;

/// This API's tag in stored state.
const STATE: &str = "responses";

/// What separates the texts of two output items in one reply.
const ITEM_BREAK: &str = "\n\n";
