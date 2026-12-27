//! Fingerprints of the conversation before a reply.
//!
//! Current models sign each thinking block for the conversation that
//! produced it: the system prompt, the tools and every message before the
//! block. Sent back after any of those changed (a trimmed tool result, new
//! memory notes in the system prompt, a hint that was there for one
//! request), the block fails the whole request with a 400, and every later
//! one, since it stays in the history. So each reply's state records the
//! fingerprint of the request it answered, and its thinking is sent back
//! only behind the same one.
//!
//! The fingerprint covers the earlier thinking blocks as sent, because a
//! block is also bound to the one before it, and leaves out cache
//! breakpoints, which are not part of the conversation. The API can drop
//! mismatched blocks itself, but only behind a beta header that gateways
//! may refuse.
//!
//! What the adapter cannot see (an image URL that now serves other bytes, a
//! gateway that rewrites prompts) it learns from the refusal: the call is
//! sent once more without any thinking ([`is_refusal`]).

use std::{fmt, io};

use serde::{Serialize, Serializer};
use sha2::{Digest as _, Sha256};
use suada_core::LlmError;

/// Hashes a request in the order the API reads it: tools, system prompt,
/// messages.
#[derive(Clone)]
pub(crate) struct PrefixHasher(Sha256);

impl PrefixHasher {
    pub(crate) fn new<T: Serialize>(tools: &[T]) -> Self {
        let mut this = Self(Sha256::new());
        this.add("tools", &tools);
        this
    }

    /// Adds `block`, which `role` says.
    pub(crate) fn add(&mut self, role: impl Serialize, block: &impl Serialize) {
        // JSON delimits itself, so no two sequences of pairs hash alike.
        let written = serde_json::to_writer(Sink(&mut self.0), &(role, block));
        // The sink takes everything, and the same blocks are serialized
        // into the body, where a failure is reported.
        debug_assert!(written.is_ok(), "hashing a block: {written:?}");
    }

    /// The fingerprint of everything added so far.
    pub(crate) fn fingerprint(&self) -> Fingerprint {
        let digest = self.0.clone().finalize();
        let mut half = [0; 16];
        for (to, from) in half.iter_mut().zip(digest.iter()) {
            *to = *from;
        }
        Fingerprint(half)
    }
}

/// What a request said before the reply: half a SHA-256 digest, since
/// chance collisions are all there is to avoid. Stored as 32 hex digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fingerprint([u8; 16]);

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

impl Serialize for Fingerprint {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// Whether the API refused a request over the thinking in it: written in
/// another conversation, signed by another service, or altered. There is no
/// error code to tell by. A match too many costs one more request.
pub(crate) fn is_refusal(err: &LlmError) -> bool {
    matches!(err, LlmError::Status { status: 400, message, .. }
        if message.contains("thinking")
            && (message.contains("`signature`") || message.contains("cannot be modified")))
}

struct Sink<'a>(&'a mut Sha256);

impl io::Write for Sink<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
