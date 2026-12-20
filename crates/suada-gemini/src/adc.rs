//! Application Default Credentials through `gcp_auth`.

use std::fmt;
use std::sync::Arc;

use gcp_auth::TokenProvider;
use reqwest::header::HeaderValue;
use suada_core::{BoxFuture, LlmError};
use suada_llm::call::Credentials;

/// The scope Vertex AI takes.
/// Errors name Vertex AI, the only backend that takes tokens.
const PROVIDER: &str = "vertex";

const SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

/// OAuth tokens from Application Default Credentials: a service-account key
/// named by `GOOGLE_APPLICATION_CREDENTIALS`, the file `gcloud auth
/// application-default login` writes, the metadata server on Google Cloud,
/// or the `gcloud` command, in that order. Tokens are cached until they
/// expire.
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use std::sync::Arc;
///
/// use suada_gemini::{AdcCredentials, Gemini};
///
/// let llm = Gemini::vertex()
///     .credentials(Arc::new(AdcCredentials::new().await?))
///     .build()?; // reads GOOGLE_CLOUD_PROJECT
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct AdcCredentials {
    provider: Arc<dyn TokenProvider>,
}

impl AdcCredentials {
    /// Finds the credentials.
    ///
    /// # Errors
    ///
    /// When none of the sources gives one; the error names each.
    pub async fn new() -> Result<Self, gcp_auth::Error> {
        Ok(Self {
            provider: gcp_auth::provider().await?,
        })
    }

    /// Credentials from a `gcp_auth` provider already built (a custom
    /// service account).
    pub fn from_provider(provider: Arc<dyn TokenProvider>) -> Self {
        Self { provider }
    }
}

impl fmt::Debug for AdcCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdcCredentials").finish_non_exhaustive()
    }
}

/// Sorts a failed token fetch: a token service that could not be reached,
/// or answered with a failure, may answer next time; anything else (no
/// credentials found, a file that does not parse, a bad key) is
/// configuration.
///
/// `gcp_auth` names these cases only by variant and message: `Other("HTTP
/// request failed")` after its own retries, `Http` for a body cut short,
/// `Str("token request failed")` for any status but success (revoked
/// credentials too, which then fail after the retries instead of at once).
fn token_error(err: gcp_auth::Error) -> LlmError {
    let unreachable = matches!(
        &err,
        gcp_auth::Error::Other("HTTP request failed", _)
            | gcp_auth::Error::Http(..)
            | gcp_auth::Error::Str("token request failed")
    );
    if unreachable {
        return LlmError::Transport {
            provider: PROVIDER.into(),
            source: Box::new(err),
        };
    }
    LlmError::Auth {
        provider: PROVIDER.into(),
        message: format!("fetching an access token: {err}"),
    }
}

impl Credentials for AdcCredentials {
    fn authorization(&self) -> BoxFuture<'_, Result<HeaderValue, LlmError>> {
        Box::pin(async move {
            let token = self.provider.token(&[SCOPE]).await.map_err(token_error)?;
            let mut value =
                HeaderValue::from_str(&format!("Bearer {}", token.as_str())).map_err(|_| {
                    LlmError::Auth {
                        provider: PROVIDER.into(),
                        message: "the access token is not a valid header value".into(),
                    }
                })?;
            value.set_sensitive(true);
            Ok(value)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unreachable_token_service_is_transient_and_a_missing_setup_is_not() {
        let io = || std::io::Error::other("x");
        let transient = [
            gcp_auth::Error::Other("HTTP request failed", Box::new(io())),
            gcp_auth::Error::Str("token request failed"),
        ];
        for err in transient {
            let got = token_error(err);
            assert!(matches!(got, LlmError::Transport { .. }), "{got:?}");
            assert!(got.is_transient());
        }
        let setup = [
            gcp_auth::Error::Io("failed to open credentials file", io()),
            gcp_auth::Error::Str("running `gcloud` command failed"),
            gcp_auth::Error::Other("failed to parse PKCS#8 RSA key pair", Box::new(io())),
        ];
        for err in setup {
            let got = token_error(err);
            assert!(matches!(got, LlmError::Auth { .. }), "{got:?}");
        }
    }
}
