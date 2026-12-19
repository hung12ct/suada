//! Classifying the errors a stream reports after its HTTP 200.

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::Value;
use suada_core::LlmError;
use suada_llm::http::status_error;

/// Classifies `error`, the JSON object an API sends inside a stream, as the
/// HTTP error it would have been: by the status some routers repeat in
/// `code`, or the one `OpenAI` documents for the code or type.
pub(crate) fn in_stream(provider: Cow<'static, str>, error: &str) -> LlmError {
    #[derive(Deserialize)]
    struct Detail {
        #[serde(default)]
        code: Value,
        #[serde(default, rename = "type")]
        kind: Value,
    }
    let status = serde_json::from_str::<Detail>(error)
        .ok()
        .and_then(|d| status_of(&d.code).or_else(|| status_of(&d.kind)))
        .unwrap_or(500);
    let body = format!(r#"{{"error":{error}}}"#);
    status_error(provider, status, None, body.as_bytes())
}

fn status_of(code: &Value) -> Option<u16> {
    if let Some(status) = code.as_u64() {
        return u16::try_from(status)
            .ok()
            .filter(|s| (400..600).contains(s));
    }
    Some(match code.as_str()? {
        "invalid_api_key" | "account_deactivated" | "authentication_error" => 401,
        "permission_error" => 403,
        "model_not_found" | "not_found_error" => 404,
        "rate_limit_exceeded"
        | "rate_limit_error"
        | "slow_down"
        | "insufficient_quota"
        | "credit_balance_exhausted"
        | "project_spend_limit_exceeded"
        | "organization_spend_limit_exceeded" => 429,
        "server_is_overloaded" | "service_unavailable_error" => 503,
        "server_error" => 500,
        // `invalid_prompt`, `invalid_image_url`, `unsupported_file`, …: the
        // request is at fault, and a retry meets the same.
        "context_length_exceeded"
        | "string_above_max_length"
        | "failed_to_download_image"
        | "empty_image_file"
        | "data_residency_mismatch" => 400,
        s if s.starts_with("invalid_")
            || s.starts_with("unsupported_")
            || s.starts_with("image_")
            || s.ends_with("_policy")
            || s.ends_with("_policy_violation") =>
        {
            400
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_stream_errors_classify_like_http_ones() {
        for (error, want, transient) in [
            (r#"{"code":"server_error","message":"m"}"#, Some(500), true),
            (
                r#"{"code":"rate_limit_exceeded","message":"m"}"#,
                Some(429),
                true,
            ),
            (
                r#"{"code":"insufficient_quota","message":"m"}"#,
                Some(429),
                false,
            ),
            (
                r#"{"code":null,"type":"invalid_request_error","message":"m"}"#,
                Some(400),
                false,
            ),
            (
                r#"{"code":"empty_image_file","message":"m"}"#,
                Some(400),
                false,
            ),
            (r#"{"code":"bio_policy","message":"m"}"#, Some(400), false),
            (r#"{"code":502,"message":"m"}"#, Some(502), true),
            (r#"{"code":401,"message":"m"}"#, None, false),
            (r#"{"code":"brand_new","message":"m"}"#, Some(500), true),
            (r#""just text""#, Some(500), true),
        ] {
            let err = in_stream("t".into(), error);
            let status = match &err {
                LlmError::Status { status, .. } => Some(*status),
                LlmError::Auth { .. } => None,
                other => panic!("{other:?}"),
            };
            assert_eq!((status, err.is_transient()), (want, transient), "{error}");
        }
    }
}
