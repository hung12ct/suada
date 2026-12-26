//! An [`AuditLog`] from `SUADA_AUDIT_*` variables.

use std::env::VarError;

use percent_encoding::percent_decode_str;

use super::{OtlpProtocol, OtlpSink, SCOPE, config};
use crate::error::Error;
use crate::log::AuditLog;
use crate::record::SigningKey;

const ENDPOINT: &str = "SUADA_AUDIT_ENDPOINT";
const REQUIRED: &str = "SUADA_AUDIT_REQUIRED";
const PROTOCOL: &str = "SUADA_AUDIT_PROTOCOL";
const HEADERS: &str = "SUADA_AUDIT_HEADERS";
const KEY: &str = "SUADA_AUDIT_HMAC_KEY";
const SERVICE: &str = "SUADA_AUDIT_SERVICE_NAME";
const CA_FILE: &str = "SUADA_AUDIT_CA_FILE";
const CERT_FILE: &str = "SUADA_AUDIT_CERT_FILE";
const KEY_FILE: &str = "SUADA_AUDIT_KEY_FILE";

const VARIABLES: [&str; 9] = [
    ENDPOINT, REQUIRED, PROTOCOL, HEADERS, KEY, SERVICE, CA_FILE, CERT_FILE, KEY_FILE,
];

impl AuditLog {
    /// A log to the collector the environment names, or `None` when it
    /// names none, so that a program can leave auditing to its
    /// configuration. Its health goes to the process-wide OpenTelemetry
    /// meter provider.
    ///
    /// | Variable | |
    /// |---|---|
    /// | `SUADA_AUDIT_ENDPOINT` | the collector, `https://host:4318`; turns auditing on |
    /// | `SUADA_AUDIT_REQUIRED` | `true`: no endpoint is an error, not "off" |
    /// | `SUADA_AUDIT_PROTOCOL` | `http/protobuf` (where built in, the default) or `grpc` |
    /// | `SUADA_AUDIT_HEADERS` | `name=value,…`, values percent-encoded |
    /// | `SUADA_AUDIT_HMAC_KEY` | the [`SigningKey`], 16 bytes or more |
    /// | `SUADA_AUDIT_SERVICE_NAME` | else `OTEL_SERVICE_NAME`, else `suada` |
    /// | `SUADA_AUDIT_CA_FILE` | PEM authorities to trust, in place of the platform's |
    /// | `SUADA_AUDIT_CERT_FILE`, `SUADA_AUDIT_KEY_FILE` | PEM client certificate and key |
    ///
    /// # Errors
    ///
    /// A variable that cannot be used, or as [`AuditLogBuilder::build`].
    ///
    /// [`AuditLogBuilder::build`]: crate::AuditLogBuilder::build
    pub fn from_env() -> Result<Option<Self>, Error> {
        // Read as unset, a garbled variable would switch auditing or
        // signing off.
        for name in VARIABLES {
            if let Err(VarError::NotUnicode(_)) = std::env::var(name) {
                return Err(config(name, "is not Unicode"));
            }
        }
        let env = |name: &str| std::env::var(name).ok();
        let Some((sink, key)) = settings(&env)? else {
            return Ok(None);
        };
        let mut log = Self::builder(sink).meter(opentelemetry::global::meter(SCOPE));
        if let Some(key) = key {
            log = log.signing_key(key);
        }
        log.build().map(Some)
    }
}

/// `env` is injected, so tests need not change the process's.
fn settings(
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<(OtlpSink, Option<SigningKey>)>, Error> {
    let var = |name: &str| {
        let value = env(name)?;
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };
    let Some(endpoint) = var(ENDPOINT) else {
        return match var(REQUIRED).as_deref() {
            None | Some("false" | "0") => Ok(None),
            Some("true" | "1") => Err(config(ENDPOINT, "is not set, and auditing is required")),
            // Read as "off", a typo would switch the trail off.
            Some(_) => Err(config(REQUIRED, "want true or false")),
        };
    };
    let service = var(SERVICE)
        .or_else(|| var("OTEL_SERVICE_NAME"))
        .unwrap_or_else(|| "suada".to_owned());
    let mut sink = OtlpSink::builder(endpoint).service_name(service);
    match var(PROTOCOL).as_deref() {
        None => {}
        Some("http/protobuf") => sink = sink.protocol(OtlpProtocol::Http),
        Some("grpc") => sink = sink.protocol(OtlpProtocol::Grpc),
        Some(_) => return Err(config(PROTOCOL, "want http/protobuf or grpc")),
    }
    for pair in var(HEADERS).iter().flat_map(|all| all.split(',')) {
        let Some((name, value)) = pair.split_once('=') else {
            return Err(config(HEADERS, "want name=value pairs"));
        };
        let value = percent_decode_str(value.trim())
            .decode_utf8()
            .map_err(|_| config(HEADERS, "a value does not decode as UTF-8"))?;
        sink = sink.header(name.trim(), value);
    }
    let file = |name: &str| {
        var(name)
            .map(|path| std::fs::read(path).map_err(|err| config(name, err)))
            .transpose()
    };
    if let Some(pem) = file(CA_FILE)? {
        sink = sink.ca_certificate(pem);
    }
    match (file(CERT_FILE)?, file(KEY_FILE)?) {
        (None, None) => {}
        (Some(certificate), Some(key)) => sink = sink.client_identity(certificate, key),
        _ => return Err(config(CERT_FILE, "goes with SUADA_AUDIT_KEY_FILE")),
    }
    let key = match (var(KEY), env(KEY)) {
        // A secret that did not arrive must not turn signing off.
        (None, Some(_)) => return Err(config(KEY, "is empty")),
        (key, _) => key.map(SigningKey::new).transpose()?,
    };
    Ok(Some((sink.build()?, key)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(env: &[(&str, &str)]) -> Result<Option<(OtlpSink, Option<SigningKey>)>, Error> {
        settings(&|name| {
            let found = env.iter().find(|(n, _)| *n == name)?;
            Some(found.1.to_owned())
        })
    }

    #[tokio::test]
    async fn no_endpoint_is_off_unless_auditing_is_required() {
        assert!(with(&[]).unwrap().is_none());
        assert!(with(&[(REQUIRED, "false")]).unwrap().is_none());
        assert!(with(&[(REQUIRED, "true")]).is_err());
        assert!(with(&[(REQUIRED, "ture")]).is_err());
        let (_, key) = with(&[(ENDPOINT, "http://c:4318")]).unwrap().unwrap();
        assert!(key.is_none());
    }

    #[tokio::test]
    async fn a_bad_setting_is_named_and_its_value_is_not() {
        let endpoint = (ENDPOINT, "http://c:4318");
        assert!(with(&[endpoint, (KEY, " ")]).is_err(), "an empty key");
        for (name, value) in [
            (PROTOCOL, "secret-1"),
            (HEADERS, "secret-1"),
            (HEADERS, "a=secret-1%ff"),
            (HEADERS, "a=secret-1%0a"),
            (KEY, "secret-1"),
            (CERT_FILE, "/secret-1"),
        ] {
            let error = with(&[endpoint, (name, value)]).unwrap_err().to_string();
            assert!(!error.contains("secret-1"), "{error}");
        }
        let error = with(&[(ENDPOINT, "c:4318")]).unwrap_err().to_string();
        assert_eq!(error, "auditlog: endpoint: needs http:// or https://");
        // Certificates on a plain connection protect nothing.
        let pem = std::env::temp_dir().join(format!("suada-ca-{}", std::process::id()));
        std::fs::write(&pem, "x").unwrap();
        let error = with(&[endpoint, (CA_FILE, pem.to_str().unwrap())]).unwrap_err();
        std::fs::remove_file(&pem).unwrap();
        assert!(error.to_string().contains("https://"), "{error}");
    }
}
