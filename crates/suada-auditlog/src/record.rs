//! [`Record`]: an event as it is stored, numbered and signed; and
//! [`verify`], which finds what was changed or taken out since.

use std::fmt;
use std::time::SystemTime;

use hmac::{Hmac, KeyInit as _, Mac as _};
use serde::{Deserialize, Serialize};
use sha2::Sha256;

use crate::error::Error;

/// Names the algorithm in every fingerprint and signature, so that a later
/// one can be told apart.
const PREFIX: &str = "hmac-sha256:";

/// The secret that signs records and fingerprints arguments. Whoever holds
/// it can forge records: keep it away from where they are stored.
#[derive(Clone)]
pub struct SigningKey(Hmac<Sha256>);

impl SigningKey {
    /// A key of at least 16 bytes, better 32 random ones.
    ///
    /// # Errors
    ///
    /// [`Error::ShortKey`].
    pub fn new(key: impl AsRef<[u8]>) -> Result<Self, Error> {
        let key = key.as_ref();
        let short = Error::ShortKey { len: key.len() };
        if key.len() < 16 {
            return Err(short);
        }
        Hmac::new_from_slice(key).map(Self).map_err(|_| short)
    }

    /// The keyed fingerprint of `value`, as records carry it for tool
    /// arguments: with the key, an auditor finds the records of a request
    /// they know; without it, it cannot be guessed back, short values
    /// included.
    pub fn fingerprint(&self, value: &str) -> String {
        let mut mac = self.0.clone();
        // A model writes the arguments. Text shaped like a signed record,
        // which has NULs, must not get that record's signature: set it
        // apart with a byte no text starts with. JSON has no NUL.
        if value.contains('\0') {
            mac.update(&[0xff]);
        }
        mac.update(value.as_bytes());
        tagged(mac)
    }

    /// The MAC over `record`'s place in the trail, its name and its body.
    /// The tenant and the time are in the body too: see [`Record::agrees`].
    fn mac(&self, record: &Record) -> Hmac<Sha256> {
        let mut mac = self.0.clone();
        let sequence = record.sequence.to_string();
        for part in [
            &record.stream,
            &sequence,
            &record.event_id,
            &record.event_name,
            &record.body,
        ] {
            mac.update(part.as_bytes());
            // None of them holds a NUL, so no two records read the same.
            mac.update(&[0]);
        }
        mac
    }

    pub(crate) fn sign(&self, record: &Record) -> String {
        tagged(self.mac(record))
    }

    /// Whether `record` carries this key's signature, in constant time.
    fn signed(&self, record: &Record) -> bool {
        let signature = record
            .signature
            .as_deref()
            .and_then(|s| s.strip_prefix(PREFIX))
            .and_then(unhex);
        signature.is_some_and(|s| self.mac(record).verify_slice(&s).is_ok())
    }
}

impl fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the key must not reach a log.
        f.write_str("SigningKey(..)")
    }
}

fn tagged(mac: Hmac<Sha256>) -> String {
    let mut out = PREFIX.to_owned();
    hex_into(&mut out, &mac.finalize().into_bytes());
    out
}

pub(crate) fn hex_into(out: &mut String, bytes: &[u8]) {
    use fmt::Write as _;
    for byte in bytes {
        // Writing to a String cannot fail.
        let _ = write!(out, "{byte:02x}");
    }
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !text.is_ascii() {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(text.get(at..at + 2)?, 16).ok())
        .collect()
}

/// An audited event as it is stored. Its JSON form is one line of
/// [`JsonLines`](crate::JsonLines).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Record {
    /// The log that wrote it: random, new for each
    /// [`AuditLog`](crate::AuditLog).
    pub stream: String,
    /// Its number in the stream, from 1, without holes.
    pub sequence: u64,
    /// Random; the same on every copy of the record.
    pub event_id: String,
    /// `suada.audit.<Kind>.v1`.
    pub event_name: String,
    /// The tenant, as in the body, to route and search by; [`verify`]
    /// checks that they agree.
    pub tenant_id: String,
    /// When it happened, as in the body.
    #[serde(with = "suada_core::rfc3339")]
    pub time: Option<SystemTime>,
    /// The span it happened in, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<TraceLink>,
    /// The event, as JSON text. Signed as it is: do not reformat it.
    pub body: String,
    /// The signature, when the log has a [`SigningKey`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

impl Record {
    /// Whether the tenant and time beside the signed body are the body's.
    /// One the body lacks cannot have been taken out of it: it is signed.
    fn agrees(&self) -> bool {
        #[derive(Deserialize)]
        struct Signed {
            tenant_id: Option<String>,
            #[serde(default, with = "suada_core::rfc3339")]
            time: Option<SystemTime>,
        }
        serde_json::from_str::<Signed>(&self.body).is_ok_and(|body| {
            body.tenant_id.is_none_or(|id| id == self.tenant_id)
                && body.time.is_none_or(|at| self.time == Some(at))
        })
    }
}

/// The OpenTelemetry span a record belongs to. Not signed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TraceLink {
    /// The trace's ID.
    #[serde(with = "hex_id")]
    pub trace_id: u128,
    /// The span's ID.
    #[serde(with = "hex_id")]
    pub span_id: u64,
    /// The W3C trace flags.
    pub flags: u8,
}

impl TraceLink {
    /// The span in scope, when it is traced.
    pub(crate) fn current() -> Option<Self> {
        use opentelemetry::trace::TraceContextExt as _;
        opentelemetry::Context::map_current(|cx| {
            let span = cx.span().span_context().clone();
            span.is_valid().then(|| Self {
                trace_id: u128::from_be_bytes(span.trace_id().to_bytes()),
                span_id: u64::from_be_bytes(span.span_id().to_bytes()),
                flags: span.trace_flags().to_u8(),
            })
        })
    }
}

/// IDs as the hexadecimal text every tracing tool shows.
mod hex_id {
    use serde::{Deserialize as _, Deserializer, Serializer, de};

    pub(super) trait Id: Copy {
        fn to_hex(self) -> String;
        fn from_hex(text: &str) -> Option<Self>;
    }

    impl Id for u128 {
        fn to_hex(self) -> String {
            format!("{self:032x}")
        }
        fn from_hex(text: &str) -> Option<Self> {
            Self::from_str_radix(text, 16).ok()
        }
    }

    impl Id for u64 {
        fn to_hex(self) -> String {
            format!("{self:016x}")
        }
        fn from_hex(text: &str) -> Option<Self> {
            Self::from_str_radix(text, 16).ok()
        }
    }

    pub(super) fn serialize<I: Id, S: Serializer>(id: &I, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(&id.to_hex())
    }

    pub(super) fn deserialize<'de, I: Id, D: Deserializer<'de>>(de: D) -> Result<I, D::Error> {
        let text = std::borrow::Cow::<'de, str>::deserialize(de)?;
        I::from_hex(&text).ok_or_else(|| de::Error::custom("not a hexadecimal ID"))
    }
}

/// Records missing from a stream, between two that are there.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Gap {
    /// The stream.
    pub stream: String,
    /// The last number before the hole.
    pub after: u64,
    /// The first one after it.
    pub before: u64,
}

/// The part of a stream that was checked.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamRange {
    /// The stream.
    pub stream: String,
    /// Its lowest number. Above 1, earlier records are missing, or were
    /// not given.
    pub first: u64,
    /// Its highest number. Records cut off the end leave no trace in the
    /// rest: compare it with what you know was written.
    pub last: u64,
}

/// What [`verify`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Report {
    /// Records changed, forged, unsigned, or signed with another key. A
    /// changed [`trace`](Record::trace) does not show: it is not signed.
    pub bad_signatures: Vec<Record>,
    /// Records taken out, or never written: a write that failed uses up
    /// its number, and the caller or the program's log was told.
    pub gaps: Vec<Gap>,
    /// Properly signed records that use another one's number.
    pub conflicts: Vec<Record>,
    /// The streams seen, by name.
    pub streams: Vec<StreamRange>,
}

impl Report {
    /// Whether nothing is wrong between the ends of each stream; see
    /// [`streams`](Self::streams) for the ends.
    pub const fn is_clean(&self) -> bool {
        self.bad_signatures.is_empty() && self.gaps.is_empty() && self.conflicts.is_empty()
    }
}

/// Checks records read back from where they were stored, in any order:
/// that each is signed with `key` and unchanged, and that no number is
/// missing. Copies of a record (a retried write) are fine. A record with a
/// bad signature does not fill a gap.
///
/// ```
/// use suada_auditlog::{Actor, AuditLog, Custom, Event, JsonLines, Record, SigningKey, verify};
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let path = std::env::temp_dir().join(format!("suada-verify-{}.jsonl", std::process::id()));
/// let key = SigningKey::new("an example, not a real secret")?;
/// let log = AuditLog::builder(JsonLines::open(&path)?).signing_key(key.clone()).build()?;
/// for name in ["one", "two", "three"] {
///     log.record(&Event::new(Actor::tenant("acme"), Custom::new(name))).await?;
/// }
/// log.close().await?;
///
/// let mut records = Vec::new();
/// for line in std::fs::read_to_string(&path)?.lines() {
///     records.push(serde_json::from_str::<Record>(line)?);
/// }
/// assert!(verify(&key, records.clone()).is_clean());
/// records.remove(1);
/// assert_eq!(verify(&key, records).gaps.len(), 1);
/// # std::fs::remove_file(&path)?;
/// # Ok(())
/// # }
/// ```
pub fn verify(key: &SigningKey, records: impl IntoIterator<Item = Record>) -> Report {
    let (mut good, bad_signatures): (Vec<Record>, Vec<Record>) = records
        .into_iter()
        .partition(|r| key.signed(r) && r.agrees());
    let mut report = Report {
        bad_signatures,
        ..Report::default()
    };
    good.sort_unstable_by(|a, b| {
        a.stream
            .cmp(&b.stream)
            .then(a.sequence.cmp(&b.sequence))
            .then_with(|| a.signature.cmp(&b.signature))
    });
    // The last record seen that was no copy.
    let mut previous: Option<Record> = None;
    for record in good {
        let before = previous.as_ref().filter(|p| p.stream == record.stream);
        match before {
            None => report.streams.push(StreamRange {
                stream: record.stream.clone(),
                first: record.sequence,
                last: record.sequence,
            }),
            // The signature covers all that makes two records the same.
            Some(p) if p.sequence == record.sequence => {
                if p.signature != record.signature {
                    report.conflicts.push(record);
                }
                continue;
            }
            Some(p) => {
                if record.sequence - p.sequence > 1 {
                    report.gaps.push(Gap {
                        stream: record.stream.clone(),
                        after: p.sequence,
                        before: record.sequence,
                    });
                }
                if let Some(range) = report.streams.last_mut() {
                    range.last = record.sequence;
                }
            }
        }
        previous = Some(record);
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> SigningKey {
        SigningKey::new([7; 32]).unwrap()
    }

    fn body(n: u8) -> String {
        format!(r#"{{"tenant_id":"t","time":"1970-01-01T00:00:00Z","n":{n}}}"#)
    }

    fn record(stream: &str, sequence: u64) -> Record {
        let mut record = Record {
            stream: stream.into(),
            sequence,
            event_id: format!("id-{sequence}"),
            event_name: "suada.audit.Custom.v1".into(),
            tenant_id: "t".into(),
            time: Some(SystemTime::UNIX_EPOCH),
            trace: Some(TraceLink {
                trace_id: 1,
                span_id: 2,
                flags: 1,
            }),
            body: body(1),
            signature: None,
        };
        record.signature = Some(key().sign(&record));
        record
    }

    #[test]
    fn order_and_copies_do_not_matter() {
        let records = [3, 1, 2, 2].map(|n| record("a", n));
        let report = verify(&key(), records);
        assert!(report.is_clean());
        let range = &report.streams[0];
        assert_eq!((range.first, range.last), (1, 3));
    }

    #[test]
    fn a_forged_record_does_not_hide_a_deleted_one() {
        let mut forged = record("a", 2);
        forged.body = body(2);
        let mut unsigned = record("a", 2);
        unsigned.signature = None;
        let report = verify(
            &key(),
            [
                record("a", 1),
                forged,
                unsigned,
                record("a", 3),
                record("b", 9),
            ],
        );
        assert_eq!(report.bad_signatures.len(), 2);
        assert_eq!((report.gaps[0].after, report.gaps[0].before), (1, 3));
        assert_eq!(report.gaps.len(), 1, "streams are apart");
    }

    #[test]
    fn a_fingerprint_is_never_a_signature() {
        // What a model could pass as the arguments of a call it wants
        // refused, to have a record of its own making signed.
        let mut forged = record("a", 2);
        let text = format!("a\0{}\0id-2\0{}\0{}\0", 2, forged.event_name, forged.body);
        forged.signature = Some(key().fingerprint(&text));
        let report = verify(&key(), [record("a", 1), forged]);
        assert_eq!(report.bad_signatures.len(), 1);
    }

    #[test]
    fn the_envelope_must_say_what_the_body_says() {
        let mut moved = record("a", 1);
        moved.tenant_id = "globex".into();
        let mut dated = record("a", 2);
        dated.time = Some(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1));
        let report = verify(&key(), [moved, dated, record("a", 3)]);
        assert_eq!(report.bad_signatures.len(), 2);
    }

    #[test]
    fn a_reused_number_is_a_conflict() {
        let mut other = record("a", 1);
        other.event_id = "id-x".into();
        other.signature = Some(key().sign(&other));
        let report = verify(&key(), [record("a", 1), other, record("a", 2)]);
        assert_eq!(report.conflicts.len(), 1);
        assert_eq!(report.gaps, []);
    }

    #[test]
    fn records_survive_json() {
        let record = record("a", 1);
        let text = serde_json::to_string(&record).unwrap();
        assert!(text.contains(r#""span_id":"0000000000000002""#), "{text}");
        assert_eq!(serde_json::from_str::<Record>(&text).unwrap(), record);
    }

    #[test]
    fn short_keys_are_refused_and_keys_are_not_printed() {
        assert!(matches!(
            SigningKey::new("short"),
            Err(Error::ShortKey { len: 5 })
        ));
        assert_eq!(format!("{:?}", key()), "SigningKey(..)");
    }
}
