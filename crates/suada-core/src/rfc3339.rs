//! `Option<SystemTime>` as Go's `time.Time` JSON: RFC 3339 in UTC with
//! the fraction trimmed (`RFC3339Nano`), Go's zero time
//! (`0001-01-01T00:00:00Z`) read as absent. For `#[serde(with)]`.

use std::fmt::Write as _;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Deserializer, Serializer, de};

/// Seconds from 0001-01-01 to 1970-01-01, Go's zero time.
const ZERO_TIME_SECS: i64 = -62_135_596_800;

/// Writes `at` as Go marshals a `time.Time`; `None` as `null`.
///
/// # Errors
///
/// Only those of the serializer.
// `&Option<T>`: serde's `with` passes the field by reference.
pub fn serialize<S: Serializer>(at: &Option<SystemTime>, ser: S) -> Result<S::Ok, S::Error> {
    match at {
        Some(at) => ser.serialize_str(&format(*at)),
        None => ser.serialize_none(),
    }
}

/// Reads an RFC 3339 time; `null` and `0001-01-01T00:00:00Z`, Go's zero
/// time, are `None`.
///
/// # Errors
///
/// When the value is not an RFC 3339 time.
pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Option<SystemTime>, D::Error> {
    match Option::<std::borrow::Cow<'de, str>>::deserialize(de)? {
        None => Ok(None),
        Some(text) => {
            parse(&text).map_err(|why| de::Error::custom(format_args!("{why}: {text:?}")))
        }
    }
}

/// `at` in UTC, as Go's `time.Time` marshals.
fn format(at: SystemTime) -> String {
    let (secs, nanos) = match at.duration_since(UNIX_EPOCH) {
        Ok(d) => (
            i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            d.subsec_nanos(),
        ),
        Err(before) => {
            let d = before.duration();
            let secs = i64::try_from(d.as_secs()).unwrap_or(i64::MAX);
            match d.subsec_nanos() {
                0 => (-secs, 0),
                n => (-secs - 1, 1_000_000_000 - n),
            }
        }
    };
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (year, month, day) = civil_from_days(days);
    let mut out = format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    );
    if nanos != 0 {
        let fraction = format!("{nanos:09}");
        // Writing to a String cannot fail.
        let _ = write!(out, ".{}", fraction.trim_end_matches('0'));
    }
    out.push('Z');
    out
}

/// Reads `YYYY-MM-DDTHH:MM:SS[.frac](Z|±HH:MM)`; Go's zero time is `None`.
fn parse(text: &str) -> Result<Option<SystemTime>, &'static str> {
    const BAD: &str = "not an RFC 3339 time";
    let b = text.as_bytes();
    let num = |from: usize, len: usize| -> Result<i64, &'static str> {
        let digits = text.get(from..from + len).ok_or(BAD)?;
        if !digits.bytes().all(|c| c.is_ascii_digit()) {
            return Err(BAD);
        }
        digits.parse().map_err(|_| BAD)
    };
    let sep = |at: usize, want: &[u8]| b.get(at).is_some_and(|c| want.contains(c));
    if !(sep(4, b"-") && sep(7, b"-") && sep(10, b"Tt ") && sep(13, b":") && sep(16, b":")) {
        return Err(BAD);
    }
    let (year, month, day) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    let (hour, minute, second) = (num(11, 2)?, num(14, 2)?, num(17, 2)?);
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return Err(BAD);
    }
    let mut at = 19;
    let mut nanos: u32 = 0;
    if sep(at, b".") {
        at += 1;
        let start = at;
        while b.get(at).is_some_and(u8::is_ascii_digit) {
            at += 1;
        }
        let digits = text.get(start..at).ok_or(BAD)?;
        if digits.is_empty() {
            return Err(BAD);
        }
        let kept = &digits[..digits.len().min(9)];
        let scale = 10_u32.pow(u32::try_from(9 - kept.len()).map_err(|_| BAD)?);
        nanos = kept.parse::<u32>().map_err(|_| BAD)? * scale;
    }
    let offset = match b.get(at) {
        Some(b'Z' | b'z') if at + 1 == b.len() => 0,
        Some(sign @ (b'+' | b'-')) if at + 6 == b.len() && sep(at + 3, b":") => {
            let minutes = num(at + 1, 2)? * 60 + num(at + 4, 2)?;
            if *sign == b'+' {
                minutes * 60
            } else {
                -minutes * 60
            }
        }
        _ => return Err(BAD),
    };
    let secs =
        days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second - offset;
    if secs == ZERO_TIME_SECS && nanos == 0 {
        return Ok(None);
    }
    let time = if secs >= 0 {
        UNIX_EPOCH.checked_add(Duration::new(secs.unsigned_abs(), nanos))
    } else {
        UNIX_EPOCH
            .checked_sub(Duration::from_secs(secs.unsigned_abs()))
            .and_then(|t| t.checked_add(Duration::from_nanos(u64::from(nanos))))
    };
    time.map(Some).ok_or("time out of range")
}

/// Days since 1970-01-01 of a proleptic Gregorian date (Howard Hinnant's
/// `days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The date `days` after 1970-01-01 (Hinnant's `civil_from_days`).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: u64, nanos: u32) -> SystemTime {
        UNIX_EPOCH + Duration::new(secs, nanos)
    }

    #[test]
    fn times_format_as_go_marshals_them() {
        assert_eq!(format(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        assert_eq!(format(at(1_781_870_400, 0)), "2026-06-19T12:00:00Z");
        assert_eq!(
            format(at(1_781_870_400, 120_000_000)),
            "2026-06-19T12:00:00.12Z"
        );
        assert_eq!(format(at(951_782_400, 1)), "2000-02-29T00:00:00.000000001Z");
        assert_eq!(
            format(UNIX_EPOCH - Duration::new(1, 500_000_000)),
            "1969-12-31T23:59:58.5Z"
        );
    }

    #[test]
    fn go_times_parse_with_any_offset_and_the_zero_time_is_absent() {
        assert_eq!(
            parse("2026-06-19T12:00:00Z"),
            Ok(Some(at(1_781_870_400, 0)))
        );
        assert_eq!(
            parse("2026-06-19T19:00:00.12+07:00"),
            Ok(Some(at(1_781_870_400, 120_000_000)))
        );
        assert_eq!(
            parse("2026-06-19T11:30:00-00:30"),
            Ok(Some(at(1_781_870_400, 0)))
        );
        assert_eq!(parse("0001-01-01T00:00:00Z"), Ok(None));
        for bad in [
            "",
            "2026-06-19",
            "2026-06-19T12:00:00",
            "2026-13-01T00:00:00Z",
            "2026-06-19T12:00:00.Z",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn formatting_round_trips() {
        for t in [
            UNIX_EPOCH,
            at(1_781_870_400, 987_654_321),
            UNIX_EPOCH - Duration::new(86_400 * 400, 7),
        ] {
            assert_eq!(parse(&format(t)), Ok(Some(t)));
        }
    }
}
