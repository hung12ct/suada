//! Serde helpers that keep the JSON wire format identical to the Go
//! reference implementation (`encoding/json` conventions).

use serde::{Deserialize, Deserializer};

/// `[]byte` fields: standard base64 with padding, as Go encodes them.
pub(crate) mod base64_bytes {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use bytes::Bytes;
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    pub(crate) fn serialize<S: Serializer>(bytes: &Bytes, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(&STANDARD.encode(bytes))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Bytes, D::Error> {
        let text = <std::borrow::Cow<'de, str>>::deserialize(de)?;
        STANDARD
            .decode(text.as_bytes())
            .map(Bytes::from)
            .map_err(D::Error::custom)
    }

    /// The same encoding for an optional field that Go omits when empty.
    pub(crate) mod option {
        use bytes::Bytes;
        use serde::{Deserialize, Deserializer, Serializer};

        // serde's `with` passes `&Option<T>`; the signature is not ours to choose.
        #[expect(clippy::ref_option)]
        pub(crate) fn serialize<S: Serializer>(
            bytes: &Option<Bytes>,
            ser: S,
        ) -> Result<S::Ok, S::Error> {
            match bytes {
                Some(b) => super::serialize(b, ser),
                None => ser.serialize_none(),
            }
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            de: D,
        ) -> Result<Option<Bytes>, D::Error> {
            #[derive(Deserialize)]
            struct Wrap(#[serde(with = "super")] Bytes);
            Ok(Option::<Wrap>::deserialize(de)?.map(|Wrap(b)| b))
        }
    }
}

/// `time.Duration` fields: integer nanoseconds.
pub(crate) mod duration_nanos {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub(crate) fn serialize<S: Serializer>(d: &Duration, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_u64(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Duration, D::Error> {
        u64::deserialize(de).map(Duration::from_nanos)
    }
}

/// Go encodes a nil slice as `null`; read it as empty.
/// An optional index, written `-1` when absent, as Go writes a missing
/// index.
pub(crate) mod index_or_minus_one {
    use serde::{Deserialize, Deserializer, Serializer};

    #[expect(
        clippy::ref_option,
        reason = "serde's `with` passes the field by reference"
    )]
    pub(crate) fn serialize<S: Serializer>(
        index: &Option<usize>,
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        match index {
            Some(i) => ser.serialize_u64(*i as u64),
            None => ser.serialize_i64(-1),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Option<usize>, D::Error> {
        let raw = i64::deserialize(de)?;
        Ok(usize::try_from(raw).ok())
    }
}

pub(crate) fn null_as_default<'de, D, T>(de: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(de)?.unwrap_or_default())
}

/// `omitempty` on Go numeric fields.
pub(crate) fn is_zero<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// `omitempty` on Go bool fields.
#[expect(clippy::trivially_copy_pass_by_ref)] // serde passes `&T`
pub(crate) fn is_false(v: &bool) -> bool {
    !*v
}
