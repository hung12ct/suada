//! [`SessionCatalog`]: listing, titles and soft deletion, for the stores
//! that keep them.

use std::cmp::Reverse;
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use suada_core::{BoxFuture, SessionError, SessionManager};

/// What a store knows about its sessions beyond their messages: a sidebar
/// lists them, names them, and deletes them in a way that can be undone.
///
/// A soft-deleted session is left out of [`query`](Self::query) unless
/// asked for, and stays readable by key: an agent run on it carries on, and
/// [`restore`](Self::restore) brings it back with nothing lost.
/// [`purge_deleted_before`](Self::purge_deleted_before) deletes for good
/// the ones deleted long enough ago.
///
/// ```
/// # futures_executor::block_on(async {
/// use suada_core::{Message, SessionManager};
/// use suada_history::{InMemorySessions, SessionCatalog, SessionQuery};
///
/// let store = InMemorySessions::new();
/// store.save_history("user-1:a", &[Message::user("hi")]).await?;
/// store.set_title("user-1:a", Some("Greetings")).await?;
/// let listed = store.query("user-1:", &SessionQuery::default()).await?;
/// assert_eq!(listed[0].title.as_deref(), Some("Greetings"));
///
/// store.soft_delete("user-1:a").await?;
/// assert!(store.query("user-1:", &SessionQuery::default()).await?.is_empty());
/// # Ok::<(), suada_core::SessionError>(())
/// # }).unwrap();
/// ```
pub trait SessionCatalog: SessionManager {
    /// The saved sessions whose key starts with `prefix` (all of them for
    /// `""`), ordered and paged as `query` asks.
    fn query<'a>(
        &'a self,
        prefix: &'a str,
        query: &'a SessionQuery,
    ) -> BoxFuture<'a, Result<Vec<SessionMeta>, SessionError>>;

    /// Names the session `key`, or clears its name with `None` (an empty
    /// title clears it too). A session not saved yet may be named: the
    /// title is kept, and listed once the session is saved.
    fn set_title<'a>(
        &'a self,
        key: &'a str,
        title: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), SessionError>>;

    /// Marks the session `key` deleted, now. Does nothing for a session
    /// never saved or already deleted.
    fn soft_delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>>;

    /// Undoes [`soft_delete`](Self::soft_delete). Does nothing for a
    /// session that is not deleted.
    fn restore<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>>;

    /// Deletes for good every session soft-deleted before `before`, and
    /// returns how many.
    fn purge_deleted_before(
        &self,
        before: SystemTime,
    ) -> BoxFuture<'_, Result<usize, SessionError>>;
}

/// Forwards every method, so a catalog shared or boxed is still one.
macro_rules! forward_session_catalog {
    ($ty:ty) => {
        impl<S: SessionCatalog + ?Sized> SessionCatalog for $ty {
            fn query<'a>(
                &'a self,
                prefix: &'a str,
                query: &'a SessionQuery,
            ) -> BoxFuture<'a, Result<Vec<SessionMeta>, SessionError>> {
                (**self).query(prefix, query)
            }

            fn set_title<'a>(
                &'a self,
                key: &'a str,
                title: Option<&'a str>,
            ) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).set_title(key, title)
            }

            fn soft_delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).soft_delete(key)
            }

            fn restore<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).restore(key)
            }

            fn purge_deleted_before(
                &self,
                before: SystemTime,
            ) -> BoxFuture<'_, Result<usize, SessionError>> {
                (**self).purge_deleted_before(before)
            }
        }
    };
}

forward_session_catalog!(std::sync::Arc<S>);
forward_session_catalog!(Box<S>);

/// One session as [`SessionCatalog::query`] lists it.
///
/// The JSON is what gopheragent's session listings return.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionMeta {
    /// Session key.
    pub key: String,
    /// When its history was last saved; `None` when the store does not
    /// know.
    #[serde(default, with = "suada_core::rfc3339")]
    pub updated_at: Option<SystemTime>,
    /// How many messages its stored history holds.
    pub message_count: usize,
    /// Its [title](SessionCatalog::set_title).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// When it was [soft-deleted](SessionCatalog::soft_delete).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "suada_core::rfc3339"
    )]
    pub deleted_at: Option<SystemTime>,
}

impl SessionMeta {
    /// A session `key` with no messages, title or times.
    pub fn new(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            updated_at: None,
            message_count: 0,
            title: None,
            deleted_at: None,
        }
    }
}

/// How [`SessionCatalog::query`] orders and pages its result. The default
/// lists every session not deleted, most recently saved first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SessionQuery {
    /// At most this many sessions; `None` for all of them.
    pub limit: Option<usize>,
    /// Skips this many first.
    pub offset: usize,
    /// The order.
    pub order: SessionOrder,
    /// Lists soft-deleted sessions too.
    pub include_deleted: bool,
}

/// The order of [`SessionCatalog::query`]'s result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SessionOrder {
    /// Most recently saved first.
    #[default]
    Recent,
    /// Least recently saved first.
    Oldest,
    /// By key, in byte order: stable across saves, for paging.
    Key,
}

/// Orders `metas` and cuts the page `query` asks for: the part every store
/// that lists in memory shares.
pub(crate) fn page(mut metas: Vec<SessionMeta>, query: &SessionQuery) -> Vec<SessionMeta> {
    match query.order {
        // The key breaks ties, so equal times list alike on every run.
        SessionOrder::Recent => {
            metas.sort_unstable_by(|a, b| {
                (Reverse(a.updated_at), &a.key).cmp(&(Reverse(b.updated_at), &b.key))
            });
        }
        SessionOrder::Oldest => {
            metas.sort_unstable_by(|a, b| (a.updated_at, &a.key).cmp(&(b.updated_at, &b.key)));
        }
        SessionOrder::Key => metas.sort_unstable_by(|a, b| a.key.cmp(&b.key)),
    }
    let start = query.offset.min(metas.len());
    let end = query.limit.map_or(metas.len(), |limit| {
        start.saturating_add(limit).min(metas.len())
    });
    metas.truncate(end);
    metas.drain(..start);
    metas
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn meta(key: &str, secs: u64) -> SessionMeta {
        let mut meta = SessionMeta::new(key);
        meta.updated_at = Some(SystemTime::UNIX_EPOCH + Duration::from_secs(secs));
        meta
    }

    fn keys(metas: &[SessionMeta]) -> Vec<&str> {
        metas.iter().map(|m| m.key.as_str()).collect()
    }

    #[test]
    fn equal_times_list_by_key_and_unknown_times_last() {
        let all = vec![
            meta("b", 5),
            meta("a", 5),
            SessionMeta::new("z"),
            meta("c", 9),
        ];
        let recent = page(all.clone(), &SessionQuery::default());
        assert_eq!(keys(&recent), ["c", "a", "b", "z"]);
        let oldest = SessionQuery {
            order: SessionOrder::Oldest,
            ..SessionQuery::default()
        };
        assert_eq!(keys(&page(all, &oldest)), ["z", "a", "b", "c"]);
    }

    #[test]
    fn pages_past_the_end_are_empty_and_limits_do_not_overflow() {
        let all = vec![meta("a", 1), meta("b", 2), meta("c", 3)];
        let at = |offset, limit| SessionQuery {
            offset,
            limit,
            order: SessionOrder::Key,
            ..SessionQuery::default()
        };
        assert_eq!(keys(&page(all.clone(), &at(1, Some(1)))), ["b"]);
        assert_eq!(keys(&page(all.clone(), &at(2, Some(usize::MAX)))), ["c"]);
        assert_eq!(
            keys(&page(all.clone(), &at(0, Some(0)))),
            Vec::<&str>::new()
        );
        assert_eq!(keys(&page(all, &at(10, None))), Vec::<&str>::new());
    }

    #[test]
    fn meta_json_matches_go() {
        let mut meta = meta("k", 1_781_870_400);
        meta.message_count = 3;
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"key": "k", "updated_at": "2026-06-19T12:00:00Z", "message_count": 3})
        );
        let back: SessionMeta = serde_json::from_value(json).unwrap();
        assert_eq!(back, meta);
    }
}
