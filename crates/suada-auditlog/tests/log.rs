//! The audit log itself: what is promised about order, loss and errors.

#![expect(clippy::unwrap_used)] // clippy's test exemption skips helpers.

mod support;

use std::sync::Arc;
use std::time::Duration;

use opentelemetry::metrics::MeterProvider as _;
use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData, ScopeMetrics};
use opentelemetry_sdk::metrics::{InMemoryMetricExporter, SdkMeterProvider};
use suada_auditlog::{
    Actor, AuditLog, Custom, Error, Event, Fanout, JsonLines, Record, SigningKey, Sink, verify,
};
use support::{Kept, Next};
use tokio::sync::Semaphore;

fn event(name: &str) -> Event {
    Event::new(Actor::tenant("acme"), Custom::new(name))
}

fn key() -> SigningKey {
    SigningKey::new([7; 32]).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn events_from_many_tasks_make_one_verifiable_stream() {
    let kept = Kept::new();
    let log = AuditLog::builder(kept.clone())
        .signing_key(key())
        .build()
        .unwrap();
    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..16 {
        let log = log.clone();
        tasks.spawn(async move {
            for n in 0..50 {
                if n % 2 == 0 {
                    log.record(&event("recorded")).await.unwrap();
                } else {
                    log.offer(&event("offered")).unwrap();
                }
            }
        });
    }
    tasks.join_all().await;
    log.close().await.unwrap();
    let records = kept.records();
    let numbers: Vec<u64> = records.iter().map(|r| r.sequence).collect();
    assert_eq!(numbers, (1..=800).collect::<Vec<_>>(), "written in order");
    assert!(verify(&key(), records).is_clean());
}

#[tokio::test(start_paused = true)]
async fn offered_events_share_a_write_and_recorded_ones_do_not_wait() {
    let kept = Kept::new();
    let log = AuditLog::builder(kept.clone())
        .linger(Duration::from_secs(5))
        .build()
        .unwrap();
    let start = tokio::time::Instant::now();
    log.offer(&event("a")).unwrap();
    log.offer(&event("b")).unwrap();
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert!(kept.records().is_empty(), "still waiting for company");
    log.record(&event("c")).await.unwrap();
    assert_eq!(start.elapsed(), Duration::from_secs(4), "no waiting");
    assert_eq!(kept.batches.lock().unwrap()[0].len(), 3);

    log.offer(&event("d")).unwrap();
    tokio::time::sleep(Duration::from_millis(5001)).await;
    assert_eq!(kept.records().len(), 4, "nobody asked, written anyway");
}

#[tokio::test]
async fn a_failed_write_is_told_to_whoever_can_hear_it() {
    let kept = Kept::failing(&[Next::Fail, Next::Panic, Next::Fail]);
    let log = AuditLog::builder(kept.clone())
        .signing_key(key())
        .build()
        .unwrap();
    let error = log.record(&event("lost")).await.unwrap_err();
    assert!(matches!(error, Error::Write(_)));
    // Told already, so not again.
    log.flush().await.unwrap();
    // A sink that panics fails the write, not the trail.
    log.record(&event("lost")).await.unwrap_err();
    log.offer(&event("lost")).unwrap();
    assert!(log.flush().await.is_err(), "nobody else was told");
    log.flush().await.unwrap();
    for name in ["stored", "stored2"] {
        log.record(&event(name)).await.unwrap();
    }
    log.close().await.unwrap();
    // The lost ones used up their numbers.
    let report = verify(&key(), kept.records());
    assert_eq!((report.streams[0].first, report.streams[0].last), (4, 5));
}

#[tokio::test]
async fn a_full_queue_drops_offers_and_holds_records_back() {
    let kept = Kept {
        gate: Arc::new(Semaphore::new(0)),
        ..Kept::new()
    };
    let log = AuditLog::builder(kept.clone())
        .capacity(1)
        .linger(Duration::ZERO)
        .build()
        .unwrap();
    // The first is taken by the writer, which then waits on the sink.
    log.offer(&event("a")).unwrap();
    while log.offer(&event("b")).is_ok() {
        tokio::task::yield_now().await;
    }
    assert!(matches!(log.offer(&event("c")), Err(Error::QueueFull)));
    let waiting = tokio::spawn({
        let log = log.clone();
        async move { log.record(&event("d")).await }
    });
    kept.gate.add_permits(1000);
    waiting.await.unwrap().unwrap();
    log.close().await.unwrap();
}

#[tokio::test]
async fn closing_stores_what_is_queued_and_refuses_the_rest() {
    let kept = Kept::new();
    let log = AuditLog::builder(kept.clone()).build().unwrap();
    // More than one write's worth.
    for _ in 0..1000 {
        log.offer(&event("a")).unwrap();
    }
    log.close().await.unwrap();
    assert_eq!(kept.records().len(), 1000);
    assert!(kept.batches.lock().unwrap().iter().all(|b| b.len() <= 400));
    assert!(matches!(log.offer(&event("b")), Err(Error::Closed)));
    assert!(matches!(log.record(&event("b")).await, Err(Error::Closed)));
    log.close().await.unwrap();
}

#[tokio::test]
async fn every_close_waits_until_all_is_stored() {
    let kept = Kept {
        gate: Arc::new(Semaphore::new(0)),
        ..Kept::new()
    };
    let log = AuditLog::builder(kept.clone()).build().unwrap();
    log.offer(&event("a")).unwrap();
    // One close given up on, as by a shutdown deadline.
    let mut given_up = Box::pin(log.close());
    assert!(futures_util::poll!(&mut given_up).is_pending());
    drop(given_up);
    let closes = [log.clone(), log].map(|log| {
        let kept = kept.clone();
        tokio::spawn(async move {
            log.close().await.unwrap();
            assert_eq!(kept.records().len(), 1);
        })
    });
    // Both get as far as they can before the sink lets go.
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    kept.gate.add_permits(1);
    for close in closes {
        close.await.unwrap();
    }
}

#[tokio::test]
async fn large_records_do_not_make_a_write_a_collector_refuses() {
    let kept = Kept::new();
    let log = AuditLog::builder(kept.clone()).build().unwrap();
    let mut large = Custom::new("large");
    large.payload.insert("x".into(), "x".repeat(200_000).into());
    for _ in 0..40 {
        log.offer(&Event::new(Actor::tenant("t"), large.clone()))
            .unwrap();
    }
    log.close().await.unwrap();
    for batch in kept.batches.lock().unwrap().iter() {
        let bytes: usize = batch.iter().map(|r| r.body.len()).sum();
        assert!(bytes < 2 * 1024 * 1024, "{bytes}");
    }
}

#[tokio::test]
async fn dropping_the_log_still_stores_what_is_queued() {
    let kept = Kept::new();
    let log = AuditLog::builder(kept.clone()).build().unwrap();
    log.offer(&event("a")).unwrap();
    drop(log);
    while kept.records().is_empty() {
        tokio::task::yield_now().await;
    }
}

#[test]
fn a_log_needs_a_runtime() {
    let built = AuditLog::builder(Kept::new()).build();
    assert!(matches!(built, Err(Error::NoRuntime)));
}

#[tokio::test]
async fn a_fanout_needs_one_sink_or_all() {
    let write = async |every: bool, broken: &[bool]| {
        let sinks: Vec<(Kept, Box<dyn Sink>)> = broken
            .iter()
            .map(|&broken| {
                let kept = Kept::failing(if broken { &[Next::Fail] } else { &[] });
                (kept.clone(), Box::new(kept) as Box<dyn Sink>)
            })
            .collect();
        let (kept, sinks): (Vec<Kept>, Vec<_>) = sinks.into_iter().unzip();
        let sink = if every {
            Fanout::all(sinks)
        } else {
            Fanout::any(sinks)
        };
        let log = AuditLog::builder(sink).build().unwrap();
        let ok = log.record(&event("a")).await.is_ok();
        let copies: Vec<Record> = kept.iter().flat_map(Kept::records).collect();
        assert!(copies.windows(2).all(|w| w[0] == w[1]), "the same record");
        (ok, copies.len())
    };
    assert_eq!(write(false, &[false, false]).await, (true, 2));
    assert_eq!(write(false, &[true, false]).await, (true, 1));
    assert_eq!(write(false, &[true, true]).await, (false, 0));
    assert_eq!(write(true, &[true, false]).await, (false, 1));
    assert_eq!(write(false, &[]).await, (false, 0));
    assert_eq!(write(true, &[]).await, (false, 0));
}

#[tokio::test]
async fn a_line_cut_short_by_a_crash_costs_only_itself() {
    let path = std::env::temp_dir().join(format!("suada-audit-{}.jsonl", std::process::id()));
    std::fs::write(&path, "{\"stream\":\"cut sho").unwrap();
    let log = AuditLog::builder(JsonLines::open(&path).unwrap())
        .signing_key(key())
        .build()
        .unwrap();
    log.record(&event("a")).await.unwrap();
    log.record(&event("b")).await.unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let records: Vec<Record> = text
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    assert_eq!(text.lines().count(), 3);
    assert_eq!(records.len(), 2);
    assert!(verify(&key(), records).is_clean());
}

#[tokio::test]
async fn the_log_counts_what_becomes_of_records() {
    let exporter = InMemoryMetricExporter::default();
    let meter = SdkMeterProvider::builder()
        .with_periodic_exporter(exporter.clone())
        .build();
    let log = AuditLog::builder(Kept::failing(&[Next::Fail]))
        .meter(meter.meter("test"))
        .build()
        .unwrap();
    log.record(&event("lost")).await.unwrap_err();
    log.record(&event("stored")).await.unwrap();
    log.record(&event("Not Valid")).await.unwrap_err();
    log.close().await.unwrap();
    log.offer(&event("late")).unwrap_err();
    meter.force_flush().unwrap();
    let mut results = Vec::new();
    let metrics = exporter.get_finished_metrics().unwrap();
    for metric in metrics[0].scope_metrics().flat_map(ScopeMetrics::metrics) {
        if let AggregatedMetrics::U64(MetricData::Sum(sum)) = metric.data() {
            for point in sum.data_points() {
                let result = point.attributes().find(|kv| kv.key.as_str() == "result");
                results.push((result.unwrap().value.to_string(), point.value()));
            }
        }
    }
    results.sort_unstable();
    let once = |result: &str| (result.to_owned(), 1);
    assert_eq!(
        results,
        ["dropped", "failed", "invalid", "stored"].map(once)
    );
}

#[tokio::test(start_paused = true)]
async fn a_failure_whose_caller_left_is_told_at_the_next_flush() {
    let kept = Kept::failing(&[Next::Fail]);
    let permits = kept.gate.available_permits();
    kept.gate.forget_permits(permits);
    let log = AuditLog::builder(kept.clone()).build().unwrap();
    let one = event("one");
    let gave_up = tokio::time::timeout(Duration::from_secs(1), log.record(&one)).await;
    assert!(gave_up.is_err());
    kept.gate.add_permits(10);
    assert!(matches!(log.flush().await, Err(Error::Write(_))));
    log.close().await.unwrap();
}

#[tokio::test]
async fn an_endless_linger_waits_for_a_flush() {
    let kept = Kept::new();
    let log = AuditLog::builder(kept.clone())
        .linger(Duration::MAX)
        .build()
        .unwrap();
    log.offer(&event("one")).unwrap();
    log.close().await.unwrap();
    assert_eq!(kept.records().len(), 1);
}

#[tokio::test]
async fn a_sink_that_panics_does_not_cost_the_others_the_record() {
    let good = Kept::new();
    let sinks: [Box<dyn Sink>; 2] = [
        Box::new(Kept::failing(&[Next::Panic])),
        Box::new(good.clone()),
    ];
    let log = AuditLog::builder(Fanout::any(sinks)).build().unwrap();
    log.record(&event("one")).await.unwrap();
    assert_eq!(good.records().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_slow_sink_holds_nothing_up_and_still_gets_the_records() {
    let (slow, good) = (Kept::new(), Kept::new());
    let permits = slow.gate.available_permits();
    slow.gate.forget_permits(permits);
    let sinks: [Box<dyn Sink>; 2] = [Box::new(slow.clone()), Box::new(good.clone())];
    let log = AuditLog::builder(Fanout::any(sinks)).build().unwrap();
    let start = tokio::time::Instant::now();
    for name in ["one", "two", "three"] {
        log.record(&event(name)).await.unwrap();
    }
    assert_eq!(start.elapsed(), Duration::ZERO);
    assert_eq!(good.records().len(), 3);
    assert_eq!(slow.records(), []);
    // Back before the log is closed, which waits for it.
    let gate = Arc::clone(&slow.gate);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(5)).await;
        gate.add_permits(10);
    });
    log.close().await.unwrap();
    assert_eq!(slow.records(), good.records());
}

#[tokio::test(start_paused = true)]
async fn closing_does_not_wait_for_ever_for_a_dead_sink() {
    let (dead, good) = (Kept::new(), Kept::new());
    let permits = dead.gate.available_permits();
    dead.gate.forget_permits(permits);
    let sinks: [Box<dyn Sink>; 2] = [Box::new(dead), Box::new(good.clone())];
    let log = AuditLog::builder(Fanout::any(sinks)).build().unwrap();
    // More than the dead one's queue holds.
    for _ in 0..100 {
        log.record(&event("one")).await.unwrap();
    }
    let start = tokio::time::Instant::now();
    log.close().await.unwrap();
    assert!(start.elapsed() <= Duration::from_secs(31));
    assert_eq!(good.records().len(), 100);
}

#[tokio::test]
async fn any_capacity_makes_a_log() {
    for capacity in [0, usize::MAX] {
        let kept = Kept::new();
        let log = AuditLog::builder(kept.clone())
            .capacity(capacity)
            .build()
            .unwrap();
        log.record(&event("one")).await.unwrap();
        assert_eq!(kept.records().len(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn a_failure_does_not_wait_for_a_sink_far_behind() {
    // The dead one never answers; the other fails its last write.
    let dead = Kept {
        gate: Arc::new(Semaphore::new(0)),
        ..Kept::new()
    };
    let good = Kept::new();
    let sinks: [Box<dyn Sink>; 2] = [Box::new(dead.clone()), Box::new(good.clone())];
    let log = AuditLog::builder(Fanout::any(sinks)).build().unwrap();
    for _ in 0..10 {
        log.record(&event("one")).await.unwrap();
    }
    good.next.lock().unwrap().push(Next::Fail);
    let start = tokio::time::Instant::now();
    let error = log.record(&event("lost")).await.unwrap_err();
    assert!(start.elapsed() <= Duration::from_secs(61));
    assert!(format!("{error:?}").contains("disk full"), "{error:?}");
    log.record(&event("next")).await.unwrap();
    log.close().await.unwrap();
    // Given up on when the log closed: it writes nothing afterwards.
    dead.gate.add_permits(100);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(dead.records(), []);
}

/// Panics when it is told to finish.
struct Unfinished;

impl Sink for Unfinished {
    fn write<'a>(
        &'a self,
        _: &'a [Record],
    ) -> suada_core::BoxFuture<'a, Result<(), suada_auditlog::SinkError>> {
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> suada_core::BoxFuture<'_, ()> {
        unreachable!("a broken sink")
    }
}

#[tokio::test(start_paused = true)]
async fn a_sink_that_panics_at_the_end_does_not_cost_another_its_records() {
    let slow = Kept {
        gate: Arc::new(Semaphore::new(0)),
        ..Kept::new()
    };
    let sinks: [Box<dyn Sink>; 2] = [Box::new(Unfinished), Box::new(slow.clone())];
    let log = AuditLog::builder(Fanout::any(sinks)).build().unwrap();
    log.record(&event("one")).await.unwrap();
    let gate = Arc::clone(&slow.gate);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(5)).await;
        gate.add_permits(1);
    });
    log.close().await.unwrap();
    assert_eq!(slow.records().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_slower_sink_catches_up_by_writing_more_at_once() {
    /// Stores after a while, however much it is given.
    struct Slow(Kept);

    impl Sink for Slow {
        fn write<'a>(
            &'a self,
            records: &'a [Record],
        ) -> suada_core::BoxFuture<'a, Result<(), suada_auditlog::SinkError>> {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                self.0.write(records).await
            })
        }
    }

    let (slow, fast) = (Kept::new(), Kept::new());
    let sinks: [Box<dyn Sink>; 2] = [Box::new(Slow(slow.clone())), Box::new(fast.clone())];
    let log = AuditLog::builder(Fanout::any(sinks)).build().unwrap();
    for _ in 0..1000 {
        log.record(&event("one")).await.unwrap();
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    log.close().await.unwrap();
    assert_eq!(slow.records(), fast.records(), "all, in order");
    assert_eq!(slow.records().len(), 1000);
    // 5 s of records at 20 ms a write: about 250, not one per record.
    let writes = slow.batches.lock().unwrap().len();
    assert!(writes < 300, "{writes} writes");
}

#[tokio::test]
async fn a_sink_that_panics_at_the_end_does_not_fail_the_close() {
    let log = AuditLog::builder(Unfinished).build().unwrap();
    log.record(&event("one")).await.unwrap();
    log.close().await.unwrap();
}

/// What a sink that was dead while `rounds` full batches of bodies of
/// `size` bytes came has once it is back, and what the other one has.
async fn caught_up_after(rounds: usize, size: usize) -> (usize, usize) {
    let (dead, good) = (Kept::new(), Kept::new());
    let permits = dead.gate.available_permits();
    dead.gate.forget_permits(permits);
    let sinks: [Box<dyn Sink>; 2] = [Box::new(dead.clone()), Box::new(good.clone())];
    let log = AuditLog::builder(Fanout::any(sinks)).build().unwrap();
    let mut custom = Custom::new("big");
    custom
        .payload
        .insert("text".into(), "x".repeat(size).into());
    let event = Event::new(Actor::tenant("acme"), custom);
    for _ in 0..rounds {
        for _ in 0..400 {
            log.offer(&event).unwrap();
        }
        log.flush().await.unwrap();
    }
    dead.gate.add_permits(permits);
    log.close().await.unwrap();
    (dead.records().len(), good.records().len())
}

#[tokio::test]
async fn a_dead_sink_holds_a_bounded_number_of_records() {
    assert_eq!(caught_up_after(30, 1).await, (10_000, 12_000));
}

#[tokio::test]
async fn a_dead_sink_holds_a_bounded_number_of_bytes() {
    let (dead, good) = caught_up_after(2, 200 * 1024).await;
    assert_eq!(good, 800);
    // 64 MiB of a little over 200 KiB each.
    assert!((300..=327).contains(&dead), "{dead}");
}
