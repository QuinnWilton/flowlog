//! A commit a row budget (`.limitsize`) stops, end to end: what the
//! engine reports, what it publishes beside the report, and that it ends.

use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use flowlog_engine_tests::limit_count;
use flowlog_engine_tests::limit_dist_mutable;
use flowlog_engine_tests::limit_dist_static;
use flowlog_engine_tests::limit_pairs;
use flowlog_engine_tests::limit_swap;
use flowlog_runtime::limit::LimitExceeded;
use flowlog_runtime::limit::Refused;
use flowlog_runtime::limit::Standing;
use flowlog_runtime::limit::Stop;

/// Long enough for any of these programs on a loaded machine, and short
/// beside a loop that never ends.
const PATIENCE: Duration = Duration::from_secs(120);

/// Runs `scenario` on a thread of its own and returns what it returns.
///
/// # Panics
///
/// Panics if `scenario` panics, or has not returned within [`PATIENCE`]:
/// an engine that keeps deriving after a stop would hold a test forever.
fn within_patience<T: Send + 'static>(scenario: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, wait) = mpsc::channel();
    thread::spawn(move || {
        let _ = done.send(scenario());
    });
    wait.recv_timeout(PATIENCE)
        .expect("the scenario ends, and without a panic")
}

/// Commits `Seed(0)` and the probes to a fresh engine of `workers`, which
/// its budget stops, and returns the engine with the stop.
fn stopped(
    workers: usize,
) -> (
    limit_count::IncrementalEngine,
    Stop<limit_count::IncrementalResults>,
) {
    let mut engine = limit_count::IncrementalEngine::new(workers);
    engine.insert_seed(vec![(0,)]);
    engine.insert_probe(vec![(1,), (1_000_000,)]);
    match engine.try_commit() {
        Err(Refused::Stopped(stop)) => (engine, *stop),
        other => panic!("the budget stops the commit: {other:?}"),
    }
}

/// The rows a commit's changes leave, sorted.
///
/// # Panics
///
/// Panics at a change that is not one insertion: a first commit only
/// inserts, each row once.
fn rows<R: Ord + Clone>(changes: &[(R, i32)]) -> Vec<R> {
    let mut rows: Vec<R> = changes
        .iter()
        .map(|(row, weight)| {
            assert_eq!(*weight, 1, "a first commit inserts each row once");
            row.clone()
        })
        .collect();
    rows.sort();
    rows
}

/// A stop names the relation past its budget, the rows it held at the
/// first round to hold too many, and the budget: the same on every run,
/// whatever the workers.
#[test]
fn a_stop_reports_the_relation_its_rows_and_its_budget() {
    for workers in [1, 4] {
        let stop = within_patience(move || stopped(workers).1);
        assert_eq!(
            stop.exceeded,
            LimitExceeded {
                relation: "Count".to_string(),
                // The count gains a row a round, and is stopped at the
                // first round to hold more than fifty.
                rows: 51,
                limit: 50,
            },
            "{workers} workers"
        );
    }
}

/// The limited relation is published with the stop: rows of the relation
/// and no others, past its budget, with none skipped below its last.
#[test]
fn a_stop_publishes_a_prefix_of_the_limited_relation() {
    for workers in [1, 4] {
        let stop = within_patience(move || stopped(workers).1);
        let count = rows(&stop.results.count);
        assert!(count.len() > 50, "{workers} workers: {} rows", count.len());
        let expected: Vec<(i32,)> = (0..).map(|x| (x,)).take(count.len()).collect();
        assert_eq!(count, expected);
        assert_eq!(usize::try_from(stop.results.count_size), Ok(count.len()));
    }
}

/// Every loop is cut, so one with no budget and no last row ends too,
/// and leaves rows of its relation only.
#[test]
fn a_stop_ends_a_loop_that_has_no_budget() {
    let stop = within_patience(|| stopped(1).1);
    let step = rows(&stop.results.step);
    assert!(!step.is_empty());
    let expected: Vec<(i32,)> = (0..).map(|x| (2 * x,)).take(step.len()).collect();
    assert_eq!(step, expected);
}

/// Each output's standing follows from how its rules read the loops that
/// were cut.
#[test]
fn a_stop_says_what_each_outputs_rows_are_worth() {
    let stop = within_patience(|| stopped(1).1);
    assert_eq!(
        stop.standing,
        vec![
            ("Count", Standing::Prefix),
            ("Step", Standing::Prefix),
            ("Seen", Standing::Whole),
            ("Even", Standing::Prefix),
            ("Absent", Standing::Withheld),
            ("Total", Standing::Withheld),
            ("Top", Standing::Bound),
            ("Above", Standing::Withheld),
            ("Unreached", Standing::Withheld),
        ]
    );
}

/// A relation no cut loop reaches is whole, and one that only gains rows
/// from a cut loop holds rows the whole relation has.
#[test]
fn a_stop_publishes_whole_and_prefix_relations() {
    let stop = within_patience(|| stopped(1).1);
    assert_eq!(rows(&stop.results.seen), vec![(0,)]);
    let even = rows(&stop.results.even);
    assert!(even.len() > 25, "{} rows", even.len());
    let expected: Vec<(i32,)> = (0..).map(|x| (2 * x,)).take(even.len()).collect();
    assert_eq!(even, expected);
}

/// A lattice relation over a cut loop is published as its best value so
/// far: here the greatest row the count reached.
#[test]
fn a_stop_publishes_a_lattice_relations_best_value_so_far() {
    let stop = within_patience(|| stopped(1).1);
    let greatest = rows(&stop.results.count)
        .last()
        .copied()
        .expect("Count has rows");
    assert_eq!(rows(&stop.results.top), vec![(0, greatest.0)]);
}

/// What negates, counts, or reads a best-so-far value of a cut relation
/// is not published: `Absent(1000000)` was derived, since the count had
/// not reached it, and the count's whole relation holds it.
#[test]
fn a_stop_withholds_what_needs_a_cut_relation_whole() {
    let stop = within_patience(|| stopped(1).1);
    assert_eq!(stop.results.absent, vec![]);
    assert_eq!(stop.results.total, vec![]);
    assert_eq!(stop.results.total_size, 0);
    assert_eq!(stop.results.above, vec![]);
    assert_eq!(stop.results.unreached, vec![]);
}

/// After a stop the engine holds the fixpoint of no input, so it takes
/// no other commit, and says which relation stopped it.
#[test]
fn a_commit_after_a_stop_is_refused() {
    let refusals = within_patience(|| {
        let (mut engine, _) = stopped(1);
        let mut refusals = Vec::new();
        for _ in 0..2 {
            engine.insert_seed(vec![(7,)]);
            refusals.push(engine.try_commit());
        }
        refusals
    });
    for refusal in refusals {
        match refusal {
            Err(Refused::AfterStop(exceeded)) => {
                assert_eq!(exceeded.relation, "Count");
                assert_eq!(exceeded.limit, 50);
            }
            other => panic!("a commit after a stop is refused: {other:?}"),
        }
    }
}

/// A stopped engine has ended its epoch, so dropping it, which asks the
/// workers to quit and joins them, has nothing to wait for: the count it
/// was stopped in has no last row to run to.
#[test]
fn dropping_a_stopped_engine_returns_at_once() {
    for workers in [1, 4] {
        let took = within_patience(move || {
            let (engine, _) = stopped(workers);
            let dropped = Instant::now();
            drop(engine);
            dropped.elapsed()
        });
        assert!(
            took < Duration::from_secs(10),
            "{workers} workers: the drop took {took:?}"
        );
    }
}

/// Nor has it after commits it refused, which staged rows it never
/// applied.
#[test]
fn dropping_an_engine_after_a_refused_commit_returns_at_once() {
    let took = within_patience(|| {
        let (mut engine, _) = stopped(2);
        engine.insert_seed(vec![(7,)]);
        let refused = engine.try_commit();
        assert!(matches!(refused, Err(Refused::AfterStop(_))), "{refused:?}");
        engine.insert_seed(vec![(8,)]);
        let dropped = Instant::now();
        drop(engine);
        dropped.elapsed()
    });
    assert!(took < Duration::from_secs(10), "the drop took {took:?}");
}

/// `commit` has no way to report a stop, and panics with it.
#[test]
fn commit_panics_at_a_stop() {
    let panic = within_patience(|| {
        thread::spawn(|| {
            let mut engine = limit_count::IncrementalEngine::new(1);
            engine.insert_seed(vec![(0,)]);
            // The engine is leaked: dropping it while unwinding is not
            // what this test is about.
            let results =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.commit()));
            std::mem::forget(engine);
            results
                .map(|_| ())
                .map_err(|panic| panic.downcast_ref::<String>().cloned().unwrap_or_default())
        })
        .join()
        .expect("the thread catches the panic")
    });
    let message = panic.expect_err("the budget stops the commit");
    assert!(
        message.starts_with("relation `Count` outgrew its limit of 50 rows"),
        "{message}"
    );
}

/// An engine whose relations stay within their budgets commits as one
/// without budgets does, epoch after epoch.
#[test]
fn a_commit_within_every_budget_returns_its_results() {
    let results = within_patience(|| {
        let mut engine = limit_count::IncrementalEngine::new(2);
        engine.insert_probe(vec![(3,)]);
        let first = engine
            .try_commit()
            .expect("no loop has a row to count from");
        engine.insert_probe(vec![(4,)]);
        let second = engine.try_commit().expect("nor has it now");
        (first, second)
    });
    assert_eq!(rows(&results.0.absent), vec![(3,)]);
    assert_eq!(rows(&results.1.absent), vec![(4,)]);
    assert_eq!(results.0.total, vec![((0,), 1)]);
}

// =============================================================================
// What a budget is tested against
// =============================================================================

/// A relation that fills its budget and then swaps rows stays within it:
/// the new rows are derived in the loop's first rounds and the old ones
/// retracted in its last, and no round holds more than six.
#[test]
fn a_relation_that_swaps_rows_at_its_budget_is_not_stopped() {
    for workers in [1, 4] {
        let (first, second) = within_patience(move || {
            let mut engine = limit_swap::IncrementalEngine::new(workers);
            engine.insert_edge(vec![(1, 2), (2, 3), (3, 4)]);
            let first = engine.try_commit().expect("six rows are within the budget");
            engine.remove_edge(vec![(3, 4)]);
            engine.insert_edge(vec![(5, 6), (6, 7)]);
            let second = engine.try_commit().expect("six rows still");
            (first, second)
        });
        assert_eq!(
            rows(&first.reach),
            vec![(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
            "{workers} workers"
        );
        let mut swapped = second.reach;
        swapped.sort();
        assert_eq!(
            swapped,
            vec![
                ((1, 4), -1),
                ((2, 4), -1),
                ((3, 4), -1),
                ((5, 6), 1),
                ((5, 7), 1),
                ((6, 7), 1),
            ],
            "{workers} workers"
        );
    }
}

/// A commit after the first is stopped at the first round of its own
/// that holds too many rows, counted as if the loop had run on the new
/// edges from nothing: five edges, then eight rows a step on.
#[test]
fn a_later_commit_is_stopped_at_its_first_round_past_the_budget() {
    for workers in [1, 4] {
        let refused = within_patience(move || {
            let mut engine = limit_swap::IncrementalEngine::new(workers);
            engine.insert_edge(vec![(1, 2), (2, 3), (5, 6), (6, 7)]);
            engine.try_commit().expect("six rows are within the budget");
            engine.insert_edge(vec![(7, 8)]);
            engine.try_commit().expect_err("a seventh row is past it")
        });
        assert_eq!(
            refused.exceeded(),
            &LimitExceeded {
                relation: "Reach".to_string(),
                rows: 8,
                limit: 6,
            },
            "{workers} workers"
        );
    }
}

/// A loop's last round is tested before the commit that ran it returns:
/// the closure reaches seven rows only in the round that ends it.
#[test]
fn a_loops_last_round_is_tested_within_its_commit() {
    for workers in [1, 4] {
        let refused = within_patience(move || {
            let mut engine = limit_swap::IncrementalEngine::new(workers);
            engine.insert_edge(vec![(1, 2), (2, 3), (3, 4), (9, 10)]);
            engine
                .try_commit()
                .expect_err("seven rows are past the budget")
        });
        assert_eq!(
            refused.exceeded(),
            &LimitExceeded {
                relation: "Reach".to_string(),
                rows: 7,
                limit: 6,
            },
            "{workers} workers"
        );
    }
}

/// A relation outside any loop is counted when its commit ends, and is
/// stopped by that commit, not by the next: within its budget in the
/// first, past it in the second, with every row it holds published.
#[test]
fn a_relation_outside_any_loop_is_tested_as_its_commit_ends() {
    for workers in [1, 4] {
        let (first, second) = within_patience(move || {
            let mut engine = limit_pairs::IncrementalEngine::new(workers);
            engine.insert_edge(vec![(1, 2)]);
            let first = engine.try_commit().expect("one row is within the budget");
            engine.insert_edge(vec![(3, 4)]);
            let second = engine.try_commit().expect_err("four rows are past it");
            (first, second)
        });
        assert_eq!(rows(&first.pair), vec![(1, 2)], "{workers} workers");
        let Refused::Stopped(stop) = second else {
            panic!("{workers} workers: the commit itself is stopped: {second:?}");
        };
        assert_eq!(
            stop.exceeded,
            LimitExceeded {
                relation: "Pair".to_string(),
                rows: 4,
                limit: 3,
            },
            "{workers} workers"
        );
        // No loop was cut, so the relation is whole, budget or not.
        assert_eq!(stop.standing, vec![("Pair", Standing::Whole)]);
        assert_eq!(rows(&stop.results.pair), vec![(1, 4), (3, 2), (3, 4)]);
    }
}

/// The edges of a graph whose node 2 is first found at distance 10 and
/// then at distance 2, through node 3.
const DETOUR: [(i32, i32, i32); 3] = [(1, 2, 10), (1, 3, 1), (3, 2, 1)];

/// A lattice relation is held to the rows it ends with, one a key, in a
/// static loop too, where every distance found on the way is announced
/// and kept until the loop is left.
#[test]
fn a_static_lattice_relation_is_counted_by_key() {
    for workers in [1, 4] {
        let results = within_patience(move || {
            let mut engine = limit_dist_static::IncrementalEngine::new(workers);
            engine.insert_edge(DETOUR.to_vec());
            engine
                .try_commit()
                .expect("three nodes are within the budget")
        });
        assert_eq!(
            rows(&results.dist),
            vec![(1, 0), (2, 2), (3, 1)],
            "{workers} workers"
        );
    }
}

/// A fourth node is past a static lattice relation's budget of three.
#[test]
fn a_static_lattice_relation_is_stopped_by_a_key_too_many() {
    let refused = within_patience(|| {
        let mut engine = limit_dist_static::IncrementalEngine::new(1);
        let mut edges = DETOUR.to_vec();
        edges.push((2, 4, 1));
        engine.insert_edge(edges);
        engine
            .try_commit()
            .expect_err("four nodes are past the budget")
    });
    assert_eq!(
        refused.exceeded(),
        &LimitExceeded {
            relation: "Dist".to_string(),
            rows: 4,
            limit: 3,
        }
    );
}

/// In a mutable loop a shorter distance replaces the longer one, and the
/// relation is within a budget of its nodes however its distances
/// improve; a fourth node, in a later commit, is past it.
#[test]
fn a_mutable_lattice_relation_is_counted_by_the_rows_it_holds() {
    for workers in [1, 4] {
        let (results, refused) = within_patience(move || {
            let mut engine = limit_dist_mutable::IncrementalEngine::new(workers);
            engine.insert_edge(DETOUR.to_vec());
            let results = engine
                .try_commit()
                .expect("three nodes are within the budget");
            engine.insert_edge(vec![(2, 4, 1)]);
            let refused = engine.try_commit().expect_err("four nodes are past it");
            (results, refused)
        });
        assert_eq!(
            rows(&results.dist),
            vec![(1, 0), (2, 2), (3, 1)],
            "{workers} workers"
        );
        assert_eq!(
            refused.exceeded(),
            &LimitExceeded {
                relation: "Dist".to_string(),
                rows: 4,
                limit: 3,
            },
            "{workers} workers"
        );
    }
}
