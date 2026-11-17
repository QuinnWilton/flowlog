//! Row budgets (`.limitsize`): the rows each limited relation holds as an
//! engine derives them, counted by every worker into one [`Limits`] the
//! engine's host also reads; the cut that ends every loop once a relation
//! grows past its budget ([`Limits::cut`]); and what the host is handed
//! then: the [`LimitExceeded`] relation, and in a [`Stop`] what the engine
//! had derived, with each relation's [`Standing`].
//! `docs/design/limitsize.md` is the contract of a stop.
//!
//! A relation's count is the sum of the weights of every change its
//! binding has emitted, so it is the relation's rows so far: inside a loop,
//! each iteration's changes, which sum to the rows derived until then.
//!
//! A row that replaces another, as a lattice relation's better value
//! does, arrives as an insertion and a retraction that one activation of
//! the operator before delivers together, in one batch or in two. A
//! worker therefore adds what an activation hands it at once
//! ([`Limits::counted`]): added a batch at a time, a relation holding
//! exactly its budget would pass it between the two.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicI64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use differential_dataflow::AsCollection;
use differential_dataflow::VecCollection;
use timely::dataflow::channels::pact::Pipeline;
use timely::dataflow::operators::generic::Operator;
use timely::progress::Timestamp;

use crate::diff::Append;
use crate::diff::Mutable;
use crate::diff::Static;
use crate::time::Epoch;
use crate::time::Iteration;
use crate::time::Round;

// =============================================================================
// Rows
// =============================================================================

/// A weight as the rows it adds to a relation's count.
pub trait Rows {
    /// The rows this weight adds: one for a presence, its signed count for
    /// a signed weight.
    fn rows(&self) -> i64;
}

impl Rows for Static {
    #[inline]
    fn rows(&self) -> i64 {
        1
    }
}

impl Rows for Append {
    #[inline]
    fn rows(&self) -> i64 {
        1
    }
}

impl Rows for Mutable {
    #[inline]
    fn rows(&self) -> i64 {
        i64::from(*self)
    }
}

// =============================================================================
// Limits
// =============================================================================

/// The program's row budgets and the rows each limited relation holds,
/// shared by every worker and the host.
///
/// Workers count without synchronizing with each other: a count and the
/// stop it causes are seen by the other workers soon, not at once, as
/// each feeds a loop back. The host reads them once every worker has
/// returned from the commit.
#[derive(Clone, Debug)]
pub struct Limits(Arc<Shared>);

#[derive(Debug)]
struct Shared {
    budgets: Vec<Budget>,
    /// Each budget's relation's rows so far, by the budget's position.
    held: Vec<AtomicI64>,
    /// The position of the first budget a relation outgrew, or
    /// [`Shared::NONE`].
    exceeded: AtomicUsize,
    /// Where each loop's feedback is cut, by the loop's index, made as the
    /// workers build their dataflows.
    loops: Mutex<BTreeMap<usize, Arc<Mutex<Cut>>>>,
}

#[derive(Debug)]
struct Budget {
    relation: &'static str,
    rows: u64,
}

impl Shared {
    const NONE: usize = usize::MAX;
}

impl Limits {
    /// Limits holding each relation of `budgets` to its rows, each relation
    /// counted at its position there.
    #[must_use]
    pub fn new(budgets: &[(&'static str, u64)]) -> Self {
        Self(Arc::new(Shared {
            budgets: budgets
                .iter()
                .map(|&(relation, rows)| Budget { relation, rows })
                .collect(),
            held: budgets.iter().map(|_| AtomicI64::new(0)).collect(),
            exceeded: AtomicUsize::new(Shared::NONE),
            loops: Mutex::default(),
        }))
    }

    /// Adds `updates`' weights to the rows of the relation at `index`, and
    /// records the stop when they grow past its budget. A stop, once
    /// recorded, is never replaced: the first relation to grow past its
    /// budget is the one reported.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not a position of the budgets the limits were
    /// made with: generated code counts only the relations it made them of.
    pub fn count<D, T, R: Rows>(&self, index: usize, updates: &[(D, T, R)]) {
        self.add(index, updates.iter().map(|(_, _, diff)| diff.rows()).sum());
    }

    /// Returns `rows` unchanged, its changes counted as
    /// [`Self::count`] counts them, everything one activation delivers
    /// added at once: a replacement's insertion is never counted ahead of
    /// its retraction, however the two are batched.
    ///
    /// # Panics
    ///
    /// The dataflow panics as [`Self::count`] does for an `index` that is
    /// not a budget's position.
    #[must_use]
    pub fn counted<'scope, T, D, R>(
        &self,
        index: usize,
        rows: VecCollection<'scope, T, D, R>,
    ) -> VecCollection<'scope, T, D, R>
    where
        T: Timestamp,
        D: Clone + 'static,
        R: Rows + Clone + 'static,
    {
        let limits = self.clone();
        rows.inner
            .unary(Pipeline, "Limit", move |_, _| {
                move |input, output| {
                    let mut rows = 0;
                    input.for_each_time(|time, data| {
                        let mut session = output.session(&time);
                        for chunk in data {
                            rows += chunk.iter().map(|(_, _, diff)| diff.rows()).sum::<i64>();
                            session.give_container(chunk);
                        }
                    });
                    limits.add(index, rows);
                }
            })
            .as_collection()
    }

    /// Returns `rows`, what the loop `index` feeds back into one of its
    /// variables, until a relation outgrows its budget; from then on,
    /// only the changes of the rounds the loop had fed back by then, on
    /// every worker and every variable the loop cuts under `index`. The
    /// variables then hold what the loop derived by one round, the round
    /// after derives nothing more, and the loop ends.
    ///
    /// # Panics
    ///
    /// Panics, as the dataflow does, if a thread panicked while it held
    /// the loop's state.
    #[must_use]
    pub fn cut<'scope, T, D, R>(
        &self,
        index: usize,
        rows: VecCollection<'scope, T, D, R>,
    ) -> VecCollection<'scope, T, D, R>
    where
        T: Round,
        D: Clone + 'static,
        R: Clone + 'static,
    {
        let limits = self.clone();
        let cut = Arc::clone(
            self.0
                .loops
                .lock()
                .expect("loops poisoned")
                .entry(index)
                .or_default(),
        );
        rows.inner
            .unary(Pipeline, "Cut", move |_, _| {
                move |input, output| {
                    input.for_each_time(|time, data| {
                        let mut session = output.session(&time);
                        for chunk in data {
                            // A change carries its own time, at or after
                            // the time it was sent under.
                            let at = |time: &T| (time.epoch(), time.round());
                            let Some(newest) = chunk.iter().map(|(_, time, _)| at(time)).max()
                            else {
                                continue;
                            };
                            let admitted = cut
                                .lock()
                                .expect("cut poisoned")
                                .admit(newest, limits.is_exceeded());
                            match admitted {
                                Admitted::All => {}
                                Admitted::Through(Some(last)) => {
                                    chunk.retain(|(_, time, _)| at(time) <= last);
                                }
                                Admitted::Through(None) => chunk.clear(),
                            }
                            session.give_container(chunk);
                        }
                    });
                }
            })
            .as_collection()
    }

    /// The loops whose feedback lost a change to the stop, by the index
    /// they cut under, in order: each ended at one of its rounds, short of
    /// its fixpoint. A loop that is not among them derived all it could
    /// from what it read.
    ///
    /// # Panics
    ///
    /// Panics if a worker panicked while it held a loop's state.
    #[must_use]
    pub fn cut_loops(&self) -> Vec<usize> {
        self.0
            .loops
            .lock()
            .expect("loops poisoned")
            .iter()
            .filter(|(_, cut)| cut.lock().expect("cut poisoned").dropped)
            .map(|(index, _)| *index)
            .collect()
    }

    /// Adds `rows` to the rows of the relation at `index`, recording the
    /// stop when they grow past its budget.
    fn add(&self, index: usize, rows: i64) {
        if rows == 0 {
            return;
        }
        let held = self.0.held[index].fetch_add(rows, Ordering::Relaxed) + rows;
        if u64::try_from(held).is_ok_and(|held| held > self.0.budgets[index].rows) {
            // Only the first stop is kept; a later one failing to replace
            // it is the point.
            let _ = self.0.exceeded.compare_exchange(
                Shared::NONE,
                index,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    /// Returns `true` if some relation has grown past its budget: the
    /// check a worker makes for every batch a loop feeds back, so it costs
    /// one load.
    #[must_use]
    #[inline]
    pub fn is_exceeded(&self) -> bool {
        self.0.exceeded.load(Ordering::Relaxed) != Shared::NONE
    }

    /// The first relation to grow past its budget, with the rows it held
    /// when read, or `None` while every relation is within its budget.
    #[must_use]
    pub fn exceeded(&self) -> Option<LimitExceeded> {
        let index = self.0.exceeded.load(Ordering::Relaxed);
        let budget = self.0.budgets.get(index)?;
        Some(LimitExceeded {
            relation: budget.relation,
            rows: self.0.held[index].load(Ordering::Relaxed),
            limit: budget.rows,
        })
    }
}

// =============================================================================
// LimitExceeded
// =============================================================================

/// A relation grew past the rows its `.limitsize` holds it to, and the
/// engine cut every loop of the commit deriving it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LimitExceeded {
    /// The relation, as the program spells it.
    pub relation: &'static str,
    /// The rows it held when read, past `limit`: the loops are cut as
    /// the workers see the count, not at the row that crossed it.
    pub rows: i64,
    /// The rows its `.limitsize` holds it to.
    pub limit: u64,
}

impl fmt::Display for LimitExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "relation `{}` outgrew its limit of {} rows (`.limitsize`), with {} and growing",
            self.relation, self.limit, self.rows
        )
    }
}

impl std::error::Error for LimitExceeded {}

// =============================================================================
// Cut
// =============================================================================

/// Where one loop's feedback is cut, shared by its variables and by every
/// worker, so that all of them keep the same rounds.
#[derive(Debug, Default)]
struct Cut {
    /// The newest time any variable has been fed, while nothing is cut.
    fed: Option<(Epoch, Iteration)>,
    /// Once a stop is seen: the last time the variables are fed, or
    /// `None` inside when they had been fed nothing.
    through: Option<Option<(Epoch, Iteration)>>,
    /// Whether a change after `through` has been dropped.
    dropped: bool,
}

/// How much of a batch of changes a loop's variable is fed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admitted {
    All,
    /// Only the changes at or before this time; none for `None`.
    Through(Option<(Epoch, Iteration)>),
}

impl Cut {
    /// Decides how much of a batch whose newest change is at `newest` the
    /// loop's variables are fed, `stopped` saying whether a relation has
    /// outgrown its budget. The first batch to arrive after the stop
    /// fixes the cut at the newest time fed until then, so a change at or
    /// before that time is still fed however late it arrives, on any
    /// worker, and the variables end holding every change of whole rounds.
    fn admit(&mut self, newest: (Epoch, Iteration), stopped: bool) -> Admitted {
        let through = match self.through {
            Some(through) => through,
            None if stopped => *self.through.insert(self.fed),
            None => {
                self.fed = self.fed.max(Some(newest));
                return Admitted::All;
            }
        };
        if Some(newest) <= through {
            return Admitted::All;
        }
        self.dropped = true;
        Admitted::Through(through)
    }
}

// =============================================================================
// Standing
// =============================================================================

/// What a relation's rows are worth once a stop has cut loops short: see `docs/design/limitsize.md` for the argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Standing {
    /// The relation's rows, all of them: nothing it is derived from was
    /// cut short.
    Whole,
    /// Rows of the relation and no others, with some perhaps missing: it
    /// is derived from a loop cut short, by rules that only gain rows as
    /// what they read does.
    Prefix,
    /// A lattice relation derived from a loop cut short: each row holds a
    /// value its rules derived for the row's key, where the whole relation
    /// holds that key with that value or a better one. Keys may be missing.
    Bound,
    /// Rows that say nothing of the relation: its rules negate or
    /// aggregate a relation cut short, read a [`Standing::Bound`] value
    /// outside a lattice relation, or read another withheld relation. The
    /// engine publishes none of them.
    Withheld,
}

impl fmt::Display for Standing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Whole => "whole",
            Self::Prefix => "prefix",
            Self::Bound => "bound",
            Self::Withheld => "withheld",
        })
    }
}

/// A relation as its standing is decided from: the loops that derive it
/// and the relations its rules read. An input is one no loop derives and
/// with nothing to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Derived {
    /// The relation, as the program spells it.
    pub name: &'static str,
    /// Whether the relation keeps one best value per key (`min`/`max`).
    pub lattice: bool,
    /// The loops that derive the relation, by the index each cuts under
    /// ([`Limits::cut`]).
    pub loops: &'static [usize],
    /// The relations its rules read rows of, by position in the table
    /// that holds this one.
    pub reads: &'static [usize],
    /// The relations its rules negate or aggregate, which they must read
    /// whole, by position in the same table.
    pub needs: &'static [usize],
}

/// Returns the standing of each relation of `relations`, in order, after a
/// stop that cut the loops `cut` short ([`Limits::cut_loops`]).
///
/// # Panics
///
/// Panics if a relation reads or needs a position outside `relations`.
#[must_use]
pub fn standings(relations: &[Derived], cut: &[usize]) -> Vec<Standing> {
    // Each pass can only mark more relations, so both loops end.
    let mut short: Vec<bool> = relations
        .iter()
        .map(|relation| relation.loops.iter().any(|index| cut.contains(index)))
        .collect();
    loop {
        let mut changed = false;
        for (position, relation) in relations.iter().enumerate() {
            let reads_short = relation
                .reads
                .iter()
                .chain(relation.needs)
                .any(|read| short[*read]);
            if !short[position] && reads_short {
                short[position] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut withheld = vec![false; relations.len()];
    loop {
        let mut changed = false;
        for (position, relation) in relations.iter().enumerate() {
            if withheld[position] || !short[position] {
                continue;
            }
            let needs_short = relation.needs.iter().any(|need| short[*need]);
            let reads_unsound = relation.reads.iter().any(|read| {
                withheld[*read] || (short[*read] && relations[*read].lattice && !relation.lattice)
            });
            if needs_short || reads_unsound {
                withheld[position] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    relations
        .iter()
        .enumerate()
        .map(|(position, relation)| {
            if !short[position] {
                Standing::Whole
            } else if withheld[position] {
                Standing::Withheld
            } else if relation.lattice {
                Standing::Bound
            } else {
                Standing::Prefix
            }
        })
        .collect()
}

// =============================================================================
// Stop
// =============================================================================

/// A commit a relation's budget stopped: the relation, and beside it what
/// the engine had derived when every loop had ended, `results`, which is
/// not the commit's output. `docs/design/limitsize.md` says what a reader
/// may conclude from each relation of it.
#[derive(Clone, Debug)]
pub struct Stop<R> {
    /// The first relation seen past its budget.
    pub exceeded: LimitExceeded,
    /// The changes to each output the commit made before it ended, with
    /// none for a relation whose standing is [`Standing::Withheld`].
    pub results: R,
    /// Each relation `results` has a field for, as the program spells it
    /// and in declaration order, with what its rows are worth.
    pub standing: Vec<(&'static str, Standing)>,
}

impl<R> fmt::Display for Stop<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.exceeded.fmt(f)
    }
}

impl<R: fmt::Debug> std::error::Error for Stop<R> {}

// =============================================================================
// Refused
// =============================================================================

/// Why an engine refused a commit over a row budget.
#[derive(Clone, Debug)]
pub enum Refused<R> {
    /// A relation outgrew its budget during this commit, which ended with
    /// every loop cut.
    Stopped(Box<Stop<R>>),
    /// An earlier commit was stopped by this relation: the engine applied
    /// nothing, and applies nothing again.
    AfterStop(LimitExceeded),
}

impl<R> Refused<R> {
    /// The relation that outgrew its budget.
    #[must_use]
    pub fn exceeded(&self) -> &LimitExceeded {
        match self {
            Self::Stopped(stop) => &stop.exceeded,
            Self::AfterStop(exceeded) => exceeded,
        }
    }
}

impl<R> fmt::Display for Refused<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stopped(stop) => stop.fmt(f),
            Self::AfterStop(exceeded) => {
                write!(f, "an earlier commit was stopped: {exceeded}")
            }
        }
    }
}

impl<R: fmt::Debug> std::error::Error for Refused<R> {}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use timely::dataflow::operators::generic::operator::source;

    use super::*;

    /// Rows of a relation's changes, at no particular time.
    fn changes<R: Copy>(weights: &[R]) -> Vec<((), (), R)> {
        weights.iter().map(|&weight| ((), (), weight)).collect()
    }

    /// A presence adds one row whatever it is; a signed weight adds its
    /// count, so a retraction takes a row away.
    // Cases: weight, rows.
    #[rstest]
    #[case::static_presence(Static.rows(), 1)]
    #[case::append_presence(Append.rows(), 1)]
    #[case::insertion(2_i32.rows(), 2)]
    #[case::retraction((-1_i32).rows(), -1)]
    fn a_weight_adds_its_rows(#[case] found: i64, #[case] rows: i64) {
        assert_eq!(found, rows);
    }

    #[test]
    fn rows_within_the_budget_stop_nothing() {
        let limits = Limits::new(&[("Reach", 3)]);
        limits.count(0, &changes(&[1_i32, 1, 1]));
        assert!(!limits.is_exceeded());
        assert_eq!(limits.exceeded(), None);
    }

    /// A budget is the most rows a relation may hold: one more stops it,
    /// counted across every worker's share.
    #[test]
    fn a_row_past_the_budget_stops_the_commit() {
        let limits = Limits::new(&[("Reach", 3)]);
        let worker = limits.clone();
        limits.count(0, &changes(&[Static, Static]));
        worker.count(0, &changes(&[Static, Static]));
        assert!(limits.is_exceeded());
        assert_eq!(
            limits.exceeded(),
            Some(LimitExceeded {
                relation: "Reach",
                rows: 4,
                limit: 3
            })
        );
    }

    /// Retractions count against the rows, so a relation that shrank back
    /// within its budget before growing again is held to the rows it has.
    #[test]
    fn retractions_take_rows_back() {
        let limits = Limits::new(&[("Reach", 3)]);
        limits.count(0, &changes(&[1_i32, 1, 1, -1, -1]));
        limits.count(0, &changes(&[1_i32, 1]));
        assert!(!limits.is_exceeded());
    }

    /// A relation at its budget that swaps one row for another stays
    /// within it, though the insertion comes in an earlier batch than the
    /// retraction: one activation delivers both, and they are added
    /// together.
    #[test]
    fn a_replacement_split_over_two_batches_stays_within_the_budget() {
        let limits = Limits::new(&[("Dist", 2)]);
        let counted = limits.clone();
        timely::execute_directly(move |worker| {
            worker.dataflow::<u64, _, _>(|scope| {
                let rows = source(scope, "Rows", |capability, _| {
                    let mut capability = Some(capability);
                    move |output| {
                        if let Some(capability) = capability.take() {
                            let mut session = output.session(&capability);
                            session.give_container(&mut vec![
                                (("a", 0), 0, 1_i32),
                                (("b", 5), 0, 1),
                                (("b", 1), 0, 1),
                            ]);
                            session.give_container(&mut vec![(("b", 5), 0, -1)]);
                        }
                    }
                })
                .as_collection();
                let _ = counted.counted(0, rows);
            });
        });
        assert!(!limits.is_exceeded());

        // Counted a batch at a time, the same changes pass the budget.
        let batches = Limits::new(&[("Dist", 2)]);
        batches.count(0, &changes(&[1_i32, 1, 1]));
        batches.count(0, &changes(&[-1_i32]));
        assert!(batches.is_exceeded());
    }

    /// The first relation past its budget is the one reported, with the
    /// rows it holds when read.
    #[test]
    fn the_first_relation_past_its_budget_is_reported() {
        let limits = Limits::new(&[("A", 1), ("B", 1)]);
        limits.count(1, &changes(&[1_i32, 1]));
        limits.count(0, &changes(&[1_i32, 1]));
        limits.count(1, &changes(&[1_i32]));
        assert_eq!(
            limits.exceeded(),
            Some(LimitExceeded {
                relation: "B",
                rows: 3,
                limit: 1
            })
        );
    }

    #[test]
    fn no_budgets_are_never_exceeded() {
        let limits = Limits::new(&[]);
        assert!(!limits.is_exceeded());
        assert_eq!(limits.exceeded(), None);
    }

    #[test]
    fn a_stop_names_the_relation_its_rows_and_its_limit() {
        let exceeded = LimitExceeded {
            relation: "Reach",
            rows: 12,
            limit: 10,
        };
        assert_eq!(
            exceeded.to_string(),
            "relation `Reach` outgrew its limit of 10 rows (`.limitsize`), with 12 and growing"
        );
    }

    // --- Cut ---

    /// Until a stop, every batch is fed whole, whatever its time.
    #[test]
    fn a_loop_feeds_everything_back_until_a_stop() {
        let mut cut = Cut::default();
        assert_eq!(cut.admit((1, 4), false), Admitted::All);
        assert_eq!(cut.admit((1, 2), false), Admitted::All);
        assert!(!cut.dropped);
    }

    /// The cut falls at the newest time fed before the stop was seen: a
    /// later change is dropped, and one at or before it is still fed,
    /// however late it comes.
    #[test]
    fn a_stop_cuts_a_loop_at_the_newest_time_it_had_fed() {
        let mut cut = Cut::default();
        assert_eq!(cut.admit((1, 4), false), Admitted::All);
        assert_eq!(cut.admit((1, 3), false), Admitted::All);
        assert_eq!(cut.admit((1, 5), true), Admitted::Through(Some((1, 4))));
        assert!(cut.dropped);
        assert_eq!(cut.admit((1, 4), true), Admitted::All);
        assert_eq!(cut.admit((0, 9), true), Admitted::All);
        assert_eq!(cut.admit((2, 0), true), Admitted::Through(Some((1, 4))));
    }

    /// A loop that had fed nothing back when the stop was seen feeds
    /// nothing back at all.
    #[test]
    fn a_stop_before_any_feedback_cuts_everything() {
        let mut cut = Cut::default();
        assert_eq!(cut.admit((0, 0), true), Admitted::Through(None));
        assert!(cut.dropped);
    }

    /// A loop whose feedback had all arrived by the cut lost nothing, and
    /// is not among the loops cut short.
    #[test]
    fn a_loop_that_lost_nothing_was_not_cut_short() {
        let mut cut = Cut::default();
        assert_eq!(cut.admit((1, 4), false), Admitted::All);
        assert_eq!(cut.admit((1, 4), true), Admitted::All);
        assert!(!cut.dropped);
    }

    /// Feeds `updates` through loop 3's cut of `limits` in one dataflow,
    /// and returns what came out, in order.
    fn fed_through_cut(
        limits: &Limits,
        updates: Vec<(u8, crate::time::OnceLoop, i32)>,
    ) -> Vec<(u8, crate::time::OnceLoop, i32)> {
        use std::sync::mpsc;

        let limits = limits.clone();
        let (seen, fed) = mpsc::channel();
        timely::execute_directly(move |worker| {
            worker.dataflow::<crate::time::OnceLoop, _, _>(|scope| {
                let rows = source(scope, "Rows", |capability, _| {
                    let mut pending = Some((capability, updates));
                    move |output| {
                        if let Some((capability, mut updates)) = pending.take() {
                            output.session(&capability).give_container(&mut updates);
                        }
                    }
                })
                .as_collection();
                limits
                    .cut(3, rows)
                    .inspect(move |update| seen.send(*update).expect("the test listens"));
            });
        });
        fed.try_iter().collect()
    }

    /// Within one batch, the changes after the cut are dropped and the
    /// rest fed; the loop is then among those cut short.
    #[test]
    fn a_cut_drops_the_changes_after_it_from_a_batch() {
        use timely::order::Product;

        let limits = Limits::new(&[("Reach", 1)]);
        let before = vec![(1, Product::new((), 2), 1), (2, Product::new((), 1), 1)];
        assert_eq!(fed_through_cut(&limits, before.clone()), before);
        assert_eq!(limits.cut_loops(), Vec::<usize>::new());

        limits.count(0, &changes(&[1_i32, 1]));
        let after = vec![
            (3, Product::new((), 2), 1),
            (4, Product::new((), 3), 1),
            (5, Product::new((), 0), -1),
        ];
        assert_eq!(
            fed_through_cut(&limits, after),
            vec![(3, Product::new((), 2), 1), (5, Product::new((), 0), -1)]
        );
        assert_eq!(limits.cut_loops(), vec![3]);
    }

    // --- Standing ---

    /// A relation derived by loop 0, or by none, reading and needing the
    /// given positions.
    fn derived(
        name: &'static str,
        lattice: bool,
        looped: bool,
        reads: &'static [usize],
        needs: &'static [usize],
    ) -> Derived {
        Derived {
            name,
            lattice,
            loops: if looped { &[0] } else { &[] },
            reads,
            needs,
        }
    }

    /// With no loop cut short, every relation is whole.
    #[test]
    fn every_relation_is_whole_when_no_loop_was_cut() {
        let relations = [
            derived("Reach", false, true, &[0], &[]),
            derived("Alone", false, false, &[], &[0]),
        ];
        assert_eq!(
            standings(&relations, &[]),
            vec![Standing::Whole, Standing::Whole]
        );
        assert_eq!(
            standings(&relations, &[7]),
            vec![Standing::Whole, Standing::Whole]
        );
    }

    /// A relation's standing follows from how its rules read the cut
    /// loop's relation, through any number of relations between.
    // Cases: what the relation is and reads, its standing. Position 0 is
    // `Reach`, cut short; 1 is `Dist`, a lattice relation over it.
    #[rstest]
    #[case::reads_rows(derived("R", false, false, &[0], &[]), Standing::Prefix)]
    #[case::reads_nothing_cut(derived("R", false, false, &[], &[]), Standing::Whole)]
    #[case::negates_or_aggregates(derived("R", false, false, &[], &[0]), Standing::Withheld)]
    #[case::lattice_over_rows(derived("R", true, false, &[0], &[]), Standing::Bound)]
    #[case::lattice_over_a_bound(derived("R", true, false, &[1], &[]), Standing::Bound)]
    #[case::rows_of_a_bound(derived("R", false, false, &[1], &[]), Standing::Withheld)]
    #[case::lattice_aggregating(derived("R", true, false, &[0], &[1]), Standing::Withheld)]
    fn a_relations_standing_follows_from_what_its_rules_read(
        #[case] relation: Derived,
        #[case] standing: Standing,
    ) {
        let relations = [
            derived("Reach", false, true, &[0], &[]),
            derived("Dist", true, false, &[0], &[]),
            relation,
            // Reads the case's relation, and so shares its fate unless
            // it is whole.
            derived("Next", false, false, &[2], &[]),
        ];
        let next = match standing {
            Standing::Whole => Standing::Whole,
            Standing::Prefix => Standing::Prefix,
            Standing::Bound | Standing::Withheld => Standing::Withheld,
        };
        assert_eq!(
            standings(&relations, &[0]),
            vec![Standing::Prefix, Standing::Bound, standing, next]
        );
    }

    /// Relations of one cut loop that read a lattice relation of it are
    /// withheld together, the lattice relation included: its values came
    /// from rows that are withheld.
    #[test]
    fn a_loop_through_a_lattice_value_is_withheld_whole() {
        let relations = [
            derived("Dist", true, true, &[1], &[]),
            derived("Hop", false, true, &[0], &[]),
        ];
        assert_eq!(
            standings(&relations, &[0]),
            vec![Standing::Withheld, Standing::Withheld]
        );
    }

    // --- Stop and Refused ---

    #[test]
    fn a_refusal_names_the_relation_that_stopped_the_engine() {
        let exceeded = LimitExceeded {
            relation: "Reach",
            rows: 12,
            limit: 10,
        };
        let stopped: Refused<()> = Refused::Stopped(Box::new(Stop {
            exceeded: exceeded.clone(),
            results: (),
            standing: Vec::new(),
        }));
        assert_eq!(stopped.exceeded(), &exceeded);
        assert_eq!(stopped.to_string(), exceeded.to_string());
        let after: Refused<()> = Refused::AfterStop(exceeded.clone());
        assert_eq!(after.exceeded(), &exceeded);
        assert_eq!(
            after.to_string(),
            format!("an earlier commit was stopped: {exceeded}")
        );
    }
}
