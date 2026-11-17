//! Row budgets (`.limitsize`): the rows each limited relation holds as an
//! engine derives them, counted by every worker into one [`Limits`] the
//! engine's host also reads; the cut that ends every loop once a relation
//! grows past its budget ([`Limits::cut`]); and what the host is handed
//! then: the [`LimitExceeded`] relation, and in a [`Stop`] what the engine
//! had derived, with each relation's [`Standing`].
//! `docs/design/limitsize.md` is the contract of a stop.
//!
//! A budget is tested against the rows a relation holds, never against
//! rows on their way in or out. Rows that can only be added are counted
//! as they arrive, since no count of them is ever taken back
//! ([`Counted`] for [`Static`] and [`Append`]). Rows that can be retracted
//! are counted by the time they change at, and a time's count is tested
//! once no worker can change it ([`Counted`] for [`Mutable`]): inside a
//! loop that is each round's rows, as the loop would hold them if it had
//! been run on the epoch's inputs from nothing. An engine that has
//! finished an epoch says so ([`Limits::close`]), which tests whatever of
//! the epoch a counter has not yet been scheduled to test.

use std::collections::BTreeMap;
use std::fmt;
use std::hash::Hash;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::AtomicI64;
use std::sync::atomic::Ordering;

use differential_dataflow::AsCollection;
use differential_dataflow::VecCollection;
use rustc_hash::FxHashSet;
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
// Counted
// =============================================================================

/// A weight whose rows can be counted against a budget, at times `T`: how
/// depends on whether the weight can take a row back.
pub trait Counted<T: Timestamp>: Rows + Clone + 'static {
    /// Applies the contract of [`Limits::counted`].
    fn counted<'scope, D>(
        limits: &Limits,
        index: usize,
        rows: VecCollection<'scope, T, D, Self>,
    ) -> VecCollection<'scope, T, D, Self>
    where
        D: Clone + 'static;
}

/// Implements [`Counted`] for a weight that only adds rows: the count
/// only grows, so it is the relation's rows at every moment, and is
/// tested as each batch arrives.
macro_rules! counted_as_it_arrives {
    ($weight:ty) => {
        impl<T: Timestamp> Counted<T> for $weight {
            fn counted<'scope, D>(
                limits: &Limits,
                index: usize,
                rows: VecCollection<'scope, T, D, Self>,
            ) -> VecCollection<'scope, T, D, Self>
            where
                D: Clone + 'static,
            {
                let limits = limits.clone();
                rows.inner
                    .unary(Pipeline, "Limit", move |_, _| {
                        move |input, output| {
                            let mut rows = 0;
                            input.for_each_time(|time, data| {
                                let mut session = output.session(&time);
                                for chunk in data {
                                    rows +=
                                        chunk.iter().map(|(_, _, diff)| diff.rows()).sum::<i64>();
                                    session.give_container(chunk);
                                }
                            });
                            limits.arrive(index, rows);
                        }
                    })
                    .as_collection()
            }
        }
    };
}

counted_as_it_arrives!(Static);
counted_as_it_arrives!(Append);

/// A signed weight's rows are counted by the time of each change. A
/// time's count, every change at or before it added up, is the rows the
/// relation holds at that time, and it is tested once the operator's
/// frontier has passed the time: no worker has a change at it left to
/// count then, whatever order the changes arrived in.
impl<T: Round> Counted<T> for Mutable {
    fn counted<'scope, D>(
        limits: &Limits,
        index: usize,
        rows: VecCollection<'scope, T, D, Self>,
    ) -> VecCollection<'scope, T, D, Self>
    where
        D: Clone + 'static,
    {
        let limits = limits.clone();
        limits.0.budgets[index]
            .settled
            .lock()
            .expect("count poisoned")
            .restarts = T::RESTARTS;
        rows.inner
            .unary_frontier(Pipeline, "Limit", move |_, _| {
                // The frontier last settled against: an activation that
                // brings no change and no progress has nothing to settle.
                let mut settled: Option<Vec<(Epoch, Iteration)>> = None;
                move |(input, frontier), output| {
                    // The changes of this activation, by time: a run of
                    // changes at one time is one entry.
                    let mut changes: Vec<((Epoch, Iteration), i64)> = Vec::new();
                    input.for_each_time(|time, data| {
                        let mut session = output.session(&time);
                        for chunk in data {
                            for (_, time, diff) in chunk.iter() {
                                let at = (time.epoch(), time.round());
                                match changes.last_mut() {
                                    Some((last, rows)) if *last == at => *rows += diff.rows(),
                                    _ => changes.push((at, diff.rows())),
                                }
                            }
                            session.give_container(chunk);
                        }
                    });
                    let frontier: Vec<(Epoch, Iteration)> = frontier
                        .frontier()
                        .iter()
                        .map(|time| (time.epoch(), time.round()))
                        .collect();
                    if changes.is_empty() && settled.as_ref() == Some(&frontier) {
                        return;
                    }
                    limits.settle(index, &changes, &frontier);
                    settled = Some(frontier);
                }
            })
            .as_collection()
    }
}

// =============================================================================
// Limits
// =============================================================================

/// The program's row budgets and the rows each limited relation holds,
/// shared by every worker and the host.
///
/// Workers count without waiting for each other: a stop one causes is
/// seen by the others soon, not at once, as each feeds a loop back. The
/// host reads the stop once every worker has returned from the commit.
#[derive(Clone, Debug)]
pub struct Limits(Arc<Shared>);

#[derive(Debug)]
struct Shared {
    budgets: Vec<Budget>,
    /// The first budget a relation was found past, by position, with the
    /// rows the relation held.
    stop: OnceLock<(usize, i64)>,
    /// Where each loop's feedback is cut, by the loop's index, made as the
    /// workers build their dataflows.
    loops: Mutex<BTreeMap<usize, Arc<Mutex<Cut>>>>,
}

#[derive(Debug)]
struct Budget {
    relation: String,
    rows: u64,
    /// The rows that have arrived, for a relation that only gains rows.
    arrived: AtomicI64,
    /// The rows by the time they changed at, for a relation that can
    /// lose rows.
    settled: Mutex<Settled>,
}

impl Limits {
    /// Limits holding each relation of `budgets` to its rows, each relation
    /// counted at its position there.
    #[must_use]
    pub fn new(budgets: &[(&str, u64)]) -> Self {
        Self(Arc::new(Shared {
            budgets: budgets
                .iter()
                .map(|&(relation, rows)| Budget {
                    relation: relation.to_string(),
                    rows,
                    arrived: AtomicI64::new(0),
                    settled: Mutex::default(),
                })
                .collect(),
            stop: OnceLock::new(),
            loops: Mutex::default(),
        }))
    }

    /// Returns `rows` unchanged, the binding of the relation at `index`,
    /// with the rows it holds counted, and the stop recorded when they
    /// are more than the relation's budget. A stop, once recorded, is
    /// never replaced: the first relation found past its budget is the
    /// one reported.
    ///
    /// The count is of rows held, whatever the weight ([`Counted`]): a
    /// relation that ends a commit within its budget is not stopped for
    /// the order its changes arrived in.
    ///
    /// # Panics
    ///
    /// The dataflow panics for an `index` that is not a position of the
    /// budgets the limits were made with (generated code counts only the
    /// relations it made them of), or if a thread panicked while it held
    /// the relation's count.
    #[must_use]
    pub fn counted<'scope, T, D, R>(
        &self,
        index: usize,
        rows: VecCollection<'scope, T, D, R>,
    ) -> VecCollection<'scope, T, D, R>
    where
        T: Timestamp,
        D: Clone + 'static,
        R: Counted<T>,
    {
        R::counted(self, index, rows)
    }

    /// Returns `rows` unchanged, the binding of the relation at `index`,
    /// counted as [`Self::counted`] counts it, but a row only when its
    /// `key` is new to the worker: for a relation that announces a
    /// better row for a key without taking the row before back, as a
    /// lattice relation of static rows does, and so holds one row a key
    /// however many it announced.
    ///
    /// Every row of one key must reach the same worker, as the rows a
    /// lattice merge emits do. The keys are held for the dataflow's life.
    ///
    /// # Panics
    ///
    /// The dataflow panics as that of [`Self::counted`] does.
    #[must_use]
    pub fn counted_keys<'scope, T, D, K, V>(
        &self,
        index: usize,
        rows: VecCollection<'scope, T, D, Static>,
        mut key: impl FnMut(D) -> (K, V) + 'static,
    ) -> VecCollection<'scope, T, D, Static>
    where
        T: Timestamp,
        D: Clone + 'static,
        K: Eq + Hash + 'static,
    {
        let limits = self.clone();
        rows.inner
            .unary(Pipeline, "Limit", move |_, _| {
                let mut keys = FxHashSet::default();
                move |input, output| {
                    let mut rows = 0;
                    input.for_each_time(|time, data| {
                        let mut session = output.session(&time);
                        for chunk in data {
                            for (row, ..) in chunk.iter() {
                                rows += i64::from(keys.insert(key(row.clone()).0));
                            }
                            session.give_container(chunk);
                        }
                    });
                    limits.arrive(index, rows);
                }
            })
            .as_collection()
    }

    /// Adds `rows` to the rows of the relation at `index`, one that only
    /// gains rows, and records the stop when they pass its budget.
    fn arrive(&self, index: usize, rows: i64) {
        if rows == 0 {
            return;
        }
        let budget = &self.0.budgets[index];
        let held = budget.arrived.fetch_add(rows, Ordering::Relaxed) + rows;
        if past(held, budget.rows) {
            self.stop(index, held);
        }
    }

    /// Adds `changes`, rows by the time they changed at, to the relation
    /// at `index`, and tests every time `frontier` has passed, recording
    /// the stop when one holds more rows than the relation's budget.
    fn settle(
        &self,
        index: usize,
        changes: &[((Epoch, Iteration), i64)],
        frontier: &[(Epoch, Iteration)],
    ) {
        let budget = &self.0.budgets[index];
        let mut settled = budget.settled.lock().expect("count poisoned");
        for ((epoch, round), rows) in changes {
            settled.add(*epoch, *round, *rows);
        }
        if let Some(held) = settled.settle(frontier, budget.rows) {
            self.stop(index, held);
        }
    }

    /// Tests every time of `epoch` and of the epochs before it that has
    /// not been tested yet, for every relation, in the budgets' order,
    /// recording the stop when one holds more rows than its relation's
    /// budget.
    ///
    /// For a worker to call once its dataflow has finished `epoch`: every
    /// output's frontier has passed it, so every change of it has been
    /// counted, on every worker. A counter tests a time when it is next
    /// scheduled after its frontier passed the time, which the end of an
    /// epoch does not wait for; without this call a relation first past
    /// its budget in an epoch's last round could be reported by the next
    /// commit instead. Calling it again, or from every worker, changes
    /// nothing.
    ///
    /// # Panics
    ///
    /// Panics if a thread panicked while it held a relation's count.
    pub fn close(&self, epoch: Epoch) {
        // Every time of a later epoch, and no time of this one: `None`
        // past the last epoch, where no time is left at all.
        let frontier: Vec<(Epoch, Iteration)> = epoch
            .checked_add(1)
            .map(|next| (next, 0))
            .into_iter()
            .collect();
        for (index, budget) in self.0.budgets.iter().enumerate() {
            let held = budget
                .settled
                .lock()
                .expect("count poisoned")
                .settle(&frontier, budget.rows);
            if let Some(held) = held {
                self.stop(index, held);
            }
        }
    }

    /// Records that the relation at `index` holds `rows`, past its
    /// budget, unless a stop is recorded already.
    fn stop(&self, index: usize, rows: i64) {
        // Only the first stop is kept; a later one failing to replace it
        // is the point.
        let _ = self.0.stop.set((index, rows));
    }

    /// Returns `true` if some relation has been found past its budget:
    /// the check a worker makes for every batch a loop feeds back, so it
    /// costs one load.
    #[must_use]
    #[inline]
    pub fn is_exceeded(&self) -> bool {
        self.0.stop.get().is_some()
    }

    /// The first relation found past its budget, with the rows it held
    /// then, or `None` while every relation is within its budget.
    #[must_use]
    pub fn exceeded(&self) -> Option<LimitExceeded> {
        let (index, rows) = *self.0.stop.get()?;
        let budget = &self.0.budgets[index];
        Some(LimitExceeded {
            relation: budget.relation.clone(),
            rows,
            limit: budget.rows,
        })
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
}

/// Returns `true` if `held` rows are more than a budget of `rows`.
fn past(held: i64, rows: u64) -> bool {
    u64::try_from(held).is_ok_and(|held| held > rows)
}

// =============================================================================
// Settled
// =============================================================================

/// A relation's signed changes by the time they happened at, summed as
/// far as the frontier allows: the rows the relation holds at each time
/// that no worker can change any more.
///
/// A time is an epoch and a round of it ([`Round`]). Epochs settle in
/// order: the rounds of the earliest epoch with changes are tested as the
/// frontier passes them, and once it has passed the epoch whole, the
/// epoch's changes join `closed`, which every later epoch counts from.
#[derive(Debug, Default)]
struct Settled {
    /// The changes of every closed epoch, by round. Where a later epoch
    /// does not compute its rounds again, one entry: their sum.
    closed: Vec<i64>,
    /// The changes of each epoch the frontier has not passed, by round.
    open: BTreeMap<Epoch, Vec<i64>>,
    /// Whether a later epoch computes its rounds again
    /// ([`Round::RESTARTS`] of the times the relation is counted at).
    restarts: bool,
    /// How many rounds of the earliest open epoch have been tested.
    tested: usize,
    /// The rows the relation holds at the last round tested.
    held: i64,
}

impl Settled {
    /// Adds a change of `rows` at `round` of `epoch`.
    fn add(&mut self, epoch: Epoch, round: Iteration, rows: i64) {
        if rows == 0 {
            return;
        }
        let rounds = self.open.entry(epoch).or_default();
        let round = round as usize;
        if rounds.len() <= round {
            rounds.resize(round + 1, 0);
        }
        rounds[round] += rows;
    }

    /// Tests every time `frontier` has passed and that was not tested
    /// before, in order, and returns the rows held at the first one found
    /// holding more than `budget`.
    ///
    /// A time's rows are the changes at every time before or at it. Where
    /// rounds restart, that is the changes at the same or an earlier round
    /// of the same or an earlier epoch; elsewhere, every change of an
    /// earlier epoch and the changes up to the round in its own.
    fn settle(&mut self, frontier: &[(Epoch, Iteration)], budget: u64) -> Option<i64> {
        while let Some((&epoch, rounds)) = self.open.first_key_value() {
            let earliest = frontier.iter().map(|(epoch, _)| *epoch).min();
            // Past the last round with a change, a time holds what that
            // round does.
            let last = self.closed.len().max(rounds.len());
            let (through, closes) = match earliest {
                Some(earliest) if earliest < epoch => return None,
                Some(earliest) if earliest == epoch => {
                    let pending = frontier
                        .iter()
                        .filter(|(at, _)| *at == epoch)
                        .map(|(_, round)| *round as usize)
                        .min()
                        .unwrap_or(last);
                    (last.min(pending), false)
                }
                Some(_) | None => (last, true),
            };
            while self.tested < through {
                let closed = self.closed.get(self.tested).copied().unwrap_or(0);
                let open = rounds.get(self.tested).copied().unwrap_or(0);
                self.held += closed + open;
                self.tested += 1;
                if past(self.held, budget) {
                    return Some(self.held);
                }
            }
            if !closes {
                return None;
            }
            let (_, rounds) = self.open.pop_first()?;
            if self.restarts {
                if self.closed.len() < rounds.len() {
                    self.closed.resize(rounds.len(), 0);
                }
                for (closed, rows) in self.closed.iter_mut().zip(rounds) {
                    *closed += rows;
                }
            } else {
                let rows = self.closed.iter().sum::<i64>() + rounds.iter().sum::<i64>();
                self.closed = vec![rows];
            }
            self.tested = 0;
            self.held = 0;
        }
        None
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
    pub relation: String,
    /// The rows it held when it was found past `limit`. For a relation
    /// that can lose rows, the rows of the first round found holding too
    /// many, the same on every run; for one that only gains rows, the rows
    /// that had arrived when a worker noticed, which may differ.
    pub rows: i64,
    /// The rows its `.limitsize` holds it to.
    pub limit: u64,
}

impl fmt::Display for LimitExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "relation `{}` outgrew its limit of {} rows (`.limitsize`), holding {}",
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
pub struct Derived<'a> {
    /// The relation, as the program spells it.
    pub name: &'a str,
    /// Whether the relation keeps one best value per key (`min`/`max`).
    pub lattice: bool,
    /// The loops that derive the relation, by the index each cuts under
    /// ([`Limits::cut`]).
    pub loops: &'a [usize],
    /// The relations its rules read rows of, by position in the table
    /// that holds this one.
    pub reads: &'a [usize],
    /// The relations its rules negate or aggregate, which they must read
    /// whole, by position in the same table.
    pub needs: &'a [usize],
}

/// Returns the standing of each relation of `relations`, in order, after a
/// stop that cut the loops `cut` short ([`Limits::cut_loops`]).
///
/// # Panics
///
/// Panics if a relation reads or needs a position outside `relations`.
#[must_use]
pub fn standings(relations: &[Derived<'_>], cut: &[usize]) -> Vec<Standing> {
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

    // --- Rows that only arrive ---

    #[test]
    fn rows_within_the_budget_stop_nothing() {
        let limits = Limits::new(&[("Reach", 3)]);
        limits.arrive(0, 3);
        assert!(!limits.is_exceeded());
        assert_eq!(limits.exceeded(), None);
    }

    /// A budget is the most rows a relation may hold: one more stops it,
    /// counted across every worker's share.
    #[test]
    fn a_row_past_the_budget_stops_the_commit() {
        let limits = Limits::new(&[("Reach", 3)]);
        let worker = limits.clone();
        limits.arrive(0, 2);
        worker.arrive(0, 2);
        assert!(limits.is_exceeded());
        assert_eq!(
            limits.exceeded(),
            Some(LimitExceeded {
                relation: "Reach".to_string(),
                rows: 4,
                limit: 3
            })
        );
    }

    /// The first relation found past its budget is the one reported, with
    /// the rows it held then, whatever arrives afterwards.
    #[test]
    fn the_first_relation_past_its_budget_is_reported() {
        let limits = Limits::new(&[("A", 1), ("B", 1)]);
        limits.arrive(1, 2);
        limits.arrive(0, 2);
        limits.arrive(1, 1);
        assert_eq!(
            limits.exceeded(),
            Some(LimitExceeded {
                relation: "B".to_string(),
                rows: 2,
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
            relation: "Reach".to_string(),
            rows: 12,
            limit: 10,
        };
        assert_eq!(
            exceeded.to_string(),
            "relation `Reach` outgrew its limit of 10 rows (`.limitsize`), holding 12"
        );
    }

    /// Runs one dataflow that counts `updates` as relation 0 of `limits`,
    /// by key when `by_key` says so and by row otherwise.
    fn count_static(limits: &Limits, updates: Vec<((u8, u8), (), Static)>, by_key: bool) {
        let limits = limits.clone();
        timely::execute_directly(move |worker| {
            worker.dataflow::<(), _, _>(|scope| {
                let rows = source(scope, "Rows", |capability, _| {
                    let mut pending = Some((capability, updates));
                    move |output| {
                        if let Some((capability, mut updates)) = pending.take() {
                            output.session(&capability).give_container(&mut updates);
                        }
                    }
                })
                .as_collection();
                let _ = if by_key {
                    limits.counted_keys(0, rows, |(key, value)| (key, value))
                } else {
                    limits.counted(0, rows)
                };
            });
        });
    }

    /// A relation that announces a better row for a key and keeps the
    /// one before holds one row a key: counted by key it is within a
    /// budget of its keys, where counted by row it is not.
    #[test]
    fn rows_counted_by_key_count_a_key_once() {
        let announced = vec![
            ((1, 9), (), Static),
            ((2, 7), (), Static),
            ((1, 5), (), Static),
            ((1, 3), (), Static),
        ];
        let by_key = Limits::new(&[("Dist", 2)]);
        count_static(&by_key, announced.clone(), true);
        assert_eq!(by_key.exceeded(), None);

        let by_row = Limits::new(&[("Dist", 2)]);
        count_static(&by_row, announced, false);
        assert_eq!(by_row.exceeded().map(|exceeded| exceeded.rows), Some(4));
    }

    /// A key past the budget stops the commit, counted by key too.
    #[test]
    fn a_key_past_the_budget_stops_the_commit() {
        let limits = Limits::new(&[("Dist", 2)]);
        let announced = vec![
            ((1, 9), (), Static),
            ((2, 7), (), Static),
            ((3, 5), (), Static),
        ];
        count_static(&limits, announced, true);
        assert_eq!(limits.exceeded().map(|exceeded| exceeded.rows), Some(3));
    }

    // --- Rows that can be retracted ---

    /// The changes `(epoch, round, rows)` added to a fresh count, of
    /// times whose rounds restart or do not.
    fn settled(restarts: bool, changes: &[(Epoch, Iteration, i64)]) -> Settled {
        let mut settled = Settled {
            restarts,
            ..Settled::default()
        };
        for (epoch, round, rows) in changes {
            settled.add(*epoch, *round, *rows);
        }
        settled
    }

    /// A round is tested only once the frontier has passed it: until
    /// then a worker may still retract what another inserted.
    #[test]
    fn a_round_is_tested_once_the_frontier_has_passed_it() {
        let mut count = settled(true, &[(1, 0, 2), (1, 1, 2)]);
        assert_eq!(count.settle(&[(1, 1)], 3), None);
        count.add(1, 1, -1);
        assert_eq!(count.settle(&[(1, 2)], 3), None);
        count.add(1, 2, 1);
        assert_eq!(count.settle(&[(1, 3)], 3), Some(4));
    }

    /// A round's rows are the changes of every round up to it, so a
    /// relation is stopped at the first round that holds too many, with
    /// the rows of that round.
    #[test]
    fn the_first_round_past_the_budget_stops_the_commit() {
        let mut count = settled(true, &[(1, 0, 2), (1, 1, 2), (1, 2, 5)]);
        assert_eq!(count.settle(&[(1, 9)], 3), Some(4));
    }

    /// An epoch the frontier has left is tested to its last round.
    // Cases: the frontier.
    #[rstest]
    #[case::a_later_epoch(&[(2, 0)])]
    #[case::no_time_at_all(&[])]
    fn an_epoch_the_frontier_has_left_is_tested_whole(#[case] frontier: &[(Epoch, Iteration)]) {
        let mut count = settled(true, &[(1, 0, 2), (1, 4, 2)]);
        assert_eq!(count.settle(frontier, 3), Some(4));
    }

    /// Nothing is tested while the frontier is at an earlier epoch than
    /// the changes.
    #[test]
    fn an_epoch_the_frontier_has_not_reached_is_not_tested() {
        let mut count = settled(true, &[(2, 0, 9)]);
        assert_eq!(count.settle(&[(1, 5)], 3), None);
        assert_eq!(count.settle(&[(2, 1)], 3), Some(9));
    }

    /// Where rounds restart, a later epoch's round holds the changes of
    /// the same and earlier rounds of every epoch: a row retracted at a
    /// late round and others inserted at an early one leave each round
    /// within a budget the relation fills, though the insertions come
    /// first.
    #[test]
    fn a_later_epoch_is_counted_round_by_round_where_rounds_restart() {
        // Three rows at round 0, two more at round 1, one more at round 2.
        let mut count = settled(true, &[(1, 0, 3), (1, 1, 2), (1, 2, 1)]);
        assert_eq!(count.settle(&[(2, 0)], 6), None);
        // The next epoch swaps rows: one in at round 0, one out at round 2.
        count.add(2, 0, 1);
        assert_eq!(count.settle(&[(2, 1)], 6), None);
        count.add(2, 2, -1);
        assert_eq!(count.settle(&[(3, 0)], 6), None);
        // One more row at round 1 makes seven by round 1, though the
        // relation ends the epoch with seven only from then on.
        count.add(3, 1, 1);
        assert_eq!(count.settle(&[(3, 2)], 6), Some(7));
    }

    /// Where rounds do not restart, a later epoch counts on from every
    /// change of the epochs before it, whatever their rounds.
    #[test]
    fn a_later_epoch_counts_on_from_the_last_where_rounds_do_not_restart() {
        let mut count = settled(false, &[(1, 0, 1), (1, 5, 2)]);
        assert_eq!(count.settle(&[(2, 0)], 3), None);
        count.add(2, 0, 1);
        assert_eq!(count.settle(&[(2, 1)], 3), Some(4));
    }

    /// Epochs with changes settle in order, the earlier one whole before
    /// any round of the later.
    #[test]
    fn epochs_settle_in_order() {
        let mut count = settled(true, &[(1, 0, 3), (2, 0, -2), (2, 1, 3)]);
        assert_eq!(count.settle(&[(2, 1)], 3), None);
        assert_eq!(count.settle(&[(2, 2)], 3), Some(4));
    }

    /// Closing an epoch tests what no counter was scheduled to test: a
    /// round past the budget is found though no frontier was ever
    /// settled against, once, and an epoch still to come is left alone.
    #[test]
    fn closing_an_epoch_tests_what_is_left_of_it() {
        let limits = Limits::new(&[("Reach", 3), ("Dist", 3)]);
        {
            let mut reach = limits.0.budgets[0].settled.lock().expect("count");
            reach.restarts = true;
            reach.add(1, 0, 2);
            reach.add(2, 0, 2);
            let mut dist = limits.0.budgets[1].settled.lock().expect("count");
            dist.add(2, 0, 9);
        }
        limits.close(0);
        limits.close(1);
        assert_eq!(limits.exceeded(), None);
        limits.close(2);
        assert_eq!(
            limits.exceeded(),
            Some(LimitExceeded {
                relation: "Reach".to_string(),
                rows: 4,
                limit: 3
            })
        );
    }

    /// The last epoch closes too, though no epoch follows it.
    #[test]
    fn the_last_epoch_closes() {
        let limits = Limits::new(&[("Reach", 3)]);
        limits.0.budgets[0]
            .settled
            .lock()
            .expect("count")
            .add(Epoch::MAX, 0, 4);
        limits.close(Epoch::MAX);
        assert_eq!(limits.exceeded().map(|exceeded| exceeded.rows), Some(4));
    }

    /// Runs one dataflow over `workers` workers, each of which counts
    /// `updates[its index]` as relation 0 of `limits`.
    fn count_signed(
        limits: &Limits,
        workers: usize,
        updates: Vec<Vec<(u8, crate::time::OnceLoop, i32)>>,
    ) {
        let limits = limits.clone();
        timely::execute(timely::Config::process(workers), move |worker| {
            let limits = limits.clone();
            let updates = updates[worker.index()].clone();
            worker.dataflow::<crate::time::OnceLoop, _, _>(|scope| {
                let rows = source(scope, "Rows", |capability, info| {
                    let activator = scope.activator_for(info.address);
                    let mut pending = Some((capability, updates));
                    move |output| {
                        // One batch a step, so that changes at one time
                        // reach the counter in several activations.
                        let Some((capability, updates)) = &mut pending else {
                            return;
                        };
                        if updates.is_empty() {
                            pending = None;
                            return;
                        }
                        let mut batch = vec![updates.remove(0)];
                        output.session(capability).give_container(&mut batch);
                        activator.activate();
                    }
                })
                .as_collection();
                let _ = limits.counted(0, rows);
            });
        })
        .expect("the workers run")
        .join()
        .into_iter()
        .for_each(|worker| worker.expect("a worker ends without a panic"));
    }

    /// A relation at its budget that swaps rows stays within it, whatever
    /// order the insertions and retractions reach the counter in, and
    /// whichever worker each reaches: a time is tested only once every
    /// change at it has been counted.
    // Cases: workers, each worker's changes in arrival order.
    #[rstest]
    #[case::insertion_first(1, vec![vec![(1, 0, 1), (2, 0, 1), (3, 0, 1), (1, 0, -1)]])]
    #[case::across_rounds(1, vec![vec![(1, 0, 1), (2, 0, 1), (3, 1, 1), (1, 1, -1)]])]
    #[case::across_workers(2, vec![vec![(1, 0, 1), (2, 0, 1), (3, 0, 1)], vec![(1, 0, -1)]])]
    fn a_swap_stays_within_the_budget_however_it_arrives(
        #[case] workers: usize,
        #[case] updates: Vec<Vec<(u8, u32, i32)>>,
    ) {
        use timely::order::Product;

        let limits = Limits::new(&[("Dist", 2)]);
        let updates = updates
            .into_iter()
            .map(|worker| {
                worker
                    .into_iter()
                    .map(|(row, round, diff)| (row, Product::new((), round), diff))
                    .collect()
            })
            .collect();
        count_signed(&limits, workers, updates);
        assert_eq!(limits.exceeded(), None);
    }

    /// A round that ends holding more than the budget stops the commit,
    /// with that round's rows, though a later round takes rows back.
    #[test]
    fn a_round_holding_too_many_rows_stops_the_commit() {
        use timely::order::Product;

        let limits = Limits::new(&[("Dist", 2)]);
        let updates = vec![vec![
            (1, Product::new((), 0), 1),
            (2, Product::new((), 0), 1),
            (3, Product::new((), 0), 1),
            (1, Product::new((), 1), -1),
        ]];
        count_signed(&limits, 1, updates);
        assert_eq!(
            limits.exceeded(),
            Some(LimitExceeded {
                relation: "Dist".to_string(),
                rows: 3,
                limit: 2
            })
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

        limits.arrive(0, 2);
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
    ) -> Derived<'static> {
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
        #[case] relation: Derived<'static>,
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
            relation: "Reach".to_string(),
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
