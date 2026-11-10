//! Sharing by canonical form within one stratum and with the preludes of
//! the strata before it.
//!
//! Every rule plans on its own, so the stratum's transformations repeat
//! work, their own and the earlier strata's. `merge_equal` makes
//! collections with the same form and shape one collection. `cover_bodies`
//! then takes each set of collections over the same body, largest
//! bodies first, and picks which of them to compute so that every one the
//! rest of the plan needs is computed or a map over a computed one, with
//! the fewest joins. A computed collection left with no join reading it
//! is held as rows there, and a map that would copy its input is dropped,
//! its readers and its head pointed at the input. `drop_unread` and
//! `sort_producers_first` tidy the result.
//!
//! The preludes of earlier strata take part as collections computed
//! already: they may serve this stratum's collections but are never
//! served, and they are not in the stratum's own list, so nothing here
//! drops or reorders them. They hold the same rows for this stratum as for
//! their own: the stratifier places a rule after every rule writing a
//! relation it reads, so a prelude reads only relations that are complete
//! and stay so.

use std::collections::hash_map::Entry;
use std::sync::Arc;

use flowlog_common::collections::HashMap;
use flowlog_common::collections::HashSet;
use flowlog_common::compute_fp;
use tracing::trace;

use crate::planner::ArithmeticArgument;
use crate::planner::CanonicalForm;
use crate::planner::Collection;
use crate::planner::Constraints;
use crate::planner::PlanError;
use crate::planner::StratumPlanner;
use crate::planner::Transformation;
use crate::planner::TransformationFlow;

impl StratumPlanner {
    /// Folds the rules' transformations into one pipeline where equal
    /// work runs once: equal collections are merged, and of the
    /// collections over the same body only as many are computed as the
    /// rest of the plan needs, the others becoming maps over them or
    /// aliases of them. The collections in `preludes` count as computed
    /// already. The inputs in `relation_bindings` follow: when a rule output
    /// is merged or aliased, its relation uses the surviving collection.
    ///
    /// # Errors
    ///
    /// Returns an internal error if the result has a cycle, or if a map
    /// the rule planner built reads a keyed collection. Neither happens:
    /// a map is only ever placed over a computed collection of the same
    /// body, and the rule planner writes a collection only maps read as
    /// rows.
    pub(super) fn dedup_transformations(
        &mut self,
        preludes: &[Transformation],
    ) -> Result<(), PlanError> {
        self.transformations = self
            .rule_planners
            .iter()
            .flat_map(|planner| planner.transformations())
            .cloned()
            .collect();
        self.rename_reshaped(preludes);
        self.merge_equal(preludes);
        self.cover_bodies(preludes)?;
        self.drop_unread();
        self.sort_producers_first()
    }

    /// The transformation at `index` when the preludes are numbered first
    /// and this stratum's own transformations after them.
    fn member<'a>(&'a self, preludes: &'a [Transformation], index: usize) -> &'a Transformation {
        match index.checked_sub(preludes.len()) {
            Some(own) => &self.transformations[own],
            None => &preludes[index],
        }
    }

    // --- Reshaped collections ---

    /// Gives each of this stratum's collections that an earlier stratum
    /// holds in another shape a fingerprint of its own, and points its
    /// readers and the relation it feeds at the new one.
    ///
    /// A fingerprint names how a collection was built, and two strata
    /// build the arrangement of one relation alike. Where the earlier
    /// stratum went on to hold its copy as rows, still under that
    /// fingerprint ([`Transformation::unkeyed`]), this stratum's keyed
    /// copy is another collection of the same name: it cannot merge with
    /// rows, and a map this stratum then places over the earlier rows
    /// would name both. The earlier one is computed already and keeps the
    /// name. Every stratum derives the same new fingerprint, so the keyed
    /// copies of later strata still merge with each other.
    fn rename_reshaped(&mut self, preludes: &[Transformation]) {
        let mut shapes: HashMap<u64, HashSet<bool>> = HashMap::default();
        for tx in preludes {
            shapes
                .entry(tx.output().fingerprint())
                .or_default()
                .insert(tx.need_arrange());
        }
        for index in 0..self.transformations.len() {
            let from = self.transformations[index].output().fingerprint();
            let arranged = self.transformations[index].need_arrange();
            // A renamed collection may meet an earlier stratum's renamed
            // one, itself held as rows since: it is renamed again.
            let mut to = from;
            while shapes
                .get(&to)
                .is_some_and(|held| !held.contains(&arranged))
            {
                to = compute_fp((to, "reshaped"));
            }
            if to == from {
                continue;
            }
            let renamed = Arc::new(self.transformations[index].output().renamed(to));
            trace!(
                "[dedup] {} is held in another shape already: renamed",
                self.transformations[index].output()
            );
            self.transformations[index].set_output(Arc::clone(&renamed));
            for tx in &mut self.transformations {
                tx.swap_input(from, &renamed);
            }
            for binding in self.relation_bindings.values_mut() {
                for input in &mut binding.inputs {
                    if *input == from {
                        *input = to;
                    }
                }
            }
        }
    }

    // --- Equal collections ---

    /// Makes every collection with the same form and shape as an earlier
    /// one that earlier collection: its producer goes, its readers read
    /// the earlier one through their unchanged flows, and a relation it
    /// fed unions the earlier one instead. Shape counts because a join
    /// reads only arranged input and a map only one shape. The preludes
    /// come first, so they only ever stand for others. Mutability needs no
    /// place in the key: equal forms have equal mutability (see
    /// `docs/design/mutability.md`, "Sharing collections by canonical
    /// form").
    fn merge_equal(&mut self, preludes: &[Transformation]) {
        let mut first: HashMap<(&CanonicalForm, bool), &Arc<Collection>> = HashMap::default();
        for tx in preludes {
            first
                .entry((tx.output().canonical(), tx.need_arrange()))
                .or_insert_with(|| tx.output());
        }
        let mut merges: Vec<(usize, Arc<Collection>)> = Vec::new();
        for (index, tx) in self.transformations.iter().enumerate() {
            match first.entry((tx.output().canonical(), tx.need_arrange())) {
                Entry::Occupied(earlier) => merges.push((index, Arc::clone(earlier.get()))),
                Entry::Vacant(slot) => {
                    slot.insert(tx.output());
                }
            }
        }
        // The transformations reading each fingerprint. A stratum merges
        // a collection for most of its rules, and each merge moves only
        // the readers of the one it drops: finding them by a pass over
        // every transformation made the merges quadratic in the stratum.
        let mut readers: HashMap<u64, Vec<usize>> = HashMap::default();
        for (reader, tx) in self.transformations.iter().enumerate() {
            for input in tx.input_fingerprints() {
                readers.entry(input).or_default().push(reader);
            }
        }
        for (later, earlier) in &merges {
            let from = self.transformations[*later].output().fingerprint();
            trace!(
                "[dedup] {} is {}",
                self.transformations[*later].output(),
                earlier
            );
            // The moved readers read `earlier` from here on, which a later
            // merge may drop in turn.
            let moved = readers.remove(&from).unwrap_or_default();
            for &reader in &moved {
                self.transformations[reader].swap_input(from, earlier);
            }
            readers
                .entry(earlier.fingerprint())
                .or_default()
                .extend(moved);
            self.rebind(from, earlier);
        }
        let merged: HashSet<usize> = merges.iter().map(|&(later, _)| later).collect();
        let mut index = 0;
        self.transformations.retain(|_| {
            let keep = !merged.contains(&index);
            index += 1;
            keep
        });
    }

    /// Makes `earlier` stand for `later`'s output: every reader of it
    /// reads `earlier` through its unchanged flow, and a relation it fed
    /// unions `earlier` once instead. The two have the same columns in the
    /// same positions, so the flows keep meaning what they did.
    fn alias(&mut self, later: usize, earlier: &Arc<Collection>) {
        let from = self.transformations[later].output().fingerprint();
        trace!(
            "[dedup] {} is {}",
            self.transformations[later].output(),
            earlier
        );
        for tx in &mut self.transformations {
            tx.swap_input(from, earlier);
        }
        self.rebind(from, earlier);
    }

    /// Makes every relation that unions the collection `from` union
    /// `earlier` once instead.
    fn rebind(&mut self, from: u64, earlier: &Arc<Collection>) {
        for binding in self.relation_bindings.values_mut() {
            if binding.inputs.contains(&from) {
                binding.inputs.retain(|fp| *fp != from);
                if !binding.inputs.contains(&earlier.fingerprint()) {
                    binding.inputs.push(earlier.fingerprint());
                }
            }
        }
    }

    // --- Covered collections ---

    /// Decides, for each set of collections over the same body, which are
    /// computed and which are maps over, or aliases of, a computed one that
    /// holds every row they do. Sets are taken largest body first, so what
    /// a set must provide to the rest of the plan is settled before the set
    /// is decided: a collection is needed when a relation unions it or a
    /// transformation outside its set reads it, and a collection nothing
    /// needs is left for `drop_unread`, its inputs losing a reader at once.
    /// A prelude is computed already and takes part only as a server.
    /// Collections with the same body have the same mutability, so a server
    /// never changes what a reader receives (see
    /// `docs/design/mutability.md`).
    ///
    /// A keyed output is the shape a join or an aggregate reads. A server
    /// whose joins and aggregates are all served here is read by maps
    /// alone afterwards, so it is held as rows before the maps over it are
    /// built, and a served member whose form then equals its server's is
    /// aliased to it rather than mapped.
    ///
    /// # Errors
    ///
    /// Returns an internal error if a map this pass did not build reads a
    /// keyed collection. The rule planner produces none: it writes a
    /// collection only maps read as rows.
    fn cover_bodies(&mut self, preludes: &[Transformation]) -> Result<(), PlanError> {
        let rule_outputs: HashSet<u64> = self
            .relation_bindings
            .values()
            .flat_map(|binding| binding.inputs())
            .copied()
            .collect();
        // Readers by input fingerprint, as indices into this stratum's own
        // transformations; a prelude reads nothing of this stratum.
        let mut readers: HashMap<u64, Vec<usize>> = HashMap::default();
        for (reader, tx) in self.transformations.iter().enumerate() {
            for input in tx.input_fingerprints() {
                readers.entry(input).or_default().push(reader);
            }
        }
        let own = |member: usize| member.checked_sub(preludes.len());
        let mut aliased: HashSet<usize> = HashSet::default();
        for group in self.body_groups(preludes) {
            let members: HashSet<usize> = group.iter().filter_map(|&member| own(member)).collect();
            let needed: Vec<bool> = group
                .iter()
                .map(|&member| {
                    own(member).is_some_and(|index| {
                        let output = self.transformations[index].output().fingerprint();
                        rule_outputs.contains(&output)
                            || readers.get(&output).is_some_and(|who| {
                                who.iter().any(|reader| !members.contains(reader))
                            })
                    })
                })
                .collect();
            let cover = self.cover(preludes, &group, &needed)?;

            // A served member no longer reads its inputs: it becomes a map
            // over its server, or an alias of it.
            for &member in &group {
                let Some(index) = own(member) else {
                    continue;
                };
                if cover.computed.contains(&member) {
                    continue;
                }
                for input in self.transformations[index].input_fingerprints() {
                    if let Some(who) = readers.get_mut(&input) {
                        who.retain(|reader| *reader != index);
                    }
                }
            }

            // A server no join or aggregate reads any more is held as rows
            // before the maps over it are built, so their flows read rows.
            for &member in &cover.computed {
                let Some(index) = own(member) else {
                    continue;
                };
                let tx = &self.transformations[index];
                if !tx.need_arrange() || !cover.served.values().any(|&server| server == member) {
                    continue;
                }
                let remaining = readers
                    .get(&tx.output().fingerprint())
                    .map_or(&[][..], Vec::as_slice);
                if remaining
                    .iter()
                    .any(|&reader| !self.transformations[reader].is_map())
                {
                    continue;
                }
                if let Some(&reader) = remaining.first() {
                    return Err(PlanError::internal(format!(
                        "dedup: map {} reads keyed {}, which only a join, an aggregate, or a \
                         map built here may read",
                        self.transformations[reader].output(),
                        tx.output()
                    )));
                }
                trace!(
                    "[dedup] {} is rows: no join or aggregate reads it",
                    tx.output()
                );
                self.transformations[index] = tx.unkeyed();
            }

            // A served member is a map over its server, or goes when its
            // form equals the server's by now: `alias` points its readers
            // and its head at the server, and the retain below drops it.
            for (position, &member) in group.iter().enumerate() {
                let Some(index) = own(member) else {
                    continue;
                };
                let Some(&server) = cover.served.get(&position) else {
                    continue;
                };
                let (server_output, map) = {
                    let server = self.member(preludes, server);
                    let served = &self.transformations[index];
                    let equal = server.output().canonical() == served.output().canonical()
                        && server.need_arrange() == served.need_arrange();
                    let map = if equal {
                        None
                    } else {
                        let (key, value) = served
                            .output()
                            .canonical()
                            .flow_over(server.output().canonical())
                            .ok_or_else(|| {
                                PlanError::internal(format!(
                                    "dedup: {} has no flow over {}, which the cover chose to \
                                     serve it",
                                    served.output(),
                                    server.output()
                                ))
                            })?;
                        trace!(
                            "[dedup] {} is a map over {}",
                            served.output(),
                            server.output()
                        );
                        Some(Self::map_over(server, served, key, value))
                    };
                    (Arc::clone(server.output()), map)
                };
                match map {
                    Some(map) => {
                        readers
                            .entry(server_output.fingerprint())
                            .or_default()
                            .push(index);
                        self.transformations[index] = map;
                    }
                    None => {
                        self.alias(index, &server_output);
                        aliased.insert(index);
                    }
                }
            }
        }
        let mut index = 0;
        self.transformations.retain(|_| {
            let keep = !aliased.contains(&index);
            index += 1;
            keep
        });
        Ok(())
    }

    /// The transformations grouped by the body of their output, numbered
    /// as [`Self::member`] does and each group in that order, keeping the
    /// groups that hold at least one of this stratum's own; the groups by
    /// body rank from the most constrained down. Bodies depend only on
    /// forms, which sharing never changes.
    fn body_groups(&self, preludes: &[Transformation]) -> Vec<Vec<usize>> {
        let count = preludes.len() + self.transformations.len();
        let mut by_hash: HashMap<u64, Vec<Vec<usize>>> = HashMap::default();
        for index in 0..count {
            let form = self.member(preludes, index).output().canonical();
            let bucket = by_hash.entry(form.body_hash()).or_default();
            match bucket
                .iter_mut()
                .find(|group| form.same_body(self.member(preludes, group[0]).output().canonical()))
            {
                Some(group) => group.push(index),
                None => bucket.push(vec![index]),
            }
        }
        let mut groups: Vec<Vec<usize>> = by_hash
            .into_values()
            .flatten()
            .filter(|group| group.last().is_some_and(|&member| member >= preludes.len()))
            .collect();
        groups.sort_by_key(|group| {
            let (relations, filters) = self
                .member(preludes, group[0])
                .output()
                .canonical()
                .body_rank();
            (
                std::cmp::Reverse(relations),
                std::cmp::Reverse(filters),
                group[0],
            )
        });
        groups
    }

    /// The cheapest way to provide the needed members of one body group:
    /// which members to compute and, for each needed member left out, the
    /// computed member serving it. A computed member keeps the members it
    /// reads computed, no member is served by one that is computed from it,
    /// however far up, and a prelude is computed in every choice: it is
    /// paid for already, so it weighs the same in each and never decides
    /// between them. Cost is joins computed, then maps (computed maps and
    /// served members alike), then members served rather than kept, then
    /// the width of the servers read, then the earliest members; exact up
    /// to [`EXACT_COVER_LIMIT`] members of this stratum in the group,
    /// greedy beyond.
    ///
    /// # Errors
    ///
    /// Returns an internal error if no choice is valid or the chosen one
    /// leaves a needed member without a server. Neither happens: computing
    /// every member is valid, and a valid choice serves every needed
    /// member.
    fn cover(
        &self,
        preludes: &[Transformation],
        group: &[usize],
        needed: &[bool],
    ) -> Result<Cover, PlanError> {
        let n = group.len();
        let tx = |member: usize| self.member(preludes, group[member]);
        let fixed: Vec<bool> = group.iter().map(|&index| index < preludes.len()).collect();
        let covers: Vec<Vec<bool>> = (0..n)
            .map(|served| {
                (0..n)
                    .map(|server| {
                        served != server
                            && !fixed[served]
                            && tx(served)
                                .output()
                                .canonical()
                                .flow_over(tx(server).output().canonical())
                                .is_some()
                    })
                    .collect()
            })
            .collect();
        let inputs: Vec<Vec<usize>> = (0..n)
            .map(|member| {
                let read = tx(member).input_fingerprints();
                (0..n)
                    .filter(|&input| read.contains(&tx(input).output().fingerprint()))
                    .collect()
            })
            .collect();
        let width = |member: usize| {
            let (keys, values) = tx(member).output().arity();
            keys + values
        };
        let server_for = |member: usize, computed: &[bool]| {
            (0..n)
                .filter(|&server| computed[server] && covers[member][server])
                .min_by_key(|&server| (width(server), server))
        };
        // A member of the group can read another through transformations
        // of other bodies: a join that reads one relation twice has the
        // body of the join before it when the second read adds nothing.
        // Serving the earlier member from the later would then feed the
        // later its own rows.
        let reads = self.reads_within(preludes, group);
        let acyclic = |computed: &[bool]| {
            let edges: Vec<Vec<usize>> = (0..n)
                .map(|member| {
                    if computed[member] {
                        reads[member].clone()
                    } else {
                        server_for(member, computed).into_iter().collect()
                    }
                })
                .collect();
            is_acyclic(&edges)
        };
        let valid = |computed: &[bool]| {
            (0..n).all(|member| {
                if computed[member] {
                    inputs[member].iter().all(|&input| computed[input])
                } else {
                    !fixed[member] && (!needed[member] || server_for(member, computed).is_some())
                }
            }) && acyclic(computed)
        };
        let cost = |computed: &[bool]| {
            let chosen: Vec<usize> = (0..n).filter(|&member| computed[member]).collect();
            let joins = chosen
                .iter()
                .filter(|&&member| !tx(member).is_unary())
                .count();
            let served: Vec<usize> = (0..n)
                .filter(|&member| !computed[member] && needed[member])
                .collect();
            let read: usize = served
                .iter()
                .filter_map(|&member| server_for(member, computed))
                .map(width)
                .sum();
            (
                joins,
                chosen.len() - joins + served.len(),
                served.len(),
                read,
                chosen,
            )
        };

        // Only the members of this stratum are choices; the search is over
        // their subsets, with the fixed members computed in every one.
        let free: Vec<usize> = (0..n).filter(|&member| !fixed[member]).collect();
        let computed = if free.len() <= EXACT_COVER_LIMIT {
            (0..1u32 << free.len())
                .map(|mask| {
                    let mut computed = fixed.clone();
                    for (bit, &member) in free.iter().enumerate() {
                        computed[member] = mask & (1 << bit) != 0;
                    }
                    computed
                })
                .filter(|computed| valid(computed))
                .min_by_key(|computed| cost(computed))
                .ok_or_else(|| {
                    PlanError::internal(
                        "dedup: no valid cover, though computing every member is one",
                    )
                })?
        } else {
            // The greedy choice keeps only what a member reads directly
            // computed; where that leaves a member served by its own
            // reader, it is made again keeping everything a member reads.
            let computed = greedy_cover(&covers, &inputs, needed, &fixed)?;
            if acyclic(&computed) {
                computed
            } else {
                greedy_cover(&covers, &reads, needed, &fixed)?
            }
        };
        let served = (0..n)
            .filter(|&member| !computed[member] && needed[member])
            .map(|member| {
                let server = server_for(member, &computed).ok_or_else(|| {
                    PlanError::internal(format!(
                        "dedup: {} is needed but the cover computes neither it nor a server \
                         for it",
                        tx(member).output()
                    ))
                })?;
                Ok((member, group[server]))
            })
            .collect::<Result<_, PlanError>>()?;
        Ok(Cover {
            computed: (0..n)
                .filter(|&member| computed[member])
                .map(|member| group[member])
                .collect(),
            served,
        })
    }

    /// For each member of `group`, by position, the positions of the
    /// members it is computed from: those whose output it reads, directly
    /// or through any other transformations of the stratum. A group of one
    /// has nothing to decide, and is not searched.
    fn reads_within(&self, preludes: &[Transformation], group: &[usize]) -> Vec<Vec<usize>> {
        if group.len() < 2 {
            return vec![Vec::new(); group.len()];
        }
        let producers: HashMap<u64, usize> = self
            .transformations
            .iter()
            .enumerate()
            .map(|(index, tx)| (tx.output().fingerprint(), index))
            .collect();
        let positions: HashMap<u64, usize> = group
            .iter()
            .enumerate()
            .map(|(position, &member)| {
                (
                    self.member(preludes, member).output().fingerprint(),
                    position,
                )
            })
            .collect();
        group
            .iter()
            .map(|&member| {
                let mut seen: HashSet<u64> = HashSet::default();
                let mut pending = self.member(preludes, member).input_fingerprints();
                let mut read = Vec::new();
                while let Some(input) = pending.pop() {
                    if !seen.insert(input) {
                        continue;
                    }
                    if let Some(&position) = positions.get(&input) {
                        read.push(position);
                    }
                    // A prelude's inputs are produced before this stratum,
                    // where no member of it is.
                    if let Some(&producer) = producers.get(&input) {
                        pending.extend(self.transformations[producer].input_fingerprints());
                    }
                }
                read.sort_unstable();
                read
            })
            .collect()
    }

    /// The map that produces `served`'s output collection from `server`'s,
    /// with `key` and `value` read from `server`'s positions. Its variant
    /// follows whether each side is rows or arranged pairs, so the output
    /// keeps the shape its readers expect.
    fn map_over(
        server: &Transformation,
        served: &Transformation,
        key: Vec<ArithmeticArgument>,
        value: Vec<ArithmeticArgument>,
    ) -> Transformation {
        let input = Arc::clone(server.output());
        let output = Arc::clone(served.output());
        let flow = TransformationFlow::KVToKV {
            key: Arc::new(key),
            value: Arc::new(value),
            constraints: Constraints::new(Vec::new(), Vec::new()),
            compares: Vec::new(),
        };
        match (server.need_arrange(), served.need_arrange()) {
            (false, false) => Transformation::RowToRow {
                input,
                output,
                flow,
            },
            (false, true) => Transformation::RowToKv {
                input,
                output,
                flow,
            },
            (true, false) => Transformation::KvToRow {
                input,
                output,
                flow,
            },
            (true, true) => Transformation::KvToKv {
                input,
                output,
                flow,
            },
        }
    }

    // --- Cleanup ---

    /// Removes every transformation whose output no transformation reads
    /// and that no relation unions, repeating until none is left: a
    /// replaced join's private inputs fall in the second round.
    fn drop_unread(&mut self) {
        let rule_outputs: HashSet<u64> = self
            .relation_bindings
            .values()
            .flat_map(|binding| binding.inputs())
            .copied()
            .collect();
        loop {
            let read: HashSet<u64> = self
                .transformations
                .iter()
                .flat_map(Transformation::input_fingerprints)
                .collect();
            let before = self.transformations.len();
            self.transformations.retain(|tx| {
                let output = tx.output().fingerprint();
                rule_outputs.contains(&output) || read.contains(&output)
            });
            if self.transformations.len() == before {
                return;
            }
        }
    }

    /// Reorders the transformations so that every input is produced before
    /// it is read, keeping the current relative order otherwise. An input
    /// no transformation here produces is available from the start.
    ///
    /// # Errors
    ///
    /// Returns an internal error if the transformations form a cycle.
    fn sort_producers_first(&mut self) -> Result<(), PlanError> {
        let produced_here: HashSet<u64> = self
            .transformations
            .iter()
            .map(|tx| tx.output().fingerprint())
            .collect();
        let count = self.transformations.len();
        let mut produced = HashSet::default();
        let mut placed = vec![false; count];
        let mut order = Vec::with_capacity(count);
        while order.len() < count {
            let next = (0..count)
                .find(|&index| {
                    !placed[index]
                        && self.transformations[index]
                            .input_fingerprints()
                            .iter()
                            .all(|fp| !produced_here.contains(fp) || produced.contains(fp))
                })
                .ok_or_else(|| {
                    let unplaced: Vec<String> = (0..count)
                        .filter(|&index| !placed[index])
                        .map(|index| self.transformations[index].output().to_string())
                        .collect();
                    PlanError::internal(format!(
                        "dedup: transformations form a cycle: {}",
                        unplaced.join(", ")
                    ))
                })?;
            placed[next] = true;
            produced.insert(self.transformations[next].output().fingerprint());
            order.push(next);
        }
        let sorted = order
            .iter()
            .map(|&index| self.transformations[index].clone())
            .collect();
        self.transformations = sorted;
        Ok(())
    }
}

/// Up to this many members of this stratum in a body group, the group is
/// covered by trying every subset of them; beyond it [`greedy_cover`]
/// runs. Preludes do not count, since they are computed in every
/// subset. Picked so the exact search stays under a few thousand subsets
/// per group; DOOP's largest group has ten members.
const EXACT_COVER_LIMIT: usize = 12;

/// One body group's decision: the transformations to keep computing, and
/// for each member served instead, keyed by its position in the group,
/// the index of the transformation serving it.
struct Cover {
    computed: HashSet<usize>,
    served: HashMap<usize, usize>,
}

/// Whether the graph with an edge from each node to each of `edges[node]`
/// has no cycle.
fn is_acyclic(edges: &[Vec<usize>]) -> bool {
    // Nodes leave as their edges all lead to nodes that left already; a
    // cycle's nodes never do.
    let mut left = vec![false; edges.len()];
    loop {
        let leaving: Vec<usize> = (0..edges.len())
            .filter(|&node| !left[node] && edges[node].iter().all(|&next| left[next]))
            .collect();
        if leaving.is_empty() {
            return left.iter().all(|&left| left);
        }
        for node in leaving {
            left[node] = true;
        }
    }
}

/// A valid choice of computed members for a group too large to search:
/// every fixed member, then every needed member nothing covers, then
/// repeatedly the member covering the most needed members still without a
/// computed server, each closed over the members it reads.
/// `covers[served][server]` says a map over `server` can produce `served`;
/// `inputs[member]` lists the members `member` reads.
///
/// # Errors
///
/// Returns an internal error if a needed member is left uncovered with
/// nothing to compute for it, which cannot happen: the member itself is
/// not computed yet, and computing it covers it.
fn greedy_cover(
    covers: &[Vec<bool>],
    inputs: &[Vec<usize>],
    needed: &[bool],
    fixed: &[bool],
) -> Result<Vec<bool>, PlanError> {
    let n = needed.len();
    let mut computed = vec![false; n];
    let close = |computed: &mut Vec<bool>, member: usize| {
        let mut pending = vec![member];
        while let Some(member) = pending.pop() {
            if !computed[member] {
                computed[member] = true;
                pending.extend(inputs[member].iter().copied());
            }
        }
    };
    for member in (0..n).filter(|&member| fixed[member]) {
        close(&mut computed, member);
    }
    for member in (0..n).filter(|&member| needed[member]) {
        if !covers[member].iter().any(|&covered| covered) {
            close(&mut computed, member);
        }
    }
    loop {
        let uncovered: Vec<usize> = (0..n)
            .filter(|&member| {
                needed[member]
                    && !computed[member]
                    && !(0..n).any(|server| computed[server] && covers[member][server])
            })
            .collect();
        if uncovered.is_empty() {
            return Ok(computed);
        }
        let best = (0..n)
            .filter(|&server| !computed[server])
            .max_by_key(|&server| {
                let covered = uncovered.iter().filter(|&&m| covers[m][server]).count();
                (covered, std::cmp::Reverse(server))
            })
            .ok_or_else(|| {
                PlanError::internal(
                    "dedup: a needed member is uncovered with nothing left to compute",
                )
            })?;
        close(&mut computed, best);
    }
}

#[cfg(test)]
mod tests {
    use flowlog_common::collections::HashMap;
    use flowlog_common::collections::HashSet;
    use flowlog_common::compute_fp;

    use crate::planner::ArithmeticArgument;
    use crate::planner::FactorArgument;
    use crate::planner::StratumPlanner;
    use crate::planner::Transformation;
    use crate::planner::TransformationArgument;
    use crate::test_harness::program_planner;

    const WIDE_NARROW: &str = "\
        .decl R(k: int32, a: int32)\n\
        .decl S(k: int32, b: int32, c: int32)\n\
        .decl Wide(a: int32, b: int32, c: int32)\n\
        .decl Narrow(a: int32, b: int32)\n\
        .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
        .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
        .output Wide\n\
        .output Narrow\n\
        Wide(a, b, c) :- R(k, a), S(k, b, c).\n\
        Narrow(a, b) :- R(k, a), S(k, b, _).\n";

    /// A plain read of slot `index` on the key (`true`) or value side of a
    /// map's input.
    fn slot(is_key: bool, index: usize) -> ArithmeticArgument {
        ArithmeticArgument {
            init: FactorArgument::Var(TransformationArgument::KV((is_key, index))),
            rest: vec![],
        }
    }

    /// Returns `true` if every input of a stratum's transformation is
    /// produced earlier in the list or read directly from a relation.
    fn producers_precede_readers(stratum: &StratumPlanner) -> bool {
        let produced_here: HashSet<u64> = stratum
            .non_recursive_transformations()
            .iter()
            .map(|tx| tx.output().fingerprint())
            .collect();
        let mut produced = HashSet::default();
        stratum.non_recursive_transformations().iter().all(|tx| {
            let ready = tx
                .input_fingerprints()
                .iter()
                .all(|fp| !produced_here.contains(fp) || produced.contains(fp));
            produced.insert(tx.output().fingerprint());
            ready
        })
    }

    /// Narrow's join reads the same rows as Wide's and needs two of its
    /// three columns, so it becomes a map over Wide's head. The join and
    /// the arrangement of `S` that only it read are gone, and the map
    /// reads Wide's first two value columns.
    #[test]
    fn a_join_covered_by_a_wider_join_becomes_a_map_over_it() {
        let pp = program_planner(WIDE_NARROW);
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let wide_head = stratum.relation_bindings()[&compute_fp("wide")].inputs()[0];
        let narrow_head = stratum.relation_bindings()[&compute_fp("narrow")].inputs()[0];

        let binary: Vec<_> = txs.iter().filter(|tx| !tx.is_unary()).collect();
        assert_eq!(binary.len(), 1);
        assert_eq!(binary[0].output().fingerprint(), wide_head);

        let narrow = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == narrow_head)
            .expect("Narrow's head is still produced");
        assert!(narrow.is_unary());
        assert_eq!(narrow.unary_input().fingerprint(), wide_head);
        assert_eq!(
            **narrow.flow().value(),
            vec![slot(false, 0), slot(false, 1)]
        );

        let s_arrangements = txs
            .iter()
            .filter(|tx| tx.is_unary() && tx.unary_input().fingerprint() == compute_fp("s"))
            .count();
        assert_eq!(s_arrangements, 1);
        assert!(producers_precede_readers(stratum));
    }

    /// The narrow rule comes first here, so its server sits later in the
    /// list. The narrow join is still the one replaced, its private
    /// arrangement of `S` still goes, and the sort moves the wide join
    /// ahead of the map that reads it.
    #[test]
    fn a_later_wider_join_serves_an_earlier_narrow_one() {
        let pp = program_planner(
            "\
            .decl R(k: int32, a: int32)\n\
            .decl S(k: int32, b: int32, c: int32)\n\
            .decl Narrow(a: int32, b: int32)\n\
            .decl Wide(a: int32, b: int32, c: int32)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .output Narrow\n\
            .output Wide\n\
            Narrow(a, b) :- R(k, a), S(k, b, _).\n\
            Wide(a, b, c) :- R(k, a), S(k, b, c).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let wide_head = stratum.relation_bindings()[&compute_fp("wide")].inputs()[0];
        let narrow_head = stratum.relation_bindings()[&compute_fp("narrow")].inputs()[0];

        let binary: Vec<_> = txs.iter().filter(|tx| !tx.is_unary()).collect();
        assert_eq!(binary.len(), 1);
        assert_eq!(binary[0].output().fingerprint(), wide_head);
        let position = |fp| txs.iter().position(|tx| tx.output().fingerprint() == fp);
        assert!(position(wide_head) < position(narrow_head));
        let s_arrangements = txs
            .iter()
            .filter(|tx| tx.is_unary() && tx.unary_input().fingerprint() == compute_fp("s"))
            .count();
        assert_eq!(s_arrangements, 1);
        assert!(producers_precede_readers(stratum));
    }

    /// `P` and `Q` join the same two relations with the body written in
    /// either order. Their joins have different fingerprints, since the
    /// plan puts a different relation on the left, but equal forms, so
    /// `Q`'s join is dropped, its head is `P`'s head, and no map is added.
    #[test]
    fn a_commuted_join_is_the_same_collection() {
        let pp = program_planner(
            "\
            .decl E(x: int32, y: int32)\n\
            .decl F(x: int32, y: int32)\n\
            .decl P(x: int32, z: int32)\n\
            .decl Q(x: int32, z: int32)\n\
            .input E(IO=\"file\", filename=\"E.csv\", delimiter=\",\")\n\
            .input F(IO=\"file\", filename=\"F.csv\", delimiter=\",\")\n\
            .output P\n\
            .output Q\n\
            P(x, z) :- E(x, y), F(y, z).\n\
            Q(x, z) :- F(y, z), E(x, y).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();

        assert_eq!(
            stratum.relation_bindings()[&compute_fp("q")].inputs(),
            stratum.relation_bindings()[&compute_fp("p")].inputs()
        );
        assert_eq!(txs.iter().filter(|tx| !tx.is_unary()).count(), 1);
        // Two arrangements and one join: nothing of Q's own plan remains.
        assert_eq!(txs.len(), 3);
        assert!(producers_precede_readers(stratum));
    }

    /// Two rules with identical pipelines end in one head that both
    /// relations union, as fingerprint dedup used to arrange.
    #[test]
    fn identical_rules_share_one_head() {
        let pp = program_planner(
            "\
            .decl R(x: int32, y: int32)\n\
            .decl S(y: int32, z: int32)\n\
            .decl Out(x: int32, z: int32)\n\
            .decl Again(x: int32, z: int32)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .output Out\n\
            .output Again\n\
            Out(x, z) :- R(x, y), S(y, z).\n\
            Again(x, z) :- R(x, y), S(y, z).\n",
        );
        let stratum = &pp.strata()[0];

        assert_eq!(
            stratum.relation_bindings()[&compute_fp("again")].inputs(),
            stratum.relation_bindings()[&compute_fp("out")].inputs()
        );
        assert_eq!(stratum.non_recursive_transformations().len(), 3);
    }

    /// A lattice relation's rule plans as a plain rule: the merge belongs
    /// to the relation, applied once over its heads by codegen, so the
    /// rows the rule derives are shared like any other. Deg's head is the
    /// very join Pair's head is.
    #[test]
    fn a_lattice_relations_rule_plans_as_a_plain_rule() {
        let pp = program_planner(
            "\
            .decl Edge(x: int32, y: int32)\n\
            .decl Node(x: int32)\n\
            .decl Deg(x: int32, n: min<int32>)\n\
            .decl Pair(x: int32, y: int32)\n\
            .input Edge(IO=\"file\", filename=\"Edge.csv\", delimiter=\",\")\n\
            .input Node(IO=\"file\", filename=\"Node.csv\", delimiter=\",\")\n\
            .output Deg\n\
            .output Pair\n\
            Deg(x, y) :- Edge(x, y), Node(x).\n\
            Pair(x, y) :- Edge(x, y), Node(x).\n",
        );
        let stratum = &pp.strata()[0];
        let [deg_head] = stratum.relation_bindings()[&compute_fp("deg")].inputs()[..] else {
            panic!("Deg has one head");
        };
        let [pair_head] = stratum.relation_bindings()[&compute_fp("pair")].inputs()[..] else {
            panic!("Pair has one head");
        };
        assert_eq!(deg_head, pair_head);
        let txs = stratum.non_recursive_transformations();
        assert_eq!(txs.iter().filter(|tx| !tx.is_unary()).count(), 1);
        assert!(producers_precede_readers(stratum));
    }

    /// A recursive lattice relation plans as plain recursion: the base
    /// rule's stratum comes first, and the recursive rule's stratum holds
    /// one head and one join in its loop. The merge is codegen's.
    #[test]
    fn a_recursive_lattice_relation_plans_as_plain_recursion() {
        let pp = program_planner(
            "\
            .decl Source(n: int32)\n\
            .decl Edge(x: int32, y: int32, w: int32)\n\
            .decl Dist(n: int32, d: min<int32>)\n\
            .input Source(IO=\"file\", filename=\"Source.csv\", delimiter=\",\")\n\
            .input Edge(IO=\"file\", filename=\"Edge.csv\", delimiter=\",\")\n\
            .output Dist\n\
            Dist(s, 0) :- Source(s).\n\
            Dist(y, d + w) :- Dist(x, d), Edge(x, y, w).\n",
        );
        let stratum = pp
            .strata()
            .iter()
            .find(|stratum| stratum.is_recursive())
            .expect("the recursive rule's stratum");
        assert_eq!(
            stratum.relation_bindings()[&compute_fp("dist")]
                .inputs()
                .len(),
            1
        );
        assert_eq!(
            stratum
                .recursive_transformations()
                .iter()
                .filter(|tx| !tx.is_unary())
                .count(),
            1
        );
    }

    /// Both rules output the same computed string over the same join, and
    /// Label also carries a column the string is built from. Full has no
    /// plain column that spells the string, but Label outputs that very
    /// expression, so Full reads it from Label's first value position and
    /// the second join is gone.
    #[test]
    fn a_computed_output_is_read_from_the_server_that_outputs_it() {
        let pp = program_planner(
            "\
            .decl R(k: int32, a: string)\n\
            .decl S(k: int32, b: string)\n\
            .decl Label(l: string, a: string)\n\
            .decl Full(l: string)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .output Label\n\
            .output Full\n\
            Label(cat(a, b), a) :- R(k, a), S(k, b).\n\
            Full(cat(a, b)) :- R(k, a), S(k, b).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let label_head = stratum.relation_bindings()[&compute_fp("label")].inputs()[0];
        let full_head = stratum.relation_bindings()[&compute_fp("full")].inputs()[0];

        assert_eq!(txs.iter().filter(|tx| !tx.is_unary()).count(), 1);
        let full = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == full_head)
            .expect("Full's head is still produced");
        assert!(full.is_unary());
        assert_eq!(full.unary_input().fingerprint(), label_head);
        assert_eq!(**full.flow().value(), vec![slot(false, 0)]);
        assert!(producers_precede_readers(stratum));
    }

    /// Copy's head and the product's arrangement of `A` compute the same
    /// rows, but one is rows and the other is arranged under an empty key.
    /// Neither may stand for the other: the join must still read an
    /// arranged input, so both stay.
    #[test]
    fn a_row_head_does_not_stand_for_an_arrangement_with_an_empty_key() {
        let pp = program_planner(
            "\
            .decl A(x: int32)\n\
            .decl B(y: int32)\n\
            .decl Copy(x: int32)\n\
            .decl Product(x: int32, y: int32)\n\
            .input A(IO=\"file\", filename=\"A.csv\", delimiter=\",\")\n\
            .input B(IO=\"file\", filename=\"B.csv\", delimiter=\",\")\n\
            .output Copy\n\
            .output Product\n\
            Copy(x) :- A(x).\n\
            Product(x, y) :- A(x), B(y).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let copy_head = stratum.relation_bindings()[&compute_fp("copy")].inputs()[0];

        let [product] = txs.iter().filter(|tx| !tx.is_unary()).collect::<Vec<_>>()[..] else {
            panic!("the product is the only join");
        };
        let (left, right) = product.binary_input();
        for input in [left, right] {
            let producer = txs
                .iter()
                .find(|tx| tx.output().fingerprint() == input.fingerprint())
                .expect("a join input is produced in the stratum");
            assert!(producer.need_arrange());
            assert_ne!(input.fingerprint(), copy_head);
        }
        let copy = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == copy_head)
            .expect("Copy's head is still produced");
        assert!(!copy.need_arrange());
        assert_eq!(txs.len(), 4);
    }

    /// Both's join of `R` and `S` is arranged under `k` alone, with no
    /// value, to meet `T`. Same's head holds the same rows, so it becomes
    /// a map over that key-only arrangement and reads `k` from the key.
    #[test]
    fn a_row_head_is_served_by_a_key_only_arrangement() {
        let pp = program_planner(
            "\
            .decl R(k: int32)\n\
            .decl S(k: int32)\n\
            .decl T(k: int32, x: int32)\n\
            .decl Both(k: int32, x: int32)\n\
            .decl Same(k: int32)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .input T(IO=\"file\", filename=\"T.csv\", delimiter=\",\")\n\
            .output Both\n\
            .output Same\n\
            Both(k, x) :- R(k), S(k), T(k, x).\n\
            Same(k) :- R(k), S(k).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let same_head = stratum.relation_bindings()[&compute_fp("same")].inputs()[0];

        assert_eq!(txs.iter().filter(|tx| !tx.is_unary()).count(), 2);
        let same = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == same_head)
            .expect("Same's head is still produced");
        assert!(same.is_unary());
        let server = same.unary_input();
        assert!(server.is_k_only());
        assert_eq!(server.arity(), (1, 0));
        let producer = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == server.fingerprint())
            .expect("the server is produced in the stratum");
        assert!(!producer.is_unary());
        assert_eq!(**same.flow().value(), vec![slot(true, 0)]);
        assert!(producers_precede_readers(stratum));
    }

    /// Three rules keep different columns of one join and none covers the
    /// other two, but Wide covers both, so one join is computed and the
    /// two others are maps over it: the cover minimizes joins across the
    /// whole group, not pair by pair.
    #[test]
    fn one_join_serves_every_projection_of_its_rows() {
        let pp = program_planner(
            "\
            .decl R(k: int32, a: int32)\n\
            .decl S(k: int32, b: int32, c: int32)\n\
            .decl Left(a: int32, b: int32)\n\
            .decl Right(b: int32, c: int32)\n\
            .decl Wide(a: int32, b: int32, c: int32)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .output Left\n\
            .output Right\n\
            .output Wide\n\
            Left(a, b) :- R(k, a), S(k, b, _).\n\
            Right(b, c) :- R(k, _), S(k, b, c).\n\
            Wide(a, b, c) :- R(k, a), S(k, b, c).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let wide_head = stratum.relation_bindings()[&compute_fp("wide")].inputs()[0];
        assert_eq!(txs.iter().filter(|tx| !tx.is_unary()).count(), 1);
        for name in ["left", "right"] {
            let head = stratum.relation_bindings()[&compute_fp(name)].inputs()[0];
            let tx = txs
                .iter()
                .find(|tx| tx.output().fingerprint() == head)
                .expect("the head is still produced");
            assert!(tx.is_unary());
            assert_eq!(tx.unary_input().fingerprint(), wide_head);
        }
        assert!(producers_precede_readers(stratum));
    }

    /// Both's join of `R` and `S` is read by Both's own join with `T` and
    /// by nothing else, and Same's head holds the same rows wider. Serving
    /// Same from it would keep two joins; computing Same's head and
    /// serving Both's intermediate from it keeps one, so the cover picks
    /// the head as the computed member although it comes later.
    #[test]
    fn a_head_serves_an_earlier_intermediate_when_that_saves_a_join() {
        let pp = program_planner(
            "\
            .decl R(k: int32, a: int32)\n\
            .decl S(k: int32, b: int32)\n\
            .decl T(k: int32, x: int32)\n\
            .decl Both(k: int32, x: int32)\n\
            .decl Same(k: int32, a: int32, b: int32)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .input T(IO=\"file\", filename=\"T.csv\", delimiter=\",\")\n\
            .output Both\n\
            .output Same\n\
            Both(k, x) :- R(k, _), S(k, _), T(k, x).\n\
            Same(k, a, b) :- R(k, a), S(k, b).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let same_head = stratum.relation_bindings()[&compute_fp("same")].inputs()[0];
        let joins: Vec<_> = txs.iter().filter(|tx| !tx.is_unary()).collect();
        assert_eq!(joins.len(), 2);
        assert!(
            joins
                .iter()
                .any(|tx| tx.output().fingerprint() == same_head)
        );
        let both_join = joins
            .iter()
            .find(|tx| tx.output().fingerprint() != same_head)
            .expect("Both's join with T stays");
        let (left, right) = both_join.binary_input();
        let served = txs.iter().find(|tx| {
            [left.fingerprint(), right.fingerprint()].contains(&tx.output().fingerprint())
                && tx.is_unary()
                && tx.unary_input().fingerprint() == same_head
        });
        assert!(
            served.is_some(),
            "Both's R-S intermediate is a map over Same's head"
        );
        assert!(producers_precede_readers(stratum));
    }

    /// Both heads project the relation `S` directly, and the narrower one
    /// is covered by the wider. Serving it would trade one map over `S`
    /// for one map over the other head and free nothing, so both stay
    /// maps over `S` and no transformation reads another.
    #[test]
    fn a_map_over_a_relation_is_not_served() {
        let pp = program_planner(
            "\
            .decl S(k: int32, b: int32, c: int32)\n\
            .decl Wide(k: int32, b: int32, c: int32)\n\
            .decl Narrow(k: int32, b: int32)\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .output Wide\n\
            .output Narrow\n\
            Wide(k, b, c) :- S(k, b, c).\n\
            Narrow(k, b) :- S(k, b, _).\n",
        );
        let txs = pp.strata()[0].non_recursive_transformations();

        assert_eq!(txs.len(), 2);
        assert!(
            txs.iter()
                .all(|tx| tx.is_unary() && tx.unary_input().fingerprint() == compute_fp("s"))
        );
    }

    /// `T1(x, z)` and `T2(x, w)` read the same rows but each needs a
    /// column the other dropped, so neither can serve the other and both
    /// joins stay.
    #[test]
    fn joins_neither_of_which_covers_the_other_both_stay() {
        let pp = program_planner(
            "\
            .decl R(x: int32, y: int32)\n\
            .decl S(y: int32, z: int32, w: int32)\n\
            .decl T1(x: int32, z: int32)\n\
            .decl T2(x: int32, w: int32)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .output T1\n\
            .output T2\n\
            T1(x, z) :- R(x, y), S(y, z, w).\n\
            T2(x, w) :- R(x, y), S(y, z, w).\n",
        );

        let binary = pp.strata()[0]
            .non_recursive_transformations()
            .iter()
            .filter(|tx| !tx.is_unary())
            .count();
        assert_eq!(binary, 2);
    }

    /// `Kept` and `Parsed` read the same join, but `Parsed` has no row
    /// where `to_number` has no value: a map over it would lose the rows
    /// `Kept` holds for those. `Kept` drops nothing, so it serves
    /// `Parsed`, whose map computes `to_number` and drops them itself.
    #[test]
    fn a_collection_that_drops_rows_serves_no_collection_that_keeps_them() {
        let pp = program_planner(
            "\
            .decl S(s: string)\n\
            .decl N(n: int32)\n\
            .decl Kept(s: string)\n\
            .decl Parsed(v: int32, s: string)\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .input N(IO=\"file\", filename=\"N.csv\", delimiter=\",\")\n\
            .output Kept\n\
            .output Parsed\n\
            Parsed(to_number(s), s) :- S(s), N(_).\n\
            Kept(s) :- S(s), N(_).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let kept_head = stratum.relation_bindings()[&compute_fp("kept")].inputs()[0];
        let parsed_head = stratum.relation_bindings()[&compute_fp("parsed")].inputs()[0];

        let kept = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == kept_head)
            .expect("Kept's head is still produced");
        assert!(
            kept.input_fingerprints()
                .iter()
                .all(|fp| *fp != parsed_head),
            "Kept does not read Parsed's rows"
        );
        let parsed = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == parsed_head)
            .expect("Parsed's head is still produced");
        assert!(parsed.is_unary());
        assert_eq!(parsed.unary_input().fingerprint(), kept_head);
        assert_eq!(txs.iter().filter(|tx| !tx.is_unary()).count(), 1);
        assert!(producers_precede_readers(stratum));
    }

    /// Two heads with the same columns in another order cover each other;
    /// the later rule's join becomes a map over the earlier rule's head,
    /// swapping the two columns.
    #[test]
    fn equal_outputs_in_another_order_are_served_by_the_earlier_rule() {
        let pp = program_planner(
            "\
            .decl R(x: int32, y: int32)\n\
            .decl S(y: int32, z: int32)\n\
            .decl Out(x: int32, z: int32)\n\
            .decl Swapped(z: int32, x: int32)\n\
            .input R(IO=\"file\", filename=\"R.csv\", delimiter=\",\")\n\
            .input S(IO=\"file\", filename=\"S.csv\", delimiter=\",\")\n\
            .output Out\n\
            .output Swapped\n\
            Out(x, z) :- R(x, y), S(y, z).\n\
            Swapped(z, x) :- R(x, y), S(y, z).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let out_head = stratum.relation_bindings()[&compute_fp("out")].inputs()[0];
        let swapped_head = stratum.relation_bindings()[&compute_fp("swapped")].inputs()[0];

        let binary: Vec<_> = txs.iter().filter(|tx| !tx.is_unary()).collect();
        assert_eq!(binary.len(), 1);
        assert_eq!(binary[0].output().fingerprint(), out_head);
        let swapped = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == swapped_head)
            .expect("Swapped's head is still produced");
        assert_eq!(swapped.unary_input().fingerprint(), out_head);
        assert_eq!(
            **swapped.flow().value(),
            vec![slot(false, 1), slot(false, 0)]
        );
        assert!(producers_precede_readers(stratum));
    }

    /// `A(x), B(x), A(x)`: the second read of `A` adds nothing, so the
    /// root semijoin holds the rows of the semijoin below it and is served
    /// by it. That semijoin was keyed for the root alone, so it is held as
    /// rows, and the root, equal to it by then, is dropped in its favor:
    /// `V` unions the semijoin itself, and no keyed output is left without
    /// a join.
    #[test]
    fn a_server_no_join_reads_is_rows_and_stands_for_its_identity_map() {
        let pp = program_planner(
            "\
            .decl A(x: int32)\n\
            .decl B(x: int32)\n\
            .decl V(x: int32)\n\
            .input A(IO=\"file\", filename=\"A.csv\", delimiter=\",\")\n\
            .input B(IO=\"file\", filename=\"B.csv\", delimiter=\",\")\n\
            .output V\n\
            V(x) :- A(x), B(x), A(x).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();
        let head = stratum.relation_bindings()[&compute_fp("v")].inputs()[0];

        let [semijoin] = txs.iter().filter(|tx| !tx.is_unary()).collect::<Vec<_>>()[..] else {
            panic!("one semijoin of A and B");
        };
        assert!(matches!(semijoin, Transformation::JnToRow { .. }));
        assert_eq!(
            semijoin.output().fingerprint(),
            head,
            "V unions the semijoin itself"
        );
        assert_eq!(txs.len(), 3, "two arrangements and the semijoin");
        assert!(producers_precede_readers(stratum));
    }

    /// `CountB` counts the `b` column of the join `CountAB` counts, so
    /// its matches become a map over that join. The join has no other
    /// join reading it but still keeps its key: `CountAB`'s aggregate
    /// reads it arranged, and having no groups makes that aggregate unary,
    /// not a map.
    #[test]
    fn a_server_an_aggregate_reads_stays_keyed() {
        let pp = program_planner(
            "\
            .decl T(a: int32, b: int32)\n\
            .decl U(b: int32)\n\
            .decl CountB(n: int32)\n\
            .decl CountAB(n: int32)\n\
            .input T(IO=\"file\", filename=\"T.csv\", delimiter=\",\")\n\
            .input U(IO=\"file\", filename=\"U.csv\", delimiter=\",\")\n\
            .output CountB\n\
            .output CountAB\n\
            CountB(n) :- n = count : { T(_, b), U(b) }.\n\
            CountAB(n) :- n = count : { T(a, b), U(b) }.\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();

        let [join] = txs.iter().filter(|tx| !tx.is_unary()).collect::<Vec<_>>()[..] else {
            panic!("one join of T and U");
        };
        assert!(matches!(join, Transformation::JnToKv { .. }));
        let reads_join = |tx: &Transformation| {
            tx.is_unary() && tx.unary_input().fingerprint() == join.output().fingerprint()
        };
        assert!(
            txs.iter()
                .any(|tx| matches!(tx, Transformation::KvToKv { .. }) && reads_join(tx)),
            "CountB's matches are a map over the join"
        );
        assert!(
            txs.iter()
                .any(|tx| matches!(tx, Transformation::AggToRow { .. }) && reads_join(tx)),
            "CountAB's aggregate reads the join"
        );
        assert!(producers_precede_readers(stratum));
    }

    /// `W(x, v)` witnesses the reads `W(x, _)` and `W(_, v)`, so the
    /// semijoin that adds it has the body of the first join, `W("a", _),
    /// W(x, _)`, two joins before it, and carries the `x` that join
    /// outputs. The first join is not served from the semijoin computed
    /// from it: both stay, and the plan has an order.
    #[test]
    fn a_join_is_not_served_by_one_computed_from_it() {
        let pp = program_planner(
            "\
            .decl W(x: string, v: int32)\n\
            .decl Out(x: string, n: int32)\n\
            .input W(IO=\"file\", filename=\"W.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(x, n) :- W(\"a\", _), W(x, _), W(_, v), n = count : W(x, v).\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();

        assert_eq!(
            txs.iter()
                .filter(|tx| !tx.is_unary() && !matches!(tx, Transformation::AggToRow { .. }))
                .count(),
            3,
            "the two joins and the semijoin are all computed"
        );
        assert!(producers_precede_readers(stratum));
    }

    /// `N`'s rule and `Out`'s both arrange `B` by `z`, under one
    /// fingerprint. `N`'s stratum goes on to hold its copy as rows, so
    /// `Out`'s keyed copy is another collection: it takes a fingerprint of
    /// its own, and what `Out`'s stratum reads under the old one is the
    /// earlier rows alone, in their shape.
    #[test]
    fn a_collection_an_earlier_stratum_holds_in_another_shape_is_renamed() {
        let pp = program_planner(
            "\
            .decl A(x: int32)\n\
            .decl B(x: int64, y: string)\n\
            .decl N(x: int32, y: int64, z: string)\n\
            .decl Out(x: int32)\n\
            .input A(IO=\"file\", filename=\"A.csv\", delimiter=\",\")\n\
            .input B(IO=\"file\", filename=\"B.csv\", delimiter=\",\")\n\
            .output Out\n\
            N(-1, y, z) :- B(_, z), B(y, z).\n\
            Out(x) :- A(x), B(y, z), B(_, z), !N(x, y, z).\n",
        );
        let [earlier, later] = pp.strata() else {
            panic!("N's stratum, then Out's");
        };
        let shapes: HashMap<u64, (usize, usize)> = earlier
            .non_recursive_transformations()
            .iter()
            .map(|tx| (tx.output().fingerprint(), tx.output().arity()))
            .collect();

        for tx in later.non_recursive_transformations() {
            let output = tx.output();
            assert!(
                shapes
                    .get(&output.fingerprint())
                    .is_none_or(|shape| *shape == output.arity()),
                "{output} has the fingerprint of an earlier collection of another shape"
            );
        }
        assert!(producers_precede_readers(later));
    }

    /// The body's semijoin `Edge("b", v), Edge(_, v)` holds what
    /// `Edge("b", _)` holds, which the braces read too, so the cover drops
    /// the join and serves its rows from the braces' copy. That copy is
    /// rows already, read as rows by the filter the rule planner built
    /// over it: a keyed copy would have to become rows under that filter.
    #[test]
    fn a_join_is_served_by_the_rows_an_aggregates_braces_read() {
        let pp = program_planner(
            "\
            .decl Edge(x: string, y: string)\n\
            .decl Flag(x: string)\n\
            .input Edge(IO=\"file\", filename=\"Edge.csv\", delimiter=\",\")\n\
            .output Flag\n\
            Flag(\"k\") :- Edge(\"b\", v), Edge(_, v), n = count : Edge(\"b\", \"a\").\n",
        );
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();

        assert_eq!(
            txs.iter()
                .filter(|tx| !tx.is_unary() && !matches!(tx, Transformation::AggToRow { .. }))
                .count(),
            1,
            "only the join back to the count is computed"
        );
        assert!(producers_precede_readers(stratum));
    }

    /// Past `EXACT_COVER_LIMIT` members the greedy cover picks the
    /// servers, and it too keeps a server keyed while an aggregate reads
    /// it: the twelve copies of `K` are served from the sum's matches,
    /// which the sum still reads arranged.
    #[test]
    fn a_greedy_server_an_aggregate_reads_stays_keyed() {
        let copies: String = (1..=12).map(|n| format!("W({n}) :- K(_).\n")).collect();
        let pp = program_planner(&format!(
            ".decl K(x: int32)\n\
             .decl W(n: int32)\n\
             .input K(IO=\"file\", filename=\"K.csv\", delimiter=\",\")\n\
             .output W\n\
             {copies}\
             W(s) :- s = sum x : {{ K(x) }}.\n"
        ));
        let stratum = &pp.strata()[0];
        let txs = stratum.non_recursive_transformations();

        let [aggregate] = txs
            .iter()
            .filter(|tx| matches!(tx, Transformation::AggToRow { .. }))
            .collect::<Vec<_>>()[..]
        else {
            panic!("one sum");
        };
        let matches = aggregate.unary_input().fingerprint();
        let producer = txs
            .iter()
            .find(|tx| tx.output().fingerprint() == matches)
            .expect("the sum's matches are built in this stratum");
        assert!(producer.need_arrange(), "the sum's matches stay keyed");
        assert!(producers_precede_readers(stratum));
    }
}
