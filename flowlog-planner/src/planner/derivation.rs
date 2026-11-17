//! [`Derivation`]: how each relation of a program is derived, as far as
//! an engine needs to know it once a row budget (`.limitsize`) has cut
//! loops short: which loops derive the relation, and which relations its
//! rules read, and how.

use std::collections::BTreeSet;

use flowlog_common::collections::HashMap;
use flowlog_parser::Predicate;
use flowlog_parser::Program;

use super::StratumPlanner;

/// One relation's derivation: the loops that derive it and the relations
/// its rules read. Positions are into the list [`derivations`] returns,
/// which is in `Program::relations` order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    /// The relation, as the program spells it.
    pub name: String,
    /// Whether the relation keeps one best value per key (`min`/`max`).
    pub lattice: bool,
    /// The recursive strata that bind the relation, by position in
    /// evaluation order: an engine cuts a stratum's loop under that index.
    pub loops: Vec<usize>,
    /// The relations its rules read rows of, by position, in order.
    pub reads: Vec<usize>,
    /// The relations its rules must read whole, by position, in order:
    /// those they negate, and those an aggregate of theirs reads.
    pub needs: Vec<usize>,
}

/// Returns the derivation of every relation of `program`, in
/// `Program::relations` order, as `strata` plans it. An input no rule
/// derives has no loops and reads nothing.
///
/// # Panics
///
/// Panics if a rule reads a relation `program` does not declare: the
/// parser declares every relation a rule reads.
#[must_use]
pub fn derivations(program: &Program, strata: &[StratumPlanner]) -> Vec<Derivation> {
    let relations = program.relations();
    let positions: HashMap<&str, usize> = relations
        .iter()
        .enumerate()
        .map(|(position, rel)| (rel.name(), position))
        .collect();
    relations
        .iter()
        .map(|rel| {
            let fp = rel.fingerprint();
            let loops = strata
                .iter()
                .enumerate()
                .filter(|(_, stratum)| {
                    stratum.is_recursive() && stratum.relation_bindings().contains_key(&fp)
                })
                .map(|(index, _)| index)
                .collect();
            // Ordered, so that the list is the same on every build.
            let mut reads = BTreeSet::new();
            let mut needs = BTreeSet::new();
            for rule in program.rules() {
                if rule.head().name() == rel.name() {
                    body_reads(rule.rhs(), false, &positions, &mut reads, &mut needs);
                }
            }
            Derivation {
                name: rel.raw_name().to_string(),
                lattice: rel.lattice().is_some(),
                loops,
                reads: reads.into_iter().collect(),
                needs: needs.into_iter().collect(),
            }
        })
        .collect()
}

/// Adds the relations `body` reads, by their position in `positions`, to
/// `reads`, or to `needs` for a relation the body must read whole: one it
/// negates, and, under `whole`, every one, as the body of an aggregate
/// does.
fn body_reads(
    body: &[Predicate],
    whole: bool,
    positions: &HashMap<&str, usize>,
    reads: &mut BTreeSet<usize>,
    needs: &mut BTreeSet<usize>,
) {
    for predicate in body {
        let (atom, whole) = match predicate {
            Predicate::PositiveAtom(atom) => (atom, whole),
            Predicate::NegativeAtom(atom) => (atom, true),
            Predicate::Compare(_) => continue,
            Predicate::Aggregate(aggregate) => {
                body_reads(aggregate.body(), true, positions, reads, needs);
                continue;
            }
        };
        let position = positions[atom.name()];
        if whole {
            needs.insert(position);
        } else {
            reads.insert(position);
        }
    }
}

#[cfg(test)]
mod tests {
    use flowlog_parser::test_harness::program;

    use super::*;
    use crate::planner::ProgramPlanner;

    /// A relation's derivation names its loop, the relations its rules
    /// read rows of, and apart from them the ones they negate or
    /// aggregate, whether or not anything outputs it: `Reach` and `Far`
    /// are not outputs, and `Leaf`'s standing depends on both.
    #[test]
    fn a_derivation_names_a_relations_loops_and_what_its_rules_read() {
        let program = program(
            ".decl Edge(x: int32, y: int32) mutable\n.input Edge\n\
             .decl Reach(x: int32, y: int32)\n\
             Reach(x, y) :- Edge(x, y).\nReach(x, z) :- Reach(x, y), Edge(y, z).\n\
             .decl Far(x: int32, d: max<int32>)\nFar(x, y) :- Reach(x, y).\n\
             .decl Leaf(x: int32)\n.output Leaf\n\
             Leaf(y) :- Reach(_, y), !Reach(y, _), Far(y, _).\n\
             .decl Fan(x: int32, n: int32)\n.output Fan\n\
             Fan(x, n) :- Leaf(x), n = count : { Reach(x, _) }.\n",
        );
        let planner = ProgramPlanner::from_program(&program, &mut None).expect("plans");
        let strata = planner.strata();
        let reach = program.relations()[1].fingerprint();
        let looped = strata
            .iter()
            .position(|stratum| {
                stratum.is_recursive() && stratum.relation_bindings().contains_key(&reach)
            })
            .expect("Reach has a loop");
        let derivation =
            |name: &str, lattice, loops: &[usize], reads: &[usize], needs: &[usize]| Derivation {
                name: name.to_string(),
                lattice,
                loops: loops.to_vec(),
                reads: reads.to_vec(),
                needs: needs.to_vec(),
            };
        assert_eq!(
            derivations(&program, strata),
            vec![
                derivation("Edge", false, &[], &[], &[]),
                derivation("Reach", false, &[looped], &[0, 1], &[]),
                derivation("Far", true, &[], &[1], &[]),
                derivation("Leaf", false, &[], &[1, 2], &[1]),
                derivation("Fan", false, &[], &[3], &[1]),
            ]
        );
    }
}
