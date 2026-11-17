//! Row budgets (`.limitsize`), when the engine honours them
//! (`Config::limitsize`): each limited relation's last binding counted
//! into the engine's `limits` as it is derived, every loop's feedback cut
//! once one grows past its budget, and the table an engine decides each
//! relation's standing from after such a stop. The frontend binds
//! `limits`, a `flowlog_runtime::limit::Limits` made of
//! [`limited_relations`] in order, wherever the dataflow is spliced.
//!
//! A relation's last binding unions every earlier one (its seed), so its
//! changes sum to the relation's rows; counting an earlier binding too
//! would count those rows twice. Inside a loop it is counted before the
//! loop's feedback, so a fixpoint stops while it grows rather than once it
//! leaves. A lattice relation of static rows is counted by key: its
//! binding in a loop keeps every iteration's answer until the fold after
//! the loop, where the relation holds one row a key.
//!
//! Every loop is cut, not only a limited relation's: a loop that reads a
//! relation cut short need not end either, and a stop is the end of the
//! engine's work, so no loop has reason to go on.

use flowlog_common::collections::HashMap;
use flowlog_parser::Mutability;
use flowlog_parser::Program;
use flowlog_parser::Relation;
use flowlog_planner::planner::Derivation;
use flowlog_planner::planner::StratumPlanner;
use flowlog_planner::planner::derivations;
use flowlog_profiler::PlanGraph;
use flowlog_profiler::with_plan_graph;
use proc_macro2::Ident;
use proc_macro2::TokenStream;
use quote::quote;
use tracing::warn;

use crate::Codegen;
use crate::CodegenError;

/// The relations `program` holds to a number of rows, in declaration
/// order: the budgets of an engine's `limits`, by position.
#[must_use]
pub fn limited_relations(program: &Program) -> Vec<&Relation> {
    program
        .relations()
        .iter()
        .filter(|rel| rel.limitsize().is_some())
        .collect()
}

/// Where a limited relation is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Count {
    /// The relation's position among [`limited_relations`].
    index: usize,
    /// The stratum that binds the relation last.
    stratum: usize,
}

impl Codegen {
    /// Records where each limited relation is counted: at its binding in
    /// the last of `strata` to bind it. A relation no stratum binds holds
    /// only the rows it is given, an input's or its facts', which no
    /// budget counts: a budget bounds what rules derive, and the rows a
    /// host hands in are the host's to count. Such a budget is legal, as
    /// a program may be written before its rules are, and is warned of.
    ///
    /// Records nothing when the engine does not honour budgets, or runs
    /// once: only an incremental engine has a `limits` to count into and a
    /// commit to report a stop from, whatever `Config::limitsize` says.
    pub(crate) fn seed_limits(&mut self, strata: &[StratumPlanner]) {
        self.limits = HashMap::default();
        if !self.config.limitsize_enabled() || !self.program.is_incremental() {
            return;
        }
        for (index, relation) in limited_relations(&self.program).iter().enumerate() {
            let fp = relation.fingerprint();
            let last = strata
                .iter()
                .rposition(|stratum| stratum.relation_bindings().contains_key(&fp));
            match last {
                Some(stratum) => {
                    self.limits.insert(fp, Count { index, stratum });
                }
                None => warn!(
                    "`.limitsize` holds `{}` to no rows: no rule derives the relation, \
                     and a budget counts derived rows only",
                    relation.raw_name()
                ),
            }
        }
    }

    /// Returns `rows`, the binding at weight `mutability` of relation
    /// `idb_fp` that `stratum` binds to `binding`, counted into `limits`
    /// when it is the relation's last binding and the relation is limited;
    /// `rows` unchanged otherwise.
    ///
    /// # Errors
    ///
    /// Returns an internal error if a lattice relation has no declaration
    /// or no declared min/max column.
    pub(crate) fn gen_limit_count(
        &self,
        idb_fp: u64,
        stratum: usize,
        rows: TokenStream,
        mutability: Mutability,
        binding: &Ident,
        plan_graph: &mut Option<PlanGraph>,
    ) -> Result<TokenStream, CodegenError> {
        let Some(count) = self.limits.get(&idb_fp) else {
            return Ok(rows);
        };
        if count.stratum != stratum {
            return Ok(rows);
        }
        with_plan_graph(plan_graph, |plan_graph| {
            plan_graph.limit_operator(self.display_name(idb_fp), binding.to_string());
        });
        let index = count.index;
        // A static merge announces a better row and keeps the one before,
        // so its rows are more than the relation holds; a signed merge
        // retracts it.
        if mutability == Mutability::Static && self.program.is_lattice(idb_fp) {
            let split = self.lattice_split(idb_fp)?;
            return Ok(quote! { limits.counted_keys(#index, #rows, #split) });
        }
        Ok(quote! { limits.counted(#index, #rows) })
    }

    /// Returns `next`, the binding of relation `idb_fp` that the loop of
    /// the stratum at `stratum` feeds back, through the loop's cut when
    /// the engine counts budgets; `next` itself otherwise.
    pub(crate) fn gen_limit_cut(
        &self,
        idb_fp: u64,
        stratum: usize,
        next: &Ident,
        plan_graph: &mut Option<PlanGraph>,
    ) -> TokenStream {
        if self.limits.is_empty() {
            return quote! { #next.clone() };
        }
        with_plan_graph(plan_graph, |plan_graph| {
            plan_graph.cut_operator(self.display_name(idb_fp), next.to_string());
        });
        quote! { limits.cut(#stratum, #next.clone()) }
    }

    /// Returns the table an engine decides each relation's standing from
    /// after a stop, a `&[flowlog_runtime::limit::Derived]` with one entry
    /// per relation in `Program::relations` order
    /// (`flowlog_planner::planner::derivations`); or `None` when nothing
    /// is counted, and so nothing ever stops.
    pub(crate) fn gen_derived(&self, strata: &[StratumPlanner]) -> Option<TokenStream> {
        if self.limits.is_empty() {
            return None;
        }
        let entries = derivations(&self.program, strata)
            .into_iter()
            .map(|derivation| {
                let Derivation {
                    name,
                    lattice,
                    loops,
                    reads,
                    needs,
                } = derivation;
                quote! {
                    ::flowlog_runtime::limit::Derived {
                        name: #name,
                        lattice: #lattice,
                        loops: &[#(#loops),*],
                        reads: &[#(#reads),*],
                        needs: &[#(#needs),*],
                    }
                }
            });
        Some(quote! { &[#(#entries),*] })
    }
}

#[cfg(test)]
mod tests {
    use flowlog_planner::planner::ProgramPlanner;
    use proc_macro2::Span;
    use rstest::rstest;

    use super::*;
    use crate::test_harness::codegen;

    /// A transitive closure split over two strata: `Reach`'s base rule,
    /// then the loop that unions it in as its seed.
    const PROGRAM: &str = ".decl Edge(x: int32, y: int32) mutable\n.input Edge\n\
        .decl Reach(x: int32, y: int32)\n.output Reach\n.limitsize Reach(n=10)\n\
        .decl Hop(x: int32)\n.output Hop\n.limitsize Hop(n=5)\n\
        Reach(x, y) :- Edge(x, y).\nReach(x, z) :- Reach(x, y), Edge(y, z).\n\
        Hop(x) :- Edge(x, _).\n";

    /// Returns a code generator over `source` whose engine honours budgets
    /// when `limitsize` says so, with its limits seeded from the program's
    /// plan, and that plan.
    fn seeded(source: &str, limitsize: bool) -> (Codegen, ProgramPlanner) {
        let mut codegen = codegen(source);
        codegen.config.limitsize = limitsize;
        let planner = ProgramPlanner::from_program(&codegen.program, &mut None).expect("plans");
        codegen.seed_limits(planner.strata());
        (codegen, planner)
    }

    fn fingerprint(codegen: &Codegen, name: &str) -> u64 {
        codegen
            .program
            .relations()
            .iter()
            .find(|rel| rel.raw_name() == name)
            .expect("declared")
            .fingerprint()
    }

    #[test]
    fn limited_relations_are_those_with_a_limitsize_in_declaration_order() {
        let codegen = codegen(PROGRAM);
        let names: Vec<&str> = limited_relations(&codegen.program)
            .iter()
            .map(|rel| rel.raw_name())
            .collect();
        assert_eq!(names, ["Reach", "Hop"]);
    }

    /// A relation bound in several strata is counted at the last, which
    /// unions the earlier ones, so its rows are counted once.
    #[test]
    fn a_relation_is_counted_at_its_last_binding_only() {
        let (codegen, planner) = seeded(PROGRAM, true);
        let strata = planner.strata();
        let reach = fingerprint(&codegen, "Reach");
        let binds: Vec<usize> = strata
            .iter()
            .enumerate()
            .filter(|(_, stratum)| stratum.relation_bindings().contains_key(&reach))
            .map(|(index, _)| index)
            .collect();
        let [.., last] = binds.as_slice() else {
            panic!("Reach is bound by some stratum");
        };
        assert!(
            binds.len() > 1,
            "Reach's base rule binds it apart: {binds:?}"
        );
        let binding = Ident::new("next_reach", Span::call_site());
        for stratum in &binds {
            let counted = codegen
                .gen_limit_count(
                    reach,
                    *stratum,
                    quote! { rows },
                    Mutability::Mutable,
                    &binding,
                    &mut None,
                )
                .expect("Reach is no lattice relation")
                .to_string();
            let expected = if stratum == last {
                quote! { limits.counted(0usize, rows) }
            } else {
                quote! { rows }
            };
            assert_eq!(counted, expected.to_string(), "stratum {stratum}");
        }
    }

    /// A relation is counted at its position among the limited relations.
    #[test]
    fn a_relation_counts_at_its_budgets_position() {
        let (codegen, planner) = seeded(PROGRAM, true);
        let strata = planner.strata();
        let hop = fingerprint(&codegen, "Hop");
        let stratum = strata
            .iter()
            .position(|stratum| stratum.relation_bindings().contains_key(&hop))
            .expect("Hop is bound");
        let counted = codegen
            .gen_limit_count(
                hop,
                stratum,
                quote! { rows },
                Mutability::Mutable,
                &Ident::new("hop", Span::call_site()),
                &mut None,
            )
            .expect("Hop is no lattice relation")
            .to_string();
        assert!(
            counted.contains("limits . counted (1usize , rows)"),
            "{counted}"
        );
    }

    /// An engine that does not honour budgets counts nothing and never
    /// stops, and nor does one whose program has no budget.
    // Cases: program, engine honours budgets.
    #[rstest]
    #[case::not_honoured(PROGRAM, false)]
    #[case::no_budget(
        ".decl Edge(x: int32) mutable\n.input Edge\n.decl R(x: int32)\n.output R\nR(x) :- Edge(x).\n",
        true
    )]
    // An engine that runs once binds no `limits`, whatever its config.
    #[case::runs_once(
        ".decl Edge(x: int32)\n.input Edge\n.decl R(x: int32)\n.output R\n.limitsize R(n=1)\n\
         R(x) :- Edge(x).\n",
        true
    )]
    fn nothing_is_counted_without_an_honoured_budget(
        #[case] source: &str,
        #[case] limitsize: bool,
    ) {
        let (codegen, planner) = seeded(source, limitsize);
        let strata = planner.strata();
        for (stratum, planned) in strata.iter().enumerate() {
            for fp in planned.relation_bindings().keys() {
                let counted = codegen
                    .gen_limit_count(
                        *fp,
                        stratum,
                        quote! { rows },
                        Mutability::Mutable,
                        &Ident::new("r", Span::call_site()),
                        &mut None,
                    )
                    .expect("nothing is counted");
                assert_eq!(counted.to_string(), "rows");
            }
        }
        assert!(codegen.gen_derived(strata).is_none());
        let cut = codegen
            .gen_limit_cut(0, 0, &Ident::new("next_r", Span::call_site()), &mut None)
            .to_string();
        assert_eq!(cut, quote! { next_r.clone() }.to_string());
    }

    /// A budget on a relation no rule derives counts nothing, and the
    /// compiler says so; one on a derived relation is not mentioned.
    #[test]
    #[tracing_test::traced_test]
    fn a_budget_on_a_relation_no_rule_derives_is_warned_of() {
        const SOURCE: &str = ".decl Edge(x: int32) mutable\n.input Edge\n.limitsize Edge(n=1)\n\
            .decl R(x: int32)\n.output R\n.limitsize R(n=1)\nR(x) :- Edge(x).\n";
        let (codegen, _) = seeded(SOURCE, true);
        let counted: Vec<usize> = codegen.limits.values().map(|count| count.index).collect();
        // `R` keeps its position among the limited relations.
        assert_eq!(counted, [1]);
        assert!(logs_contain(
            "`.limitsize` holds `Edge` to no rows: no rule derives the relation"
        ));
        assert!(!logs_contain("holds `R`"));
    }

    /// A lattice relation is counted by key at a static weight, where its
    /// binding keeps the rows it has bettered, and by row at a signed one,
    /// where it retracts them.
    // Cases: weight, counted.
    #[rstest]
    #[case::static_rows(
        Mutability::Static,
        quote! { limits.counted_keys(0usize, rows, |(x0, x1)| ((x0,), x1)) }
    )]
    #[case::mutable_rows(Mutability::Mutable, quote! { limits.counted(0usize, rows) })]
    fn a_lattice_relation_is_counted_by_key_where_it_keeps_bettered_rows(
        #[case] mutability: Mutability,
        #[case] expected: TokenStream,
    ) {
        const SOURCE: &str = ".decl Edge(x: int32, y: int32) mutable\n.input Edge\n\
            .decl Dist(x: int32, d: min<int32>)\n.output Dist\n.limitsize Dist(n=10)\n\
            Dist(x, y) :- Edge(x, y).\n";
        let (codegen, planner) = seeded(SOURCE, true);
        let dist = fingerprint(&codegen, "Dist");
        let stratum = planner
            .strata()
            .iter()
            .rposition(|stratum| stratum.relation_bindings().contains_key(&dist))
            .expect("Dist is bound");
        let counted = codegen
            .gen_limit_count(
                dist,
                stratum,
                quote! { rows },
                mutability,
                &Ident::new("dist", Span::call_site()),
                &mut None,
            )
            .expect("Dist has a min column");
        assert_eq!(counted.to_string(), expected.to_string());
    }

    /// Every loop's feedback passes through its stratum's cut, a limited
    /// relation's or not.
    #[test]
    fn a_loop_feeds_back_through_its_strata_cut() {
        let (codegen, _) = seeded(PROGRAM, true);
        let cut = codegen
            .gen_limit_cut(0, 3, &Ident::new("next_r", Span::call_site()), &mut None)
            .to_string();
        assert_eq!(
            cut,
            quote! { limits.cut(3usize, next_r.clone()) }.to_string()
        );
    }

    /// The table spells each relation's derivation, inputs included, in
    /// the program's order.
    #[test]
    fn the_table_spells_each_relations_derivation() {
        const SOURCE: &str = ".decl Edge(x: int32, y: int32) mutable\n.input Edge\n\
            .decl Far(x: int32, d: max<int32>)\n.output Far\n.limitsize Far(n=10)\n\
            Far(x, y) :- Edge(x, y), !Edge(y, x).\n";
        let (codegen, planner) = seeded(SOURCE, true);
        let table = codegen
            .gen_derived(planner.strata())
            .expect("counted")
            .to_string();
        let expected = quote! {
            &[
                ::flowlog_runtime::limit::Derived {
                    name: "Edge",
                    lattice: false,
                    loops: &[],
                    reads: &[],
                    needs: &[],
                },
                ::flowlog_runtime::limit::Derived {
                    name: "Far",
                    lattice: true,
                    loops: &[],
                    reads: &[0usize],
                    needs: &[0usize],
                }
            ]
        };
        assert_eq!(table, expected.to_string());
    }
}
