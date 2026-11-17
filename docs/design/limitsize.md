# Row budgets: what a stopped commit publishes

`.limitsize R(n=N)` holds relation `R` to `N` rows. A library-mode
incremental engine honours it (`Config::limitsize`); the compiled binary and
the batch engine have no way to report a stop, and derive the relation whole.

This note is the contract of a stop: what the engine does when a relation
outgrows its budget, what it hands the host, and what the host may and may
not conclude from it. The code is `flowlog_runtime::limit` (counting, the
cut, standings), `flowlog_codegen`'s `limit` (where a program is counted and
cut) and `flowlog_build`'s incremental engine (`try_commit`).

## The contract in short

1. A commit during which a limited relation outgrows its budget returns
   `Err(Refused::Stopped(stop))`. `stop.exceeded` names the relation, the
   rows it held and its budget.
2. The commit still ends: every loop is cut and ends at one of its rounds,
   everything after the loops runs once over what they left, and
   `stop.results` holds the changes to every output, as a commit's results
   do.
3. `stop.results` is **not** the commit's output. `stop.standing` says, for
   each output, what its rows are worth: `Whole`, `Prefix`, `Bound` or
   `Withheld`. A withheld output's field is empty.
4. The engine takes no other commit: each later one returns
   `Err(Refused::AfterStop(exceeded))` and applies nothing. Dropping the
   engine returns at once; it has nothing left to derive.

## What the engine does at a stop

A loop is a recursive stratum: its relations feed their rows back into the
rules that read them, round after round, until a round derives nothing new.
A program without arithmetic always reaches that round. One that computes
new values in a loop may never reach it, and a budget is how such a program
says where to give up.

When a relation is seen past its budget, the engine cuts the feedback of
**every** loop, not only the loop of that relation:

- a loop that reads a relation cut short need not end either (a rule that
  goes on while a negated relation lacks a row, say);
- the commit has failed, so no loop has a reason to continue.

A loop is cut at a round, the same round on every worker and for every
relation of the loop: the engine keeps feeding back the changes of every
round it had begun to feed back when the stop was seen, however late they
arrive, and drops the changes of every later round. So the loop's relations
end holding exactly what the loop derives in some number of rounds from
what it read, one of the loop's own iterates, and never a mixture of rounds.
The round is not chosen by the program: it is wherever the loop had got to.

Nothing else is cut. A rule outside a loop runs to its end over what it
reads, so a stop bounds the rounds of a loop and not the cost of a join:
a non-recursive rule that derives a great many rows from a relation cut
short still derives all of them.

A loop that had already ended when the stop was seen, or whose feedback had
all arrived, lost nothing: it is whole, and the engine knows it
(`Limits::cut_loops` lists only the loops that dropped a change).

## What each output's rows are worth

Call a relation *short* when a loop that derives it was cut short, or when
its rules read a short relation. Every other relation is `Whole`: its rows
are the rows the commit would have published without a budget.

A short relation's standing follows from how its rules read short
relations. The engine decides it at the stop, from the program's rules and
the loops that were in fact cut.

| Standing | The relation | What its rows mean |
|---|---|---|
| `Prefix` | Its rules read short relations only as positive atoms, none of them a lattice relation's value. | Every row is a row of the relation. Rows may be missing. |
| `Bound` | A lattice relation (`min<..>`/`max<..>`) over short relations, read the same way; it may read other bounds. | Each row holds a value the rules derived for its key; the relation holds that key, with that value or a better one. Keys may be missing. |
| `Withheld` | Its rules negate or aggregate a short relation, or read a `Bound` value into a relation that is not a lattice, or read a withheld relation. | Nothing. The engine publishes no row of it. |

### Why a prefix is a prefix

A loop's rounds only add rows: each round's relations hold the round
before's. A rule with positive atoms only derives, from fewer rows, fewer
rows and no others. So a relation derived from iterates through such rules
holds only rows the fixpoint holds. Partial functions do not disturb this:
an expression with no value derives no row, on a prefix as on the whole.

### Why a lattice relation is a bound

A lattice relation keeps one best value per key. Over a prefix it keeps the
best of the values derived so far: a real derivation, so the whole relation's
value for the key is that one or a better one, and a key the prefix lacks is
not thereby absent from the whole. A lattice relation that reads another
bound stays a bound on the assumption that already makes its fixpoint mean
anything: that its rules are monotone in the lattice's order, so a better
value read derives a value at least as good.

A relation that is not a lattice and reads a bound's value is a different
matter. In a mutable loop each round replaces a superseded value and
retracts the rows derived from it, so the fixpoint holds only rows derived
from final values, and a row derived from a value that is merely the best so
far may not be among them. Such a relation is withheld. The analysis is by
relation, not by column: a rule that reads only a bound's key is withheld
too, though its rows would be a prefix. That is a loss of precision, not of
soundness.

### Why negation and aggregates are withheld, not marked

A rule `A(x) :- P(x), !R(x)` over a prefix of `R` derives `A(x)` for every
`x` the prefix lacks, among them rows the whole `R` holds. A count over a
prefix is a count of something else. These rows are not known to be in the
relation and not known to be out of it; a mark beside them could only say
"do not read this".

The engine withholds them: the field is empty and the standing says why. The
alternative, publishing the rows with the mark, leaves every reader one
forgotten check away from treating garbage as an answer, and gives a careful
reader nothing in exchange. With them withheld, every row a stop publishes
means one of two things, both true statements about the program's fixpoint:
"this row is in the relation" (`Whole`, `Prefix`) or "this key is in the
relation with a value at least this good" (`Bound`).

A negation or aggregate over a relation that is *whole* is untouched: a
stop in a later stratum does not withhold what earlier, finished strata
derived.

## What a missing row proves

Nothing, for any relation that is not `Whole`. A row absent from a `Prefix`
may be a row the cut dropped. Reading a stop's output is sound in one
direction only:

- a row present in a `Whole` or `Prefix` relation is a row of the program's
  fixpoint;
- no conclusion follows from a row's absence, from a relation's size, or
  from a `Prefix` relation being empty.

`stop.results` holds changes, as every commit's results do, and the two
directions are about the rows a host holds once it has applied them. In a
commit after the first, a loop's iterate may lack rows the commit before
published, so the changes may retract a row that the commit, run to its end,
would have kept: a retraction beside a stop is "the engine no longer vouches
for this row", not "the relation lost it".

A host that derives an error relation and reads it beside a stop gets this:
a row there is a real error; no row there says the engine found none before
it stopped. If the error could only have been derived from rows the engine
did derive, more can be said, by an argument about the program: a rule's row
is published whenever the rows it was derived from were, since only feedback
is cut, never a rule's output. So every row a stop publishes comes with the
rows that derive it, and with every row a non-recursive rule derives from
those in turn.

## Determinism

What is the same on every run, for every worker count:

- **Whether a commit stops**, apart from the two cases under "What a budget
  is tested against". A commit stops exactly when some limited relation is
  counted past its budget, which the cut does not influence until it has
  happened.
- **Each relation's standing, given the loops cut.** It is a function of the
  program and of which loops lost a change.
- **Soundness.** The table above holds wherever the cut falls.

What may differ between runs, and between worker counts:

- **Where each loop is cut**, and so how many rows a `Prefix` holds and
  which value a `Bound` holds. Workers notice the stop at different moments,
  and loops in strata that do not depend on each other race.
- **Which loops are cut at all.** A loop that finished just before the stop
  is whole on one run and may be short on the next.
- **Which relation is reported**, when several are past their budgets:
  the first to be noticed. A relation whose stratum depends on another
  limited relation's is noticed after it.
- **The rows reported** for the relation: at least its budget plus one.

A host must therefore read a stop's output only through statements that
hold wherever the cut falls: the two directions above.

## After a stop

The dataflow then holds, for each loop, an iterate and not a fixpoint, and
the changes the cut dropped are gone: a later commit's changes would be
applied to a state that is the answer to no input. So the engine refuses
every later commit, and the host starts another engine to go on.

`commit` (as opposed to `try_commit`) cannot report a stop and panics.

## What a budget is tested against

Each limited relation is counted where its last stratum binds it, inside
the loop when it has one: a worker adds the weights of every change the
binding emits, so the count is the rows the relation holds so far, and the
relation is past its budget as soon as that count is.

Two cases are known to count more than the rows the relation holds:

- changes that cancel but reach the counter apart, in different rounds of
  a later commit or on different workers, so that an insertion is counted
  before the retraction that pays for it;
- a lattice relation in a loop over static inputs, where each improvement
  of a key's value is a row of its own until the loop is left.
