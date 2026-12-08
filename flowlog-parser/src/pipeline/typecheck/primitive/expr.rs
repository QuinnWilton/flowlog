//! Infer and pin an expression (`Arithmetic`/`Factor`).

use flowlog_common::Span;

use crate::Arithmetic;
use crate::ArithmeticOperator;
use crate::BuiltinCall;
use crate::DataType;
use crate::Factor;
use crate::FnCall;
use crate::ParseError;
use crate::error::grammar_bug;
use crate::pipeline::typecheck::env::UdfSigs;
use crate::pipeline::typecheck::primitive::Bindings;

/// Infer an expression's type, merging factor types left to right.
/// `None` iff every variable factor is unbound (reported later by the
/// range-restriction pass).
pub(super) fn infer_expr(
    expr: &Arithmetic,
    bindings: &Bindings,
    udfs: &UdfSigs,
) -> Result<Option<DataType>, ParseError> {
    let span = expr.span();
    let mut inferred = infer_factor(expr.init(), bindings, udfs)?;

    for (op, factor) in expr.rest() {
        if let Some(k) = infer_factor(factor, bindings, udfs)? {
            inferred =
                match inferred {
                    None => Some(k),
                    Some(existing) => Some(existing.merge(&k).ok_or_else(|| {
                        ParseError::ArithmeticTypeMismatch {
                            span,
                            left: existing.defaulted(),
                            right: k.defaulted(),
                        }
                    })?),
                };
        }
        if let Some(k) = &inferred {
            check_arith_op(k, op, span)?;
        }
    }
    Ok(inferred)
}

/// Infer a factor's type, as [`infer_expr`] does an expression's.
pub(super) fn infer_factor(
    factor: &Factor,
    bindings: &Bindings,
    udfs: &UdfSigs,
) -> Result<Option<DataType>, ParseError> {
    Ok(match factor {
        Factor::Var(v) => bindings.get(v).map(|(ty, _)| ty.clone()),
        Factor::Const(c) => Some(c.ty().clone()),
        Factor::FnCall(fc) => Some(infer_fn_call(fc, bindings, udfs)?),
        Factor::Builtin(bc) => infer_builtin_call(bc, bindings, udfs)?,
        // A cast is a runtime no-op, so its scalar operand must already have
        // the target's primitive, or the cast would be silently dropped. A
        // polymorphic literal takes it, so the cast, not the expression
        // around it, fixes the literal's width. A tuple construct's literal
        // fields are defaulted when inferred, so a tuple keeps its own type;
        // the `subtype` pass checks a tuple variable bound by an atom.
        Factor::Cast(c) => match infer_factor(c.inner(), bindings, udfs)? {
            Some(scalar) if !scalar.is_tuple() => {
                let root = c.target()?.root();
                if !scalar.fits(root) {
                    return Err(ParseError::IllegalCast {
                        span: c.span(),
                        from: scalar.to_string(),
                        to: c.target_type().to_string(),
                    });
                }
                Some(root.clone())
            }
            inner => inner,
        },
        Factor::Group(a) => infer_expr(a, bindings, udfs)?,
        // Tuple construct `(e0, ...)`: the type is the fixed tuple of the
        // fields' concrete types.
        Factor::Tuple(fields) => {
            let mut types = Vec::with_capacity(fields.len());
            for a in fields {
                match infer_expr(a, bindings, udfs)? {
                    Some(k) => types.push(k.defaulted()),
                    // A field is unbound: the range-restriction pass reports
                    // it; we can't determine the tuple type yet.
                    None => return Ok(None),
                }
            }
            Some(DataType::FixedTuple(types))
        }
        Factor::Placeholder => {
            return Err(grammar_bug("`_` was not named by rule construction"));
        }
        // Projection `tuple.index` (synthesized by the destructure desugar):
        // the type is the indexed field's type. A non-tuple base or an
        // out-of-range index means the user destructured something that isn't a
        // tuple of that shape: a clean user error, not an internal bug.
        Factor::TupleProj { tuple, index } => match infer_expr(tuple, bindings, udfs)? {
            Some(DataType::FixedTuple(fields)) => match fields.get(*index) {
                Some(ty) => Some(ty.clone()),
                None => {
                    return Err(ParseError::TupleDestructure {
                        span: tuple.span(),
                        detail: format!(
                            "destructure pattern has more than {} field(s)",
                            fields.len()
                        ),
                    });
                }
            },
            Some(other) => {
                return Err(ParseError::TupleDestructure {
                    span: tuple.span(),
                    detail: format!(
                        "cannot destructure `{}`, which is not a tuple",
                        other.defaulted()
                    ),
                });
            }
            None => None,
        },
        Factor::Aggregate(agg) => {
            return Err(grammar_bug(format!(
                "aggregate `{agg}` was not hoisted out of its expression"
            )));
        }
    })
}

/// Type-check a built-in call against its [`BuiltinOperator`] signature,
/// and answer its type. Arity is already enforced by the parser, so only
/// per-arg types here. A built-in of no fixed type (`min`, `max`) answers
/// the one type its operands merge to, as an arithmetic expression's
/// factors do, or `None` while every operand is an unbound variable.
fn infer_builtin_call(
    bc: &BuiltinCall,
    bindings: &Bindings,
    udfs: &UdfSigs,
) -> Result<Option<DataType>, ParseError> {
    let op = bc.op();
    debug_assert!(
        op.arity().admits(bc.args().len()),
        "parser should enforce builtin arity"
    );

    // An arg is valid if its type is in the parameter's allowed set. A
    // multi-element set is a polymorphic parameter (e.g. `to_string` over any
    // numeric/bool scalar); a tuple operand fits no scalar set and is rejected.
    let mut operands: Option<DataType> = None;
    for (i, arg) in bc.args().iter().enumerate() {
        let Some(allowed) = op.param_types(i) else {
            return Err(grammar_bug(format!("`{op}` was called with argument {i}")));
        };
        let Some(kind) = infer_expr(arg, bindings, udfs)? else {
            continue;
        };
        if !allowed.iter().any(|t| kind.fits(t)) {
            return Err(ParseError::BuiltinArgType {
                span: arg.span(),
                op,
                arg_index: i,
                expected: allowed.to_vec(),
                found: kind.defaulted(),
            });
        }
        operands = Some(match operands {
            None => kind,
            Some(existing) => match existing.merge(&kind) {
                Some(merged) => merged,
                // Only operands that must agree are held to each other.
                None if op.ret_type().is_none() => {
                    return Err(ParseError::ArithmeticTypeMismatch {
                        span: bc.span(),
                        left: existing.defaulted(),
                        right: kind.defaulted(),
                    });
                }
                None => existing,
            },
        });
    }

    Ok(match op.ret_type() {
        Some(fixed) => Some(fixed),
        None => operands,
    })
}

fn infer_fn_call(fc: &FnCall, bindings: &Bindings, udfs: &UdfSigs) -> Result<DataType, ParseError> {
    let (param_types, ret_ty) = udfs
        .get(fc.name())
        .ok_or_else(|| ParseError::UndeclaredUdf {
            span: fc.span(),
            name: fc.name().to_string(),
        })?;

    if fc.args().len() != param_types.len() {
        return Err(ParseError::UdfArity {
            span: fc.span(),
            name: fc.name().to_string(),
            expected: param_types.len(),
            found: fc.args().len(),
        });
    }

    for (arg, (param_name, expected)) in fc.args().iter().zip(param_types.iter()) {
        let Some(kind) = infer_expr(arg, bindings, udfs)? else {
            continue;
        };
        if !kind.fits(expected) {
            return Err(ParseError::UdfArgType {
                span: arg.span(),
                name: fc.name().to_string(),
                param: param_name.clone(),
                expected: expected.clone(),
                found: kind.defaulted(),
            });
        }
    }

    Ok(ret_ty.clone())
}

/// Numeric ops (`+`, `-`, `*`, `/`, `%`, `^`) require numeric factors;
/// the bitwise ops require integer factors. String / bool / tuple
/// factors can't appear in arithmetic.
fn check_arith_op(kind: &DataType, op: &ArithmeticOperator, span: Span) -> Result<(), ParseError> {
    let kind = kind.defaulted();
    let allowed = if op.is_bitwise() {
        kind.is_integer()
    } else {
        kind.is_numeric()
    };
    if allowed {
        Ok(())
    } else {
        Err(ParseError::ArithmeticOpNotAllowed {
            span,
            op: op.clone(),
            ty: kind,
        })
    }
}

/// Pin every polymorphic literal in `a` to `target`. Recurses into UDF
/// argument expressions using the UDF's declared parameter types, which are
/// independent of the enclosing expression's `target`.
pub(super) fn pin_expr(
    a: &mut Arithmetic,
    target: &DataType,
    bindings: &Bindings,
    udfs: &UdfSigs,
) -> Result<(), ParseError> {
    let span = a.span();
    for f in a.factors_mut() {
        pin_factor(f, target, span, bindings, udfs)?;
    }
    Ok(())
}

fn pin_factor(
    factor: &mut Factor,
    target: &DataType,
    span: Span,
    bindings: &Bindings,
    udfs: &UdfSigs,
) -> Result<(), ParseError> {
    match factor {
        Factor::Const(c) => {
            if c.is_polymorphic() {
                c.pin(target.clone(), span)?;
            }
            Ok(())
        }
        Factor::Var(_) => Ok(()),
        Factor::FnCall(fc) => pin_fn_call(fc, bindings, udfs),
        Factor::Builtin(bc) => pin_builtin_call(bc, target, bindings, udfs),
        // The enclosing context pinned this expression to the type
        // `infer_factor` gave the cast: its target's root for a scalar
        // operand, the tuple's own type for a tuple. Either way `target` is
        // the width the operand's literals take.
        Factor::Cast(c) => pin_factor(c.inner_mut(), target, span, bindings, udfs),
        Factor::Group(a) => pin_expr(a, target, bindings, udfs),
        // Tuple construct: pin each field against its declared field type.
        Factor::Tuple(fields) => {
            if let DataType::FixedTuple(field_types) = target {
                for (a, fty) in fields.iter_mut().zip(field_types.iter()) {
                    pin_expr(a, fty, bindings, udfs)?;
                }
            }
            Ok(())
        }
        Factor::Placeholder => Err(grammar_bug("`_` was not named by rule construction")),
        // Projection's base is a synthesized bound variable: no literals.
        Factor::TupleProj { .. } => Ok(()),
        Factor::Aggregate(agg) => Err(grammar_bug(format!(
            "aggregate `{agg}` was not hoisted out of its expression"
        ))),
    }
}

/// Pin polymorphic literals in a built-in call. Every arg is pinned to its own
/// inferred type: validation already guaranteed the arg fits the parameter's
/// allowed set, so the operand's own type is the right (and only consistent)
/// pin target: for fixed-type params it equals the declared type, and for
/// polymorphic params (`to_string`) it's whatever the operand actually is.
/// The operands of a built-in of no fixed type (`min`, `max`) have the
/// call's own type, `target`, so a literal among them takes the width of
/// the operands beside it, or of what the call is compared with.
fn pin_builtin_call(
    bc: &mut BuiltinCall,
    target: &DataType,
    bindings: &Bindings,
    udfs: &UdfSigs,
) -> Result<(), ParseError> {
    let own_type = bc.op().ret_type().is_none();
    for arg in bc.args_mut() {
        if own_type {
            pin_expr(arg, target, bindings, udfs)?;
        } else if let Some(kind) = infer_expr(arg, bindings, udfs)? {
            pin_expr(arg, &kind.defaulted(), bindings, udfs)?;
        }
    }
    Ok(())
}

fn pin_fn_call(fc: &mut FnCall, bindings: &Bindings, udfs: &UdfSigs) -> Result<(), ParseError> {
    // Collected by value so the recursive `pin_expr` below can reborrow `udfs`;
    // holding `&param_types` from `udfs.get(...)` across the recursion would
    // block it.
    let param_types: Vec<DataType> = udfs
        .get(fc.name())
        .map(|(params, _)| params.iter().map(|(_, ty)| ty.clone()).collect())
        .ok_or_else(|| grammar_bug(format!("pin_fn_call: UDF `{}` not declared", fc.name())))?;
    for (arg, pty) in fc.args_mut().iter_mut().zip(param_types.iter()) {
        pin_expr(arg, pty, bindings, udfs)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use flowlog_common::Span;
    use rstest::rstest;

    use super::*;
    use crate::ArithmeticOperator;
    use crate::Constant;
    use crate::DataType;
    use crate::Factor;
    use crate::HeadArg;
    use crate::ParseError;
    use crate::Predicate;
    use crate::assert_err;
    use crate::test_harness::checked;

    /// Arithmetic mixing an integer and a float (`int32 + 5.0`) has no meet
    /// and is rejected.
    #[test]
    fn arithmetic_mixing_int_and_float_rejected() {
        let src = "\
            .decl Score(pts: int32)\n\
            .decl Out(v: int32)\n\
            .input Score(IO=\"file\", filename=\"Score.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(pts + 5.0) :- Score(pts).\n";
        assert_err!(checked(src), ParseError::ArithmeticTypeMismatch { .. });
    }

    /// A call to a function with no `.extern fn` declaration is rejected.
    #[test]
    fn undeclared_udf_call_rejected() {
        let src = "\
            .decl In(x: int32)\n\
            .decl Out(v: int32)\n\
            .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(f(x)) :- In(x).\n";
        assert_err!(checked(src), ParseError::UndeclaredUdf { .. });
    }

    /// `check_arith_op` rejects every non-numeric type around an
    /// arithmetic op. String concatenation lives in the `cat(a, b)`
    /// built-in (not exercised here; built-ins go through a separate
    /// signature-check path), so a string factor in an arithmetic
    /// expression is always wrong. A regression in any row would
    /// silently flip acceptance for real programs.
    #[test]
    fn check_arith_op_table() {
        use ArithmeticOperator::*;
        use DataType::*;

        let span = Span::DUMMY;

        // Positive: numeric with numeric ops is fine.
        assert!(check_arith_op(&Int32, &Plus, span).is_ok());
        assert!(check_arith_op(&Float64, &Multiply, span).is_ok());
        assert!(check_arith_op(&Float64, &Power, span).is_ok());

        // Positive: bitwise ops on any integer width and signedness.
        assert!(check_arith_op(&Int32, &BitAnd, span).is_ok());
        assert!(check_arith_op(&UInt64, &ShiftRightUnsigned, span).is_ok());
        assert!(check_arith_op(&IntLit, &BitOr, span).is_ok());

        // Negative: bitwise ops need integers; floats are out.
        assert!(check_arith_op(&Float64, &BitAnd, span).is_err());
        assert!(check_arith_op(&Float32, &ShiftLeft, span).is_err());
        assert!(check_arith_op(&FloatLit, &BitXor, span).is_err());

        // Negative: numeric op on strings is an error.
        assert!(check_arith_op(&String, &Plus, span).is_err());
        assert!(check_arith_op(&String, &BitOr, span).is_err());

        // Negative: Bool rejects every arithmetic op.
        assert!(check_arith_op(&Bool, &Plus, span).is_err());
        assert!(check_arith_op(&Bool, &Multiply, span).is_err());

        // Negative: an id is no number, whatever spells it.
        assert!(check_arith_op(&Id128, &Plus, span).is_err());
        assert!(check_arith_op(&Id128, &BitAnd, span).is_err());
    }

    /// A program over ids: one built by `hash128` from a string and
    /// another id, its low bits written and read, and one spelled by a
    /// literal past 64 bits, which pins to the id it is compared with.
    #[test]
    fn ids_are_built_read_and_spelled() {
        let src = "\
            .type thing <: id128\n\
            .decl In(s: symbol, t: thing)\n\
            .decl Out(t: thing, low: uint64)\n\
            .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(as(id_with(hash128(\"thing\", s, t), 2, 1), thing), id_low(t)) :- \
              In(s, t), t != as(340282366920938463463374607431768211455, thing).\n";
        let program = checked(src).expect("type-check should succeed");
        let cmp = match &program.rules()[0].rhs()[1] {
            crate::Predicate::Compare(c) => c,
            other => panic!("expected comparison, got {other:?}"),
        };
        // The cast is gone once it has said the literal's type.
        match cmp.right().init() {
            Factor::Const(c) => assert_eq!(
                c,
                &Constant::new(DataType::Id128, "340282366920938463463374607431768211455")
            ),
            other => panic!("expected Const, got {other:?}"),
        }
    }

    /// What an id is refused: an order, arithmetic, a number's place, and
    /// a number its own.
    #[rstest::rstest]
    #[case::ordered("Out(t) :- In(t, n), t < 5.")]
    #[case::added("Out(t + 1) :- In(t, n).")]
    #[case::masked("Out(t) :- In(t, n), t band 3 = 1.")]
    #[case::read_as_a_number("Out(t) :- In(t, n), n = as(t, uint64).")]
    #[case::made_of_a_number("Out(as(n, id128)) :- In(t, n).")]
    #[case::hashed_to_64_bits("Out(t) :- In(t, n), n = hash(t).")]
    #[case::low_bits_of_a_number("Out(t) :- In(t, n), n = id_low(n).")]
    fn an_id_is_no_number(#[case] rule: &str) {
        let src = format!(
            ".decl In(t: id128, n: uint64)\n\
             .decl Out(t: id128)\n\
             .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
             .output Out\n\
             {rule}\n"
        );
        assert!(checked(&src).is_err(), "{rule}");
    }

    /// Nested UDF call: in `f(1) + x` where `x: int64` and `f: int8 -> int64`,
    /// the `1` must be pinned to the UDF's parameter width (`Int8`), NOT the
    /// enclosing expression's target (`Int64`). A regression using outer
    /// context inside `pin_fn_call` would silently widen the literal.
    #[test]
    fn nested_udf_arg_pinned_to_param_type_not_outer_target() {
        let src = "\
            .decl Item(x: int64)\n\
            .decl Flag(x: int64)\n\
            .input Item(IO=\"file\", filename=\"Item.csv\", delimiter=\",\")\n\
            .output Flag\n\
            .extern fn f(a: int8) -> int64\n\
            Flag(f(1) + x) :- Item(x).\n";
        let program = checked(src).expect("type-check should succeed");
        let rule = &program.rules()[0];
        let head_arith = match &rule.head().head_arguments()[0] {
            HeadArg::Arith(a) => a,
            other => panic!("expected Arith head arg, got {other:?}"),
        };
        let fc = match head_arith.init() {
            Factor::FnCall(fc) => fc,
            other => panic!("expected FnCall factor, got {other:?}"),
        };
        match fc.args()[0].init() {
            Factor::Const(c) => assert_eq!(
                c,
                &Constant::new(DataType::Int8, "1"),
                "UDF arg must pin to param type (Int8), not outer target (Int64)"
            ),
            other => panic!("expected Const, got {other:?}"),
        }
    }

    /// `max(x, 1)` where `x: int64`: the call has its operands' type, so the
    /// literal takes `x`'s width and the head takes the call's. Pinning the
    /// literal to its own default (`Int32`) would mix two widths.
    #[test]
    fn extremum_literal_pinned_to_its_operands_type() {
        let src = "\
            .decl Item(x: int64)\n\
            .decl Floor(x: int64)\n\
            .input Item(IO=\"file\", filename=\"Item.csv\", delimiter=\",\")\n\
            .output Floor\n\
            Floor(max(x, 1)) :- Item(x).\n";
        let program = checked(src).expect("type-check should succeed");
        let rule = &program.rules()[0];
        let head_arith = match &rule.head().head_arguments()[0] {
            HeadArg::Arith(a) => a,
            other => panic!("expected Arith head arg, got {other:?}"),
        };
        let call = match head_arith.init() {
            Factor::Builtin(call) => call,
            other => panic!("expected Builtin factor, got {other:?}"),
        };
        match call.args()[1].init() {
            Factor::Const(c) => assert_eq!(c, &Constant::new(DataType::Int64, "1")),
            other => panic!("expected Const, got {other:?}"),
        }
    }

    /// A call of literals alone takes the width of what it is written
    /// into, as arithmetic of literals does.
    #[test]
    fn extremum_of_literals_takes_the_width_around_it() {
        let src = "\
            .decl Item(x: int8)\n\
            .decl Out(x: int8, y: f64)\n\
            .input Item(IO=\"file\", filename=\"Item.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(min(3, 4) + x, max(0.5, 1.5)) :- Item(x).\n";
        checked(src).expect("type-check should succeed");
    }

    /// The operands of `min` and `max` are of one type, and numbers.
    // Cases: head expression.
    #[rstest]
    #[case::two_widths("min(x, wide)")]
    #[case::integer_and_float("max(x, 0.5)")]
    #[case::string("min(name, name)")]
    #[case::third_operand("max(x, 1, wide)")]
    fn extremum_of_two_types_or_of_strings_rejected(#[case] call: &str) {
        let src = format!(
            ".decl Item(x: int32, wide: int64, name: string)\n\
             .decl Out(x: int32)\n\
             .input Item(IO=\"file\", filename=\"Item.csv\", delimiter=\",\")\n\
             .output Out\n\
             Out(x) :- Item(x, wide, name), {call} = {call}.\n"
        );
        assert!(checked(&src).is_err(), "`{call}` must be rejected");
    }

    /// `to_float` answers an `f64` whatever it is given, and `ftoi` an
    /// `int32`; neither converts a bool, and `ftoi` no integer.
    #[test]
    fn conversions_have_fixed_result_types() {
        let src = |head: &str| {
            format!(
                ".decl Item(n: int8, x: f32, s: string, b: bool)\n\
                 .decl Out(x: f64, n: int32)\n\
                 .input Item(IO=\"file\", filename=\"Item.csv\", delimiter=\",\")\n\
                 .output Out\n\
                 Out({head}) :- Item(n, x, s, b).\n"
            )
        };
        checked(&src("to_float(n) + to_float(x) + to_float(s), ftoi(x)")).expect("type-check");
        checked(&src("to_float(ftoi(to_float(n))), ftoi(to_float(s))")).expect("type-check");
        assert_err!(
            checked(&src("to_float(b), 0")),
            ParseError::BuiltinArgType { .. }
        );
        assert_err!(
            checked(&src("0.5, ftoi(n)")),
            ParseError::BuiltinArgType { .. }
        );
        assert!(checked(&src("to_float(n), to_float(n)")).is_err());
    }

    /// An integer conversion answers its own type whatever integer it is
    /// given, so two columns of two types meet under one; it converts no
    /// float, string or bool.
    #[test]
    fn integer_conversions_answer_their_target_types() {
        let src = |body: &str| {
            format!(
                ".decl Item(n: int8, big: int64, u: uint32, x: f64, s: string, b: bool)\n\
                 .decl Out(a: int64, b: uint8)\n\
                 .input Item(IO=\"file\", filename=\"Item.csv\", delimiter=\",\")\n\
                 .output Out\n\
                 Out(a, b) :- Item(n, big, u, x, s, b0), {body}.\n"
            )
        };
        checked(&src("a = to_int64(n) + big, b = to_uint8(u)")).expect("type-check");
        checked(&src(
            "a = to_int64(u) * to_int64(to_int16(n)), b = to_uint8(300)",
        ))
        .expect("type-check");
        checked(&src(
            "a = big, b = to_uint8(big), to_int32(u) < to_int32(n)",
        ))
        .expect("type-check");
        for call in ["to_int64(x)", "to_int64(s)", "to_int64(b0)"] {
            assert_err!(
                checked(&src(&format!("a = {call}, b = to_uint8(n)"))),
                ParseError::BuiltinArgType { .. }
            );
        }
        // The conversion's type is its target's, not its operand's.
        assert!(checked(&src("a = to_int32(big), b = to_uint8(n)")).is_err());
        assert!(checked(&src("a = n + big, b = to_uint8(n)")).is_err());
    }

    /// Arithmetic on a tuple operand is rejected at type-check (a clean
    /// diagnostic, not a generated-Rust `Add`-not-satisfied error).
    #[test]
    fn tuple_arithmetic_rejected() {
        let src = "\
            .type Pair = ( a: number, b: number )\n\
            .decl In(x: number, y: number)\n\
            .decl Out(q: Pair)\n\
            .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(q) :- In(x, y), p = (x, y), q = p + p.\n";
        assert!(
            checked(src).is_err(),
            "arithmetic on a tuple operand must be rejected"
        );
    }

    /// Destructuring a non-tuple bound variable is a clean user error, not an
    /// internal compiler panic.
    #[test]
    fn destructure_of_non_tuple_is_clean_error() {
        let src = "\
            .decl In(x: symbol)\n\
            .decl Out(a: symbol)\n\
            .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(a) :- In(x), x = (a, b).\n";
        match checked(src) {
            Err(ParseError::TupleDestructure { .. }) => {}
            other => panic!("expected a clean TupleDestructure error, got {other:?}"),
        }
    }

    /// A destructure with only placeholders against a non-tuple is rejected
    /// (the placeholder still witnesses tuple-ness/arity), not silently
    /// accepted.
    #[test]
    fn placeholder_only_destructure_of_non_tuple_rejected() {
        let src = "\
            .decl In(x: symbol)\n\
            .decl Out(x: symbol)\n\
            .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
            .output Out\n\
            Out(x) :- In(x), x = (_,).\n";
        assert!(
            checked(src).is_err(),
            "`x = (_,)` on a non-tuple `x` must be rejected"
        );
    }

    /// A trailing placeholder past the tuple's arity is rejected, not ignored.
    #[test]
    fn extra_placeholder_past_arity_rejected() {
        let src = "\
            .type Pair = ( a: symbol, b: symbol )\n\
            .decl In(x: symbol, y: symbol)\n\
            .decl P(p: Pair)\n\
            .decl Out(a: symbol)\n\
            .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
            .output Out\n\
            P(p)   :- In(x, y), p = (x, y).\n\
            Out(a) :- P(p), p = (a, b, _).\n";
        assert!(
            checked(src).is_err(),
            "a trailing `_` past the tuple's arity must be rejected"
        );
    }

    /// A destructure pattern wider than the tuple is a clean error, not a panic.
    #[test]
    fn over_arity_destructure_is_clean_error() {
        let src = "\
            .type Pair = ( a: symbol, b: symbol )\n\
            .decl In(x: symbol, y: symbol)\n\
            .decl P(p: Pair)\n\
            .decl Out(c: symbol)\n\
            .input In(IO=\"file\", filename=\"In.csv\", delimiter=\",\")\n\
            .output Out\n\
            P(p)   :- In(x, y), p = (x, y).\n\
            Out(c) :- P(p), p = (a, b, c).\n";
        match checked(src) {
            Err(ParseError::TupleDestructure { .. }) => {}
            other => panic!("expected a clean TupleDestructure error, got {other:?}"),
        }
    }

    /// Returns a program whose one rule filters an `int32` input by
    /// `comparison`, with `Big`, a subtype of `int64`, declared to cast to.
    fn filtered_by(comparison: &str) -> String {
        format!(
            ".type Big <: int64\n\
             .decl K(x: int32)\n\
             .decl O(x: int32)\n\
             .input K(IO=\"file\", filename=\"K.csv\", delimiter=\",\")\n\
             .output O\n\
             O(x) :- K(x), {comparison}.\n"
        )
    }

    /// A cast, not its context, fixes a literal operand's width: compared
    /// only with literals, the operand takes the cast's root rather than the
    /// default `int32` or `f32`, a subtype's root included.
    // Cases: comparison, cast literal once pinned.
    #[rstest]
    #[case::int64_above_int32(
        "as(3000000000, int64) > 0",
        Constant::new(DataType::Int64, "3000000000")
    )]
    #[case::float64("as(1.5, f64) > 0.0", Constant::new(DataType::Float64, "1.5"))]
    #[case::subtype(
        "as(3000000000, Big) > 0",
        Constant::new(DataType::Int64, "3000000000")
    )]
    fn cast_literal_pinned_to_target_primitive(
        #[case] comparison: &str,
        #[case] literal: Constant,
    ) {
        let program = checked(&filtered_by(comparison)).unwrap();
        let cmp = match &program.rules()[0].rhs()[1] {
            Predicate::Compare(c) => c,
            other => panic!("expected comparison, got {other:?}"),
        };
        assert_eq!(cmp.left().init(), &Factor::Const(literal));
    }

    /// `as()` is a runtime no-op, not a conversion, so a scalar operand of
    /// another primitive root is rejected. The error names a literal's family
    /// and any other operand's type, a count's once a use fixed it.
    // Cases: comparison, from, to.
    #[rstest]
    #[case::literal("as(1, f64) > 0.5", "integer literal", "f64")]
    #[case::atom_bound_variable("as(x, int64) > 0", "int32", "int64")]
    #[case::grouped_expression("as((x + 1), int64) > 0", "int32", "int64")]
    #[case::count_fixed_by_a_comparison(
        "c = count : K(y), c < x, as(c, int64) > 0",
        "int32",
        "int64"
    )]
    fn cast_across_primitive_roots_rejected(
        #[case] comparison: &str,
        #[case] expected_from: &str,
        #[case] expected_to: &str,
    ) {
        assert_err!(
            checked(&filtered_by(comparison)),
            ParseError::IllegalCast { from, to, .. }
                if from == expected_from && to == expected_to
        );
    }

    /// A non-literal operand within the target's primitive root is legal.
    #[test]
    fn cast_within_primitive_root_accepted() {
        checked(&filtered_by("as((x + 1), int32) > 0"))
            .expect("a cast within one primitive root must type");
    }
}
