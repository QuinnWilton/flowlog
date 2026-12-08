//! Domain guards: the test a closure makes before it evaluates a partial
//! function, so that a row outside the function's domain yields no row,
//! rather than a panic or an invented value. The partial functions are
//! the integer operators whose result can leave their type, `+`, `-`,
//! `*`, `^`, and `bshl`, with `/` and `%`, undefined for a zero divisor
//! (float arithmetic is IEEE's, defined everywhere), as
//! `flowlog_runtime::arith`'s `Checked` answers them, and the built-ins
//! whose domains `flowlog_runtime::builtin` defines: `to_number`,
//! `substr`, `to_float` of a string, `ftoi`, and the integer conversions.
//!
//! A partial function is a relation with no row for an input outside its
//! domain, so a rule derives nothing from a binding that evaluates one
//! there, whichever order the planner evaluates its conjuncts in. Each
//! step guards every expression it evaluates, comparisons and projections
//! alike, and its predicate tests the guard before any comparison. A guard
//! that runs at an earlier step than the rule's last (a comparison pushed
//! down to a join) reads only the variables bound there, so a partial
//! binding it drops has no extension the rule could derive a row from.

use flowlog_common::collections::HashSet;
use flowlog_parser::ArithmeticOperator;
use flowlog_parser::BuiltinOperator;
use flowlog_parser::DataType;
use flowlog_planner::planner::ArithmeticArgument;
use flowlog_planner::planner::ComparisonExprArgument;
use flowlog_planner::planner::FactorArgument;
use flowlog_planner::planner::TransformationArgument;
use proc_macro2::Ident;
use proc_macro2::TokenStream;
use quote::quote;

use crate::Codegen;
use crate::CodegenError;
use crate::expr::term::arithmetic::join_variable;
use crate::expr::term::arithmetic::kv_variable;
use crate::expr::term::arithmetic::row_variable;
use crate::expr::term::as_str;
use crate::expr::term::builtin::index_literal;
use crate::expr::term::builtin::integer_target;
use crate::expr::term::builtin::operands;
use crate::ty::data::KvTypes;

impl Codegen {
    /// Returns a row closure's domain guard over `exprs`, or `None` when
    /// none of them evaluates a partial function outside a domain its
    /// literals already establish. Each variable reads from the row
    /// pattern's `fields`.
    pub(crate) fn row_guard<'a>(
        &mut self,
        exprs: impl IntoIterator<Item = &'a ArithmeticArgument>,
        fields: &[Ident],
        string_intern: bool,
        input_type: &KvTypes,
    ) -> Result<Option<TokenStream>, CodegenError> {
        self.guard(
            exprs,
            string_intern,
            (input_type, None),
            &row_variable(fields, string_intern, input_type),
        )
    }

    /// Returns a key-value closure's domain guard over `exprs`, as
    /// [`Self::row_guard`] does. Each variable reads from the `(k, v)`
    /// parameters; a join argument reads the surviving side of an
    /// antijoin, whose key both sides share.
    pub(crate) fn kv_guard<'a>(
        &mut self,
        exprs: impl IntoIterator<Item = &'a ArithmeticArgument>,
        string_intern: bool,
        input_type: &KvTypes,
    ) -> Result<Option<TokenStream>, CodegenError> {
        self.guard(
            exprs,
            string_intern,
            (input_type, Some(input_type)),
            &kv_variable(string_intern, input_type),
        )
    }

    /// Returns a join closure's domain guard over `exprs`, as
    /// [`Self::row_guard`] does. Each variable reads from the
    /// `(k, lv, rv)` bindings.
    pub(crate) fn join_guard<'a>(
        &mut self,
        exprs: impl IntoIterator<Item = &'a ArithmeticArgument>,
        string_intern: bool,
        left_type: &KvTypes,
        right_type: &KvTypes,
    ) -> Result<Option<TokenStream>, CodegenError> {
        self.guard(
            exprs,
            string_intern,
            (left_type, Some(right_type)),
            &join_variable(string_intern, left_type, right_type),
        )
    }

    /// Returns every check `exprs` need, joined with `&&`, or `None` when
    /// there is none. A check comes after the checks of the expressions
    /// inside it, so `&&` reaches `x / (y / z)`'s `y / z != 0` only once
    /// `z != 0` holds; a repeated check keeps its first place, which its
    /// own inner checks already precede.
    fn guard<'a, F>(
        &mut self,
        exprs: impl IntoIterator<Item = &'a ArithmeticArgument>,
        string_intern: bool,
        types: (&KvTypes, Option<&KvTypes>),
        resolve_var: &F,
    ) -> Result<Option<TokenStream>, CodegenError>
    where
        F: Fn(&TransformationArgument) -> Result<TokenStream, CodegenError>,
    {
        let mut checks = Vec::new();
        for expr in exprs {
            self.arithmetic_checks(expr, string_intern, types, resolve_var, &mut checks)?;
        }
        let mut seen = HashSet::default();
        checks.retain(|check| seen.insert(check.to_string()));
        Ok((!checks.is_empty()).then(|| quote! { #( #checks )&&* }))
    }

    /// Appends the checks of `expr`'s factors and of its partial steps to
    /// `checks`. A step's check reads the value of the steps before it,
    /// which their own checks, appended first, have shown to exist.
    fn arithmetic_checks<F>(
        &mut self,
        expr: &ArithmeticArgument,
        string_intern: bool,
        types: (&KvTypes, Option<&KvTypes>),
        resolve_var: &F,
        checks: &mut Vec<TokenStream>,
    ) -> Result<(), CodegenError>
    where
        F: Fn(&TransformationArgument) -> Result<TokenStream, CodegenError>,
    {
        self.factor_checks(expr.init(), string_intern, types, resolve_var, checks)?;
        for (step, (op, factor)) in expr.rest().iter().enumerate() {
            self.factor_checks(factor, string_intern, types, resolve_var, checks)?;
            let Some(checked) = checked_function(op) else {
                continue;
            };
            // Every factor of an expression has its type, so each
            // step's operands have the expression's.
            if !self.infer_expr_type(expr, types.0, types.1)?.is_integer() {
                continue;
            }
            let literal = match factor {
                FactorArgument::Const(c) => c.text().parse::<i128>().ok(),
                _ => None,
            };
            let divides = matches!(op, ArithmeticOperator::Divide | ArithmeticOperator::Modulo);
            match (divides, literal) {
                (true, Some(0)) => {
                    checks.push(quote! { false });
                    continue;
                }
                // Only `MIN / -1` leaves the type under a nonzero
                // divisor, and no remainder does.
                (true, Some(divisor)) if divisor != -1 || *op == ArithmeticOperator::Modulo => {
                    continue;
                }
                (true, None) if *op == ArithmeticOperator::Modulo => {
                    let divisor = self.factor_to_token(factor, string_intern, resolve_var)?;
                    checks.push(quote! { #divisor != 0 });
                    continue;
                }
                (true | false, _) => {}
            }
            let before = ArithmeticArgument {
                init: expr.init().clone(),
                rest: expr.rest()[..step].to_vec(),
            };
            let lhs = self.arithmetic_to_argument(&before, string_intern, resolve_var)?;
            let rhs = self.factor_to_argument(factor, string_intern, resolve_var)?;
            checks.push(quote! { ::flowlog_runtime::arith::#checked(#lhs, #rhs).is_some() });
        }
        Ok(())
    }

    /// Appends the checks `factor` needs to `checks`: its operands', then a
    /// partial built-in's own.
    fn factor_checks<F>(
        &mut self,
        factor: &FactorArgument,
        string_intern: bool,
        types: (&KvTypes, Option<&KvTypes>),
        resolve_var: &F,
        checks: &mut Vec<TokenStream>,
    ) -> Result<(), CodegenError>
    where
        F: Fn(&TransformationArgument) -> Result<TokenStream, CodegenError>,
    {
        match factor {
            FactorArgument::Var(_) | FactorArgument::Const(_) => Ok(()),
            FactorArgument::Group(inner) | FactorArgument::TupleProj { tuple: inner, .. } => {
                self.arithmetic_checks(inner, string_intern, types, resolve_var, checks)
            }
            FactorArgument::Tuple { fields: args } | FactorArgument::FnCall { args, .. } => {
                for arg in args {
                    self.arithmetic_checks(arg, string_intern, types, resolve_var, checks)?;
                }
                Ok(())
            }
            FactorArgument::Builtin { op, args } => {
                for arg in args {
                    self.arithmetic_checks(arg, string_intern, types, resolve_var, checks)?;
                }
                if let Some(check) =
                    self.builtin_check(*op, args, string_intern, types, resolve_var)?
                {
                    checks.push(check);
                }
                Ok(())
            }
        }
    }

    /// Returns the test that a built-in call's arguments lie in its
    /// domain, or `None` for a total built-in or for literal arguments
    /// already inside the domain.
    fn builtin_check<F>(
        &mut self,
        op: BuiltinOperator,
        args: &[ArithmeticArgument],
        string_intern: bool,
        types: (&KvTypes, Option<&KvTypes>),
        resolve_var: &F,
    ) -> Result<Option<TokenStream>, CodegenError>
    where
        F: Fn(&TransformationArgument) -> Result<TokenStream, CodegenError>,
    {
        match op {
            BuiltinOperator::ToFloat => {
                let [value] = operands(op, args)?;
                // A number always has a float; only a string may spell none.
                if self.infer_expr_type(value, types.0, types.1)? != DataType::String {
                    return Ok(None);
                }
                let value = self.arithmetic_to_argument(value, string_intern, resolve_var)?;
                Ok(Some(quote! {
                    ::flowlog_runtime::builtin::ToFloat::to_float_defined(&(#value))
                }))
            }
            BuiltinOperator::Ftoi => {
                let [value] = operands(op, args)?;
                let value = self.arithmetic_to_argument(value, string_intern, resolve_var)?;
                Ok(Some(
                    quote! { ::flowlog_runtime::builtin::Ftoi::ftoi_defined(#value) },
                ))
            }
            BuiltinOperator::ToInt8
            | BuiltinOperator::ToInt16
            | BuiltinOperator::ToInt32
            | BuiltinOperator::ToInt64
            | BuiltinOperator::ToUInt8
            | BuiltinOperator::ToUInt16
            | BuiltinOperator::ToUInt32
            | BuiltinOperator::ToUInt64 => {
                let [value] = operands(op, args)?;
                // A target that holds every value of the operand's type
                // converts them all.
                let from = self.infer_expr_type(value, types.0, types.1)?;
                if op.ret_type().is_some_and(|to| holds_every(&to, &from)) {
                    return Ok(None);
                }
                let target = integer_target(op)?;
                let value = self.arithmetic_to_argument(value, string_intern, resolve_var)?;
                Ok(Some(quote! {
                    ::flowlog_runtime::builtin::integer_defined::<#target, _>(#value)
                }))
            }
            BuiltinOperator::ToNumber => {
                let [s] = operands(op, args)?;
                if number_literal(s) {
                    return Ok(None);
                }
                let s = self.arithmetic_to_token(s, string_intern, resolve_var)?;
                let s = as_str(&s, string_intern);
                Ok(Some(
                    quote! { ::flowlog_runtime::builtin::to_number_defined(#s) },
                ))
            }
            BuiltinOperator::Substr => {
                let [s, start, len] = operands(op, args)?;
                // Any text has a slice from its first character.
                if index_literal(start) == Some(0) && index_literal(len).is_some() {
                    return Ok(None);
                }
                let s = self.arithmetic_to_token(s, string_intern, resolve_var)?;
                let s = as_str(&s, string_intern);
                let start = self.arithmetic_to_argument(start, string_intern, resolve_var)?;
                let len = self.arithmetic_to_argument(len, string_intern, resolve_var)?;
                Ok(Some(
                    quote! { ::flowlog_runtime::builtin::substr_defined(#s, #start, #len) },
                ))
            }
            BuiltinOperator::Strlen
            | BuiltinOperator::Ord
            | BuiltinOperator::ToString
            | BuiltinOperator::Cat
            | BuiltinOperator::Hash
            | BuiltinOperator::Min
            | BuiltinOperator::Max
            | BuiltinOperator::Hash128
            | BuiltinOperator::IdWith
            | BuiltinOperator::IdLow => Ok(None),
        }
    }
}

/// Returns `true` if the integer type `to` holds every value of the
/// integer type `from`. `false` where either is no integer type.
fn holds_every(to: &DataType, from: &DataType) -> bool {
    // The bits of a type's values and whether they are signed.
    let shape = |ty: &DataType| match ty {
        DataType::Int8 => Some((8, true)),
        DataType::Int16 => Some((16, true)),
        DataType::Int32 => Some((32, true)),
        DataType::Int64 => Some((64, true)),
        DataType::UInt8 => Some((8, false)),
        DataType::UInt16 => Some((16, false)),
        DataType::UInt32 => Some((32, false)),
        DataType::UInt64 => Some((64, false)),
        _ => None,
    };
    match (shape(to), shape(from)) {
        (Some((to_bits, to_signed)), Some((from_bits, from_signed))) => {
            if to_signed == from_signed {
                to_bits >= from_bits
            } else {
                // An unsigned type holds no negative number, and a signed
                // one needs a bit more than the unsigned it holds.
                to_signed && to_bits > from_bits
            }
        }
        _ => false,
    }
}

/// Returns the name of `flowlog_runtime::arith`'s function answering
/// whether `op` has a value on integers, or `None` for a total operator.
fn checked_function(op: &ArithmeticOperator) -> Option<Ident> {
    let name = match op {
        ArithmeticOperator::Plus => "checked_add",
        ArithmeticOperator::Minus => "checked_sub",
        ArithmeticOperator::Multiply => "checked_mul",
        ArithmeticOperator::Divide => "checked_div",
        ArithmeticOperator::Modulo => "checked_rem",
        ArithmeticOperator::Power => "checked_pow",
        ArithmeticOperator::ShiftLeft => "checked_bshl",
        ArithmeticOperator::BitAnd
        | ArithmeticOperator::BitOr
        | ArithmeticOperator::BitXor
        | ArithmeticOperator::ShiftRight
        | ArithmeticOperator::ShiftRightUnsigned => return None,
    };
    Some(Ident::new(name, proc_macro2::Span::call_site()))
}

/// Returns both sides of every comparison in `compares`, the expressions
/// a step evaluates to filter.
pub(crate) fn compare_operands(
    compares: &[ComparisonExprArgument],
) -> impl Iterator<Item = &ArithmeticArgument> {
    compares.iter().flat_map(|c| [c.left(), c.right()])
}

/// Returns `true` if `arg` is a bare string literal inside `to_number`'s
/// domain, which `flowlog_runtime::builtin::to_number_defined` defines.
fn number_literal(arg: &ArithmeticArgument) -> bool {
    match arg.init() {
        FactorArgument::Const(c) if arg.rest().is_empty() => {
            c.ty() == &DataType::String && c.text().parse::<i32>().is_ok()
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use flowlog_parser::Constant;
    use flowlog_planner::planner::TransformationArgument::KV;
    use rstest::rstest;

    use super::*;
    use crate::test_harness::codegen;

    /// The value column `v.<idx>` of a key-value closure.
    fn value(idx: usize) -> FactorArgument {
        FactorArgument::Var(KV((false, idx)))
    }

    fn literal(ty: DataType, text: &str) -> FactorArgument {
        FactorArgument::Const(Constant::new(ty, text))
    }

    fn expr(
        init: FactorArgument,
        rest: Vec<(ArithmeticOperator, FactorArgument)>,
    ) -> ArithmeticArgument {
        ArithmeticArgument { init, rest }
    }

    fn builtin(op: BuiltinOperator, args: Vec<FactorArgument>) -> FactorArgument {
        FactorArgument::Builtin {
            op,
            args: args.into_iter().map(|arg| expr(arg, Vec::new())).collect(),
        }
    }

    /// The guard of `exprs` in a key-value closure over three `int32`
    /// values, a string, and a float, rendered.
    fn guard_of(exprs: &[ArithmeticArgument]) -> Option<String> {
        let input_type: KvTypes = (
            Vec::new(),
            vec![
                DataType::Int32,
                DataType::Int32,
                DataType::Int32,
                DataType::String,
                DataType::Float64,
            ],
        );
        codegen("")
            .kv_guard(exprs, false, &input_type)
            .expect("guard")
            .map(|guard| guard.to_string())
    }

    fn tokens(guard: TokenStream) -> Option<String> {
        Some(guard.to_string())
    }

    /// A quotient is tested whole, as a zero divisor and `MIN / -1` both
    /// leave it without a value; a remainder only lacks one for a zero
    /// divisor.
    // Cases: operator, guard.
    #[rstest]
    #[case::divide(
        ArithmeticOperator::Divide,
        quote! { ::flowlog_runtime::arith::checked_div(v.0, v.1).is_some() }
    )]
    #[case::modulo(ArithmeticOperator::Modulo, quote! { v.1 != 0 })]
    fn an_integer_division_is_tested(#[case] op: ArithmeticOperator, #[case] guard: TokenStream) {
        let quotient = expr(value(0), vec![(op, value(1))]);
        assert_eq!(guard_of(&[quotient]), tokens(guard));
    }

    /// Each integer operator whose result can leave the type is tested
    /// by the runtime's function for it.
    // Cases: operator, function.
    #[rstest]
    #[case::plus(ArithmeticOperator::Plus, "checked_add")]
    #[case::minus(ArithmeticOperator::Minus, "checked_sub")]
    #[case::multiply(ArithmeticOperator::Multiply, "checked_mul")]
    #[case::power(ArithmeticOperator::Power, "checked_pow")]
    #[case::shift_left(ArithmeticOperator::ShiftLeft, "checked_bshl")]
    fn an_integer_operator_that_can_overflow_is_tested(
        #[case] op: ArithmeticOperator,
        #[case] function: &str,
    ) {
        let function = Ident::new(function, proc_macro2::Span::call_site());
        let overflowing = expr(value(0), vec![(op, literal(DataType::Int32, "1"))]);
        assert_eq!(
            guard_of(&[overflowing]),
            tokens(quote! { ::flowlog_runtime::arith::#function(v.0, 1i32).is_some() })
        );
    }

    /// A step is tested on the value of the steps before it, after their
    /// own tests, so `&&` never reads a value that does not exist.
    #[test]
    fn a_later_step_is_tested_on_the_steps_before_it() {
        let chain = expr(
            value(0),
            vec![
                (ArithmeticOperator::Plus, value(1)),
                (ArithmeticOperator::Multiply, value(2)),
            ],
        );
        assert_eq!(
            guard_of(&[chain]),
            tokens(quote! {
                ::flowlog_runtime::arith::checked_add(v.0, v.1).is_some()
                    && ::flowlog_runtime::arith::checked_mul(
                        ::flowlog_runtime::arith::add(v.0, v.1),
                        v.2
                    )
                    .is_some()
            })
        );
    }

    /// A literal divisor is decided here: zero is never a divisor, `-1`
    /// leaves `MIN` without a quotient, though not without a remainder,
    /// and any other needs no test.
    // Cases: operator, divisor, guard.
    #[rstest]
    #[case::nonzero(ArithmeticOperator::Divide, "2", None)]
    #[case::negative(ArithmeticOperator::Divide, "-2", None)]
    #[case::minus_one(
        ArithmeticOperator::Divide,
        "-1",
        tokens(quote! { ::flowlog_runtime::arith::checked_div(v.0, -1i32).is_some() })
    )]
    #[case::remainder_by_minus_one(ArithmeticOperator::Modulo, "-1", None)]
    #[case::zero(ArithmeticOperator::Divide, "0", tokens(quote! { false }))]
    #[case::remainder_by_zero(ArithmeticOperator::Modulo, "0", tokens(quote! { false }))]
    fn a_literal_divisor_is_decided_when_generating(
        #[case] op: ArithmeticOperator,
        #[case] divisor: &str,
        #[case] guard: Option<String>,
    ) {
        let quotient = expr(value(0), vec![(op, literal(DataType::Int32, divisor))]);
        assert_eq!(guard_of(&[quotient]), guard);
    }

    /// IEEE arithmetic has a value everywhere, a zero divisor included.
    // Cases: operator.
    #[rstest]
    #[case::divide(ArithmeticOperator::Divide)]
    #[case::plus(ArithmeticOperator::Plus)]
    #[case::power(ArithmeticOperator::Power)]
    fn float_arithmetic_is_not_tested(#[case] op: ArithmeticOperator) {
        let computed = expr(value(4), vec![(op, value(4))]);
        assert_eq!(guard_of(&[computed]), None);
    }

    /// A divisor that divides is tested after its own divisor, so `&&`
    /// never evaluates it on a zero.
    #[test]
    fn an_inner_divisor_is_tested_first() {
        let inner = expr(value(1), vec![(ArithmeticOperator::Divide, value(2))]);
        let quotient = expr(
            value(0),
            vec![(
                ArithmeticOperator::Divide,
                FactorArgument::Group(Box::new(inner)),
            )],
        );
        assert_eq!(
            guard_of(&[quotient]),
            tokens(quote! {
                ::flowlog_runtime::arith::checked_div(v.1, v.2).is_some()
                    && ::flowlog_runtime::arith::checked_div(
                        v.0,
                        ::flowlog_runtime::arith::div(v.1, v.2)
                    )
                    .is_some()
            })
        );
    }

    #[test]
    fn a_check_two_expressions_need_is_made_once() {
        let one = expr(value(0), vec![(ArithmeticOperator::Modulo, value(1))]);
        let other = expr(value(2), vec![(ArithmeticOperator::Modulo, value(1))]);
        assert_eq!(guard_of(&[one, other]), tokens(quote! { v.1 != 0 }));
    }

    #[test]
    fn total_expressions_need_no_guard() {
        let bits = expr(value(0), vec![(ArithmeticOperator::BitAnd, value(1))]);
        let shifted = expr(value(0), vec![(ArithmeticOperator::ShiftRight, value(1))]);
        let length = expr(builtin(BuiltinOperator::Strlen, vec![value(3)]), Vec::new());
        assert_eq!(guard_of(&[bits, shifted, length]), None);
    }

    // Cases: argument, guard.
    #[rstest]
    #[case::column(
        value(3),
        tokens(quote! { ::flowlog_runtime::builtin::to_number_defined(v.3.clone().as_str()) })
    )]
    #[case::number_literal(literal(DataType::String, "-42"), None)]
    #[case::text_literal(
        literal(DataType::String, "x"),
        tokens(quote! { ::flowlog_runtime::builtin::to_number_defined("x".to_string().as_str()) })
    )]
    fn to_number_is_tested_unless_its_literal_parses(
        #[case] arg: FactorArgument,
        #[case] guard: Option<String>,
    ) {
        let number = expr(builtin(BuiltinOperator::ToNumber, vec![arg]), Vec::new());
        assert_eq!(guard_of(&[number]), guard);
    }

    // Cases: start, len, guard.
    #[rstest]
    #[case::columns(
        value(0),
        value(1),
        tokens(quote! { ::flowlog_runtime::builtin::substr_defined(v.3.clone().as_str(), v.0, v.1) })
    )]
    #[case::literal_prefix(literal(DataType::Int32, "0"), literal(DataType::Int32, "2"), None)]
    #[case::literal_start_past_zero(
        literal(DataType::Int32, "1"),
        literal(DataType::Int32, "2"),
        tokens(quote! { ::flowlog_runtime::builtin::substr_defined(v.3.clone().as_str(), 1i32, 2i32) })
    )]
    #[case::negative_literal_start(
        literal(DataType::Int32, "-1"),
        literal(DataType::Int32, "2"),
        tokens(quote! { ::flowlog_runtime::builtin::substr_defined(v.3.clone().as_str(), -1i32, 2i32) })
    )]
    fn substr_is_tested_unless_it_takes_a_literal_prefix(
        #[case] start: FactorArgument,
        #[case] len: FactorArgument,
        #[case] guard: Option<String>,
    ) {
        let slice = expr(
            builtin(BuiltinOperator::Substr, vec![value(3), start, len]),
            Vec::new(),
        );
        assert_eq!(guard_of(&[slice]), guard);
    }

    /// A number always has a float, so `to_float` is tested only on a
    /// string; `ftoi` is tested on any float; `min` and `max` are total.
    // Cases: built-in, argument, guard.
    #[rstest]
    #[case::to_float_of_an_integer(BuiltinOperator::ToFloat, value(0), None)]
    #[case::to_float_of_a_float(BuiltinOperator::ToFloat, value(4), None)]
    #[case::to_float_of_a_string(
        BuiltinOperator::ToFloat,
        value(3),
        tokens(quote! { ::flowlog_runtime::builtin::ToFloat::to_float_defined(&(v.3.clone())) })
    )]
    #[case::ftoi(
        BuiltinOperator::Ftoi,
        value(4),
        tokens(quote! { ::flowlog_runtime::builtin::Ftoi::ftoi_defined(v.4) })
    )]
    fn a_conversion_is_tested_where_it_is_partial(
        #[case] op: BuiltinOperator,
        #[case] arg: FactorArgument,
        #[case] guard: Option<String>,
    ) {
        let converted = expr(builtin(op, vec![arg]), Vec::new());
        assert_eq!(guard_of(&[converted]), guard);
    }

    /// An integer conversion is tested where its target leaves out a value
    /// of the operand's type, an `int32` here, and nowhere else.
    // Cases: built-in, guard.
    #[rstest]
    #[case::narrower(
        BuiltinOperator::ToInt8,
        tokens(quote! { ::flowlog_runtime::builtin::integer_defined::<i8, _>(v.0) })
    )]
    #[case::unsigned_of_its_width(
        BuiltinOperator::ToUInt32,
        tokens(quote! { ::flowlog_runtime::builtin::integer_defined::<u32, _>(v.0) })
    )]
    #[case::wider_unsigned(
        BuiltinOperator::ToUInt64,
        tokens(quote! { ::flowlog_runtime::builtin::integer_defined::<u64, _>(v.0) })
    )]
    #[case::its_own(BuiltinOperator::ToInt32, None)]
    #[case::wider(BuiltinOperator::ToInt64, None)]
    fn an_integer_conversion_is_tested_where_its_target_is_no_wider(
        #[case] op: BuiltinOperator,
        #[case] guard: Option<String>,
    ) {
        let converted = expr(builtin(op, vec![value(0)]), Vec::new());
        assert_eq!(guard_of(&[converted]), guard);
    }

    // Cases: target, operand's type, whether the target holds every value.
    #[rstest]
    #[case::same(DataType::Int16, DataType::Int16, true)]
    #[case::wider_signed(DataType::Int64, DataType::Int8, true)]
    #[case::narrower_signed(DataType::Int8, DataType::Int64, false)]
    #[case::wider_unsigned(DataType::UInt32, DataType::UInt16, true)]
    #[case::signed_of_a_narrower_unsigned(DataType::Int64, DataType::UInt32, true)]
    #[case::signed_of_an_unsigned_of_its_width(DataType::Int32, DataType::UInt32, false)]
    #[case::unsigned_of_a_signed(DataType::UInt64, DataType::Int8, false)]
    #[case::no_integer(DataType::Int64, DataType::Float64, false)]
    fn a_type_holds_every_value_of_a_narrower_one_of_its_sign_or_none(
        #[case] to: DataType,
        #[case] from: DataType,
        #[case] holds: bool,
    ) {
        assert_eq!(holds_every(&to, &from), holds);
    }

    #[test]
    fn an_extremum_needs_no_guard_of_its_own() {
        let greatest = expr(
            builtin(BuiltinOperator::Max, vec![value(0), value(1)]),
            Vec::new(),
        );
        assert_eq!(guard_of(&[greatest]), None);
        // Its operands' checks are still made.
        let quotient = expr(value(0), vec![(ArithmeticOperator::Divide, value(1))]);
        let least = expr(
            builtin(
                BuiltinOperator::Min,
                vec![FactorArgument::Group(Box::new(quotient)), value(2)],
            ),
            Vec::new(),
        );
        assert_eq!(
            guard_of(&[least]),
            tokens(quote! { ::flowlog_runtime::arith::checked_div(v.0, v.1).is_some() })
        );
    }

    /// A divisor computed by `to_number` is tested only after its text is.
    #[test]
    fn a_built_in_inside_a_divisor_is_tested_first() {
        let number = builtin(BuiltinOperator::ToNumber, vec![value(3)]);
        let quotient = expr(value(0), vec![(ArithmeticOperator::Divide, number)]);
        assert_eq!(
            guard_of(&[quotient]),
            tokens(quote! {
                ::flowlog_runtime::builtin::to_number_defined(v.3.clone().as_str())
                    && ::flowlog_runtime::arith::checked_div(
                        v.0,
                        v.3.clone().as_str().parse::<i32>().unwrap_or(0)
                    )
                    .is_some()
            })
        );
    }
}
