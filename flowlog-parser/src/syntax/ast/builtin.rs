//! Built-in value functions for FlowLog Datalog programs.
//!
//! - [`BuiltinOperator`]: the intrinsic operators (`strlen`, `substr`,
//!   `ord`, `to_string`, `to_number`, `cat`, `hash`, `min`, `max`,
//!   `to_float`, `ftoi`, `to_int8` to `to_uint64`, `hash128`, `id_with`,
//!   `id_low`).
//! - [`BuiltinCall`]: an operator applied to argument expressions.

use std::fmt;

use educe::Educe;
use flowlog_common::Span;

use super::Arithmetic;
use super::Variable;
use crate::error::ParseError;
use crate::types::DataType;

/// Built-in operator kinds; one per reserved keyword in `grammar.pest`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub enum BuiltinOperator {
    /// `strlen(s) -> int32`: character count.
    Strlen,
    /// `substr(s, start, len) -> string`: character-indexed slice; partial,
    /// over the domain `flowlog_runtime::builtin::substr_defined` gives.
    Substr,
    /// `ord(s) -> int32`: Souffle symbol ordinal; requires `--str-intern`.
    Ord,
    /// `to_string(n) -> string`: renders any numeric or bool scalar.
    ToString,
    /// `to_number(s) -> int32`: `s` read as a number; partial, over the
    /// domain `flowlog_runtime::builtin::to_number_defined` gives.
    ToNumber,
    /// `cat(a, b) -> string`: binary string concatenation.
    Cat,
    /// `hash(v1, ..., vn) -> uint64`: an id of the values, one or more of
    /// any scalar type, that every engine computes alike, as
    /// `flowlog_runtime::hash` specifies it.
    Hash,
    /// `min(a, b, ...) -> T`: the least of two or more numbers of one
    /// type `T`.
    Min,
    /// `max(a, b, ...) -> T`: the greatest of two or more numbers of one
    /// type `T`.
    Max,
    /// `to_float(v) -> f64`: the nearest float to a number of any type,
    /// or the float a string spells; partial on strings, over the domain
    /// `flowlog_runtime::builtin::float_of_text` gives.
    ToFloat,
    /// `ftoi(x) -> int32`: a float with its fraction dropped; partial,
    /// over the domain `flowlog_runtime::builtin::Ftoi` gives.
    Ftoi,
    /// `to_int8(n) -> int8`: an integer of any type as an `int8`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToInt8,
    /// `to_int16(n) -> int16`: an integer of any type as an `int16`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToInt16,
    /// `to_int32(n) -> int32`: an integer of any type as an `int32`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToInt32,
    /// `to_int64(n) -> int64`: an integer of any type as an `int64`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToInt64,
    /// `to_uint8(n) -> uint8`: an integer of any type as an `uint8`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToUInt8,
    /// `to_uint16(n) -> uint16`: an integer of any type as an `uint16`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToUInt16,
    /// `to_uint32(n) -> uint32`: an integer of any type as an `uint32`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToUInt32,
    /// `to_uint64(n) -> uint64`: an integer of any type as an `uint64`; partial,
    /// over the domain `flowlog_runtime::builtin::integer_defined` gives.
    ToUInt64,
    /// `hash128(v1, ..., vn) -> id128`: a 128-bit id of the values, one
    /// or more of any scalar type, that every engine computes alike, as
    /// `flowlog_runtime::hash` specifies it.
    Hash128,
    /// `id_with(id, width, low) -> id128`: `id` with its low `width` bits
    /// replaced by those of the integer `low`, as
    /// `flowlog_runtime::intern::Id::with` specifies it.
    IdWith,
    /// `id_low(id) -> uint64`: the low 64 bits of an id.
    IdLow,
}

/// How many arguments a built-in takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    Exactly(usize),
    AtLeast(usize),
}

impl Arity {
    /// Returns `true` if a call with `count` arguments has this arity.
    #[must_use]
    pub fn admits(self, count: usize) -> bool {
        match self {
            Arity::Exactly(n) => count == n,
            Arity::AtLeast(n) => count >= n,
        }
    }
}

impl fmt::Display for Arity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Arity::Exactly(n) => write!(f, "{n}"),
            Arity::AtLeast(n) => write!(f, "at least {n}"),
        }
    }
}

impl BuiltinOperator {
    /// Returns `true` if the built-in has no value for some arguments,
    /// those outside the domain `flowlog_runtime::builtin` gives it. A
    /// rule derives no row from a binding that applies one there.
    #[must_use]
    pub fn is_partial(self) -> bool {
        match self {
            BuiltinOperator::Substr
            | BuiltinOperator::ToNumber
            | BuiltinOperator::ToFloat
            | BuiltinOperator::Ftoi
            | BuiltinOperator::ToInt8
            | BuiltinOperator::ToInt16
            | BuiltinOperator::ToInt32
            | BuiltinOperator::ToInt64
            | BuiltinOperator::ToUInt8
            | BuiltinOperator::ToUInt16
            | BuiltinOperator::ToUInt32
            | BuiltinOperator::ToUInt64 => true,
            BuiltinOperator::Strlen
            | BuiltinOperator::Ord
            | BuiltinOperator::ToString
            | BuiltinOperator::Cat
            | BuiltinOperator::Hash
            | BuiltinOperator::Min
            | BuiltinOperator::Max
            | BuiltinOperator::Hash128
            | BuiltinOperator::IdWith
            | BuiltinOperator::IdLow => false,
        }
    }

    /// Surface keyword used in `.dl` source; matches the grammar token.
    #[must_use]
    pub fn keyword(self) -> &'static str {
        match self {
            BuiltinOperator::Strlen => "strlen",
            BuiltinOperator::Substr => "substr",
            BuiltinOperator::Ord => "ord",
            BuiltinOperator::ToString => "to_string",
            BuiltinOperator::ToNumber => "to_number",
            BuiltinOperator::Cat => "cat",
            BuiltinOperator::Hash => "hash",
            BuiltinOperator::Min => "min",
            BuiltinOperator::Max => "max",
            BuiltinOperator::ToFloat => "to_float",
            BuiltinOperator::Ftoi => "ftoi",
            BuiltinOperator::ToInt8 => "to_int8",
            BuiltinOperator::ToInt16 => "to_int16",
            BuiltinOperator::ToInt32 => "to_int32",
            BuiltinOperator::ToInt64 => "to_int64",
            BuiltinOperator::ToUInt8 => "to_uint8",
            BuiltinOperator::ToUInt16 => "to_uint16",
            BuiltinOperator::ToUInt32 => "to_uint32",
            BuiltinOperator::ToUInt64 => "to_uint64",
            BuiltinOperator::Hash128 => "hash128",
            BuiltinOperator::IdWith => "id_with",
            BuiltinOperator::IdLow => "id_low",
        }
    }

    /// Resolve a built-in by its surface keyword. This is the reserved-name
    /// lookup that distinguishes a built-in call from a UDF call when parsing
    /// a unified `call_expr` (any `name(args)`). A name that is not a built-in
    /// resolves to a UDF, which the typechecker validates against `.extern fn`.
    /// `min` and `max` are keywords, which no `call_expr` names: the grammar
    /// gives their calls a rule of their own (`extremum_call`).
    #[must_use]
    pub(crate) fn from_keyword(name: &str) -> Option<Self> {
        const VALUE_BUILTINS: [BuiltinOperator; 22] = [
            BuiltinOperator::Strlen,
            BuiltinOperator::Substr,
            BuiltinOperator::Ord,
            BuiltinOperator::ToString,
            BuiltinOperator::ToNumber,
            BuiltinOperator::Cat,
            BuiltinOperator::Hash,
            BuiltinOperator::Min,
            BuiltinOperator::Max,
            BuiltinOperator::ToFloat,
            BuiltinOperator::Ftoi,
            BuiltinOperator::ToInt8,
            BuiltinOperator::ToInt16,
            BuiltinOperator::ToInt32,
            BuiltinOperator::ToInt64,
            BuiltinOperator::ToUInt8,
            BuiltinOperator::ToUInt16,
            BuiltinOperator::ToUInt32,
            BuiltinOperator::ToUInt64,
            BuiltinOperator::Hash128,
            BuiltinOperator::IdWith,
            BuiltinOperator::IdLow,
        ];
        VALUE_BUILTINS.into_iter().find(|op| op.keyword() == name)
    }

    /// The number of arguments a call takes. Derived from
    /// [`Self::param_allowed_types`] so both stay in sync: a variadic
    /// built-in takes its last parameter once or more.
    #[must_use]
    pub fn arity(self) -> Arity {
        let params = self.param_allowed_types().len();
        match self {
            BuiltinOperator::Hash
            | BuiltinOperator::Hash128
            | BuiltinOperator::Min
            | BuiltinOperator::Max => Arity::AtLeast(params),
            BuiltinOperator::Strlen
            | BuiltinOperator::Substr
            | BuiltinOperator::Ord
            | BuiltinOperator::ToString
            | BuiltinOperator::ToNumber
            | BuiltinOperator::Cat
            | BuiltinOperator::ToFloat
            | BuiltinOperator::Ftoi
            | BuiltinOperator::ToInt8
            | BuiltinOperator::ToInt16
            | BuiltinOperator::ToInt32
            | BuiltinOperator::ToInt64
            | BuiltinOperator::ToUInt8
            | BuiltinOperator::ToUInt16
            | BuiltinOperator::ToUInt32
            | BuiltinOperator::ToUInt64
            | BuiltinOperator::IdWith
            | BuiltinOperator::IdLow => Arity::Exactly(params),
        }
    }

    /// The types argument `index` of a call accepts, or `None` past the
    /// last argument a call can take.
    #[must_use]
    pub fn param_types(self, index: usize) -> Option<&'static [DataType]> {
        let params = self.param_allowed_types();
        match self.arity() {
            Arity::AtLeast(_) => params.get(index).or_else(|| params.last()).copied(),
            Arity::Exactly(_) => params.get(index).copied(),
        }
    }

    /// The set of types each parameter accepts, in argument order. An
    /// argument is valid if its type is in the set; a multi-element set is
    /// a polymorphic parameter (e.g. `to_string` over any numeric or bool
    /// scalar). A variadic built-in's last parameter takes every argument
    /// from its position on.
    #[must_use]
    pub fn param_allowed_types(self) -> &'static [&'static [DataType]] {
        const TO_STRING_INPUTS: &[DataType] = &[
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
            DataType::Bool,
        ];
        const HASH_INPUTS: &[DataType] = &[
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
            DataType::String,
            DataType::Bool,
        ];
        // An id among a 128-bit id's values is how a value holding another
        // is given its own id.
        const HASH128_INPUTS: &[DataType] = &[
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
            DataType::String,
            DataType::Bool,
            DataType::Id128,
        ];
        const INTEGERS: &[DataType] = &[
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
        ];
        const NUMBERS: &[DataType] = &[
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
        ];
        const TO_FLOAT_INPUTS: &[DataType] = &[
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
            DataType::String,
        ];
        match self {
            BuiltinOperator::Strlen => &[&[DataType::String]],
            BuiltinOperator::Substr => {
                &[&[DataType::String], &[DataType::Int32], &[DataType::Int32]]
            }
            BuiltinOperator::Ord => &[&[DataType::String]],
            BuiltinOperator::ToString => &[TO_STRING_INPUTS],
            BuiltinOperator::ToNumber => &[&[DataType::String]],
            BuiltinOperator::Cat => &[&[DataType::String], &[DataType::String]],
            BuiltinOperator::Hash => &[HASH_INPUTS],
            BuiltinOperator::Min | BuiltinOperator::Max => &[NUMBERS, NUMBERS],
            BuiltinOperator::ToFloat => &[TO_FLOAT_INPUTS],
            BuiltinOperator::Ftoi => &[&[DataType::Float32, DataType::Float64]],
            BuiltinOperator::ToInt8
            | BuiltinOperator::ToInt16
            | BuiltinOperator::ToInt32
            | BuiltinOperator::ToInt64
            | BuiltinOperator::ToUInt8
            | BuiltinOperator::ToUInt16
            | BuiltinOperator::ToUInt32
            | BuiltinOperator::ToUInt64 => &[INTEGERS],
            BuiltinOperator::Hash128 => &[HASH128_INPUTS],
            BuiltinOperator::IdWith => &[&[DataType::Id128], INTEGERS, INTEGERS],
            BuiltinOperator::IdLow => &[&[DataType::Id128]],
        }
    }

    /// The type a call answers, or `None` for a built-in that answers a
    /// value of its operands' one type (`min`, `max`).
    #[must_use]
    pub fn ret_type(self) -> Option<DataType> {
        match self {
            BuiltinOperator::Strlen
            | BuiltinOperator::Ord
            | BuiltinOperator::ToNumber
            | BuiltinOperator::Ftoi
            | BuiltinOperator::ToInt32 => Some(DataType::Int32),
            BuiltinOperator::ToInt8 => Some(DataType::Int8),
            BuiltinOperator::ToInt16 => Some(DataType::Int16),
            BuiltinOperator::ToInt64 => Some(DataType::Int64),
            BuiltinOperator::ToUInt8 => Some(DataType::UInt8),
            BuiltinOperator::ToUInt16 => Some(DataType::UInt16),
            BuiltinOperator::ToUInt32 => Some(DataType::UInt32),
            BuiltinOperator::Substr | BuiltinOperator::ToString | BuiltinOperator::Cat => {
                Some(DataType::String)
            }
            BuiltinOperator::Hash | BuiltinOperator::IdLow | BuiltinOperator::ToUInt64 => {
                Some(DataType::UInt64)
            }
            BuiltinOperator::Hash128 | BuiltinOperator::IdWith => Some(DataType::Id128),
            BuiltinOperator::ToFloat => Some(DataType::Float64),
            BuiltinOperator::Min | BuiltinOperator::Max => None,
        }
    }
}

impl fmt::Display for BuiltinOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

/// A built-in function call site: operator + argument expressions.
#[derive(Debug, Clone, Educe)]
#[educe(PartialEq, Eq, Hash)]
pub struct BuiltinCall {
    op: BuiltinOperator,
    args: Vec<Arithmetic>,
    #[educe(PartialEq(ignore), Hash(ignore))]
    span: Span,
}

impl BuiltinCall {
    /// Build a value built-in call from an already-resolved operator and
    /// argument list (the unified `call_expr` parser resolves the name via
    /// [`BuiltinOperator::from_keyword`] first). Enforces per-op arity.
    pub(crate) fn new(
        op: BuiltinOperator,
        args: Vec<Arithmetic>,
        span: Span,
    ) -> Result<Self, ParseError> {
        if !op.arity().admits(args.len()) {
            return Err(ParseError::BuiltinArity {
                span,
                op: op.keyword(),
                expected: op.arity(),
                found: args.len(),
            });
        }
        Ok(Self { op, args, span })
    }

    /// The operator being called.
    #[must_use]
    #[inline]
    pub fn op(&self) -> BuiltinOperator {
        self.op
    }

    /// Argument expressions, in source order.
    #[must_use]
    #[inline]
    pub fn args(&self) -> &[Arithmetic] {
        &self.args
    }

    #[inline]
    pub(crate) fn args_mut(&mut self) -> &mut [Arithmetic] {
        &mut self.args
    }

    /// Source location this call was parsed from.
    #[must_use]
    #[inline]
    pub fn span(&self) -> Span {
        self.span
    }

    /// Variables appearing in the argument expressions.
    #[must_use]
    pub fn vars(&self) -> Vec<&Variable> {
        self.args.iter().flat_map(|a| a.vars()).collect()
    }
}

impl fmt::Display for BuiltinCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let args = self
            .args
            .iter()
            .map(|a| a.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "{}({})", self.op, args)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    /// `n` placeholder argument expressions (`a0`, `a1`, ...), for arity
    /// checks and Display.
    fn args(n: usize) -> Vec<Arithmetic> {
        (0..n).map(|i| Arithmetic::var(format!("a{i}"))).collect()
    }

    /// Every keyword resolves back to its own operator: `from_keyword` and
    /// `keyword` are inverses over the built-in set.
    #[rstest]
    #[case(BuiltinOperator::Strlen)]
    #[case(BuiltinOperator::Substr)]
    #[case(BuiltinOperator::Ord)]
    #[case(BuiltinOperator::ToString)]
    #[case(BuiltinOperator::ToNumber)]
    #[case(BuiltinOperator::Cat)]
    #[case(BuiltinOperator::Hash)]
    #[case(BuiltinOperator::Min)]
    #[case(BuiltinOperator::Max)]
    #[case(BuiltinOperator::ToFloat)]
    #[case(BuiltinOperator::Ftoi)]
    #[case(BuiltinOperator::ToInt8)]
    #[case(BuiltinOperator::ToInt16)]
    #[case(BuiltinOperator::ToInt32)]
    #[case(BuiltinOperator::ToInt64)]
    #[case(BuiltinOperator::ToUInt8)]
    #[case(BuiltinOperator::ToUInt16)]
    #[case(BuiltinOperator::ToUInt32)]
    #[case(BuiltinOperator::ToUInt64)]
    #[case(BuiltinOperator::Hash128)]
    #[case(BuiltinOperator::IdWith)]
    #[case(BuiltinOperator::IdLow)]
    fn keyword_round_trips_through_from_keyword(#[case] op: BuiltinOperator) {
        assert_eq!(BuiltinOperator::from_keyword(op.keyword()), Some(op));
    }

    /// A name that merely contains a keyword is not a built-in: calls share
    /// one `call_expr` rule, so name resolution (not the grammar) draws the
    /// boundary and an unmatched name falls through to a UDF.
    #[test]
    fn from_keyword_rejects_non_builtins() {
        assert!(BuiltinOperator::from_keyword("strlen_foo").is_none());
        assert!(BuiltinOperator::from_keyword("f").is_none());
    }

    /// Per-op signature: keyword, arity, and return type, bundled in one
    /// row per op so the three tables cannot drift apart.
    #[rstest]
    #[case(
        BuiltinOperator::Strlen,
        "strlen",
        Arity::Exactly(1),
        Some(DataType::Int32)
    )]
    #[case(
        BuiltinOperator::Substr,
        "substr",
        Arity::Exactly(3),
        Some(DataType::String)
    )]
    #[case(BuiltinOperator::Ord, "ord", Arity::Exactly(1), Some(DataType::Int32))]
    #[case(
        BuiltinOperator::ToString,
        "to_string",
        Arity::Exactly(1),
        Some(DataType::String)
    )]
    #[case(
        BuiltinOperator::ToNumber,
        "to_number",
        Arity::Exactly(1),
        Some(DataType::Int32)
    )]
    #[case(BuiltinOperator::Cat, "cat", Arity::Exactly(2), Some(DataType::String))]
    #[case(
        BuiltinOperator::Hash,
        "hash",
        Arity::AtLeast(1),
        Some(DataType::UInt64)
    )]
    #[case(BuiltinOperator::Min, "min", Arity::AtLeast(2), None)]
    #[case(BuiltinOperator::Max, "max", Arity::AtLeast(2), None)]
    #[case(
        BuiltinOperator::ToFloat,
        "to_float",
        Arity::Exactly(1),
        Some(DataType::Float64)
    )]
    #[case(
        BuiltinOperator::Ftoi,
        "ftoi",
        Arity::Exactly(1),
        Some(DataType::Int32)
    )]
    #[case(
        BuiltinOperator::ToInt8,
        "to_int8",
        Arity::Exactly(1),
        Some(DataType::Int8)
    )]
    #[case(
        BuiltinOperator::ToInt16,
        "to_int16",
        Arity::Exactly(1),
        Some(DataType::Int16)
    )]
    #[case(
        BuiltinOperator::ToInt32,
        "to_int32",
        Arity::Exactly(1),
        Some(DataType::Int32)
    )]
    #[case(
        BuiltinOperator::ToInt64,
        "to_int64",
        Arity::Exactly(1),
        Some(DataType::Int64)
    )]
    #[case(
        BuiltinOperator::ToUInt8,
        "to_uint8",
        Arity::Exactly(1),
        Some(DataType::UInt8)
    )]
    #[case(
        BuiltinOperator::ToUInt16,
        "to_uint16",
        Arity::Exactly(1),
        Some(DataType::UInt16)
    )]
    #[case(
        BuiltinOperator::ToUInt32,
        "to_uint32",
        Arity::Exactly(1),
        Some(DataType::UInt32)
    )]
    #[case(
        BuiltinOperator::ToUInt64,
        "to_uint64",
        Arity::Exactly(1),
        Some(DataType::UInt64)
    )]
    #[case(
        BuiltinOperator::Hash128,
        "hash128",
        Arity::AtLeast(1),
        Some(DataType::Id128)
    )]
    #[case(
        BuiltinOperator::IdWith,
        "id_with",
        Arity::Exactly(3),
        Some(DataType::Id128)
    )]
    #[case(
        BuiltinOperator::IdLow,
        "id_low",
        Arity::Exactly(1),
        Some(DataType::UInt64)
    )]
    fn operator_signature(
        #[case] op: BuiltinOperator,
        #[case] keyword: &str,
        #[case] arity: Arity,
        #[case] ret: Option<DataType>,
    ) {
        assert_eq!(op.keyword(), keyword);
        assert_eq!(op.arity(), arity);
        assert_eq!(op.ret_type(), ret);
    }

    /// `to_string` takes one polymorphic parameter over numeric and bool
    /// scalars; `string` (a no-op) and tuples (no `Display`) are excluded.
    #[test]
    fn to_string_accepts_numeric_and_bool_scalars() {
        let params = BuiltinOperator::ToString.param_allowed_types();
        assert_eq!(params.len(), 1);
        assert!(params[0].contains(&DataType::Int32));
        assert!(params[0].contains(&DataType::Bool));
        assert!(!params[0].contains(&DataType::String));
    }

    /// Every argument of a `hash` takes any scalar, a string among them,
    /// and a call takes no argument past a fixed built-in's last.
    #[test]
    fn hash_takes_any_scalar_in_every_position() {
        for index in [0, 1, 7] {
            let types = BuiltinOperator::Hash.param_types(index).unwrap();
            assert!(types.contains(&DataType::String));
            assert!(types.contains(&DataType::Float64));
            assert!(!types.iter().any(|t| matches!(t, DataType::FixedTuple(_))));
        }
        assert_eq!(BuiltinOperator::Strlen.param_types(1), None);
    }

    /// A `hash128` takes what a `hash` takes and an id besides, which a
    /// `hash` does not: a 64-bit id of a 128-bit one would only narrow it.
    /// Nothing but an id has low bits to write or read.
    #[test]
    fn ids_are_hashed_into_ids_and_read_by_their_own_built_ins() {
        for index in [0, 1, 7] {
            let types = BuiltinOperator::Hash128.param_types(index).unwrap();
            assert!(types.contains(&DataType::String));
            assert!(types.contains(&DataType::Id128));
        }
        assert!(
            !BuiltinOperator::Hash
                .param_types(0)
                .unwrap()
                .contains(&DataType::Id128)
        );
        assert_eq!(
            BuiltinOperator::IdWith.param_types(0).unwrap(),
            [DataType::Id128]
        );
        for index in [1, 2] {
            let types = BuiltinOperator::IdWith.param_types(index).unwrap();
            assert!(types.contains(&DataType::UInt64));
            assert!(types.contains(&DataType::Int32));
            assert!(!types.contains(&DataType::Id128));
        }
        assert_eq!(
            BuiltinOperator::IdLow.param_types(0).unwrap(),
            [DataType::Id128]
        );
    }

    /// `min` and `max` take numbers alone, and `to_float` a number or a
    /// string: no built-in orders strings or converts a bool.
    #[test]
    fn extrema_take_numbers_and_to_float_a_string_too() {
        for op in [BuiltinOperator::Min, BuiltinOperator::Max] {
            for index in [0, 1, 5] {
                let types = op.param_types(index).unwrap();
                assert!(types.contains(&DataType::Int8));
                assert!(types.contains(&DataType::Float64));
                assert!(!types.contains(&DataType::String));
                assert!(!types.contains(&DataType::Bool));
            }
            assert!(BuiltinCall::new(op, args(1), Span::DUMMY).is_err());
            assert!(BuiltinCall::new(op, args(3), Span::DUMMY).is_ok());
        }
        let types = BuiltinOperator::ToFloat.param_types(0).unwrap();
        assert!(types.contains(&DataType::String));
        assert!(types.contains(&DataType::UInt64));
        assert!(!types.contains(&DataType::Bool));
        assert_eq!(
            BuiltinOperator::Ftoi.param_types(0).unwrap(),
            [DataType::Float32, DataType::Float64]
        );
    }

    /// An integer conversion takes an integer of any type, its own among
    /// them, and nothing else: `to_float` and `ftoi` go between an integer
    /// and a float.
    #[rstest]
    #[case(BuiltinOperator::ToInt8)]
    #[case(BuiltinOperator::ToInt16)]
    #[case(BuiltinOperator::ToInt32)]
    #[case(BuiltinOperator::ToInt64)]
    #[case(BuiltinOperator::ToUInt8)]
    #[case(BuiltinOperator::ToUInt16)]
    #[case(BuiltinOperator::ToUInt32)]
    #[case(BuiltinOperator::ToUInt64)]
    fn an_integer_conversion_takes_any_integer_and_nothing_else(#[case] op: BuiltinOperator) {
        let types = op.param_types(0).unwrap();
        assert_eq!(
            types,
            [
                DataType::Int8,
                DataType::Int16,
                DataType::Int32,
                DataType::Int64,
                DataType::UInt8,
                DataType::UInt16,
                DataType::UInt32,
                DataType::UInt64,
            ]
        );
        assert!(op.is_partial());
        assert_eq!(op.param_types(1), None);
    }

    /// A variadic built-in takes any number of arguments from its least,
    /// and names that least when it gets fewer.
    #[test]
    fn hash_takes_one_argument_or_more() {
        assert!(BuiltinCall::new(BuiltinOperator::Hash, args(1), Span::DUMMY).is_ok());
        assert!(BuiltinCall::new(BuiltinOperator::Hash, args(5), Span::DUMMY).is_ok());
        let error = BuiltinCall::new(BuiltinOperator::Hash, args(0), Span::DUMMY).unwrap_err();
        assert_eq!(
            error.to_string(),
            "built-in `hash` expects at least 1 argument(s) but got 0"
        );
    }

    /// `new` enforces per-op arity, rejecting a mismatch with a user-facing
    /// [`ParseError::BuiltinArity`] that names the op and the counts.
    #[test]
    fn new_enforces_arity() {
        assert!(BuiltinCall::new(BuiltinOperator::Substr, args(3), Span::DUMMY).is_ok());

        match BuiltinCall::new(BuiltinOperator::Strlen, args(2), Span::DUMMY) {
            Err(ParseError::BuiltinArity {
                op,
                expected,
                found,
                ..
            }) => {
                assert_eq!(op, "strlen");
                assert_eq!(expected, Arity::Exactly(1));
                assert_eq!(found, 2);
            }
            other => panic!("expected BuiltinArity, got {other:?}"),
        }
    }

    /// The read accessors expose the call's parts: the operator, the
    /// argument expressions, and the variables collected across them.
    #[test]
    fn accessors_expose_operator_args_and_vars() {
        let call = BuiltinCall::new(BuiltinOperator::Cat, args(2), Span::DUMMY).unwrap();
        assert_eq!(call.op(), BuiltinOperator::Cat);
        assert_eq!(call.args().len(), 2);
        assert_eq!(call.vars(), [&Variable::from("a0"), &Variable::from("a1")]);
    }

    #[test]
    fn display_renders_call_syntax() {
        let call = BuiltinCall::new(BuiltinOperator::Cat, args(2), Span::DUMMY).unwrap();
        assert_eq!(call.to_string(), "cat(a0, a1)");
    }
}
