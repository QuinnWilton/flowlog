//! Arithmetic operators whose semantics FlowLog defines itself, as
//! functions generated code calls: codegen emits one call whatever the
//! operand type, and the trait impls here pick the meaning. Only `band`,
//! `bor`, and `bxor`, which Rust's infix form already gets right, are
//! emitted inline.
//!
//! Integer arithmetic is exact, and partial: `+`, `-`, `*`, `^`, and
//! `bshl` have no value where the result would leave the operand type,
//! `/` none for a zero divisor or for `MIN / -1`, and `%` none for a zero
//! divisor (`MIN % -1` is `0`). [`Checked`] answers `None` there.
//! Generated code tests an operation with it before evaluating, so a rule
//! has no row for a binding whose arithmetic has no value. The plain
//! functions are the ones it then evaluates with: where an operation has
//! a value they answer it, and elsewhere they wrap, whatever the build,
//! but for `div` and `rem`, which panic on a zero divisor. `/` and `%`
//! truncate toward zero. Float arithmetic is IEEE and total, a zero
//! divisor included, with one zero: `-0` and `0` are one value to every
//! comparison, so a float column holds `0` only ([`OneZero`]), and every
//! float operation here answers `0` where IEEE answers `-0`. An operand is
//! a column's value, so no operation meets a `-0` either.
//!
//! The shifts and `^` follow Souffle but for that. A shift count is
//! masked to the operand width (`1 bshl 64` is `1 bshl 0` on 64 bits).
//! `bshl` has a value where shifting back gives the operand again, that
//! is where `x * 2^count` fits the type; `bshr` extends the sign of a
//! signed operand and `bshru` fills with zeros, both total; on unsigned
//! operands they agree. Under a negative exponent integer `^` truncates
//! toward zero as Souffle's `pow` in `double` does: the result is `0`
//! unless the base is `1` or `-1`. Float `^` is `powf`.

use ordered_float::OrderedFloat;

/// Integer operand of the shift operators. The count has the operand's
/// own type, as the typechecker requires both sides to agree.
pub trait Shift: Copy {
    /// `self << count`, the count masked to the operand width.
    fn bshl(self, count: Self) -> Self;
    /// `self >> count` keeping the sign, the count masked to the width.
    fn bshr(self, count: Self) -> Self;
    /// `self >> count` filling with zeros, the count masked to the width.
    fn bshru(self, count: Self) -> Self;
}

/// Numeric operand of `+`, `-`, `*`, `/`, and `%`.
///
/// Rust's infix `+` wraps only where overflow checks are off, which the
/// crate a program is built into decides, and its `/` panics on
/// `MIN / -1`, so integers wrap explicitly here instead. A call also
/// keeps rustc from evaluating a literal operation such as
/// `2147483647 + 1` at compile time and rejecting the crate.
pub trait Arith: Copy {
    /// `self + rhs`.
    fn add(self, rhs: Self) -> Self;
    /// `self - rhs`.
    fn sub(self, rhs: Self) -> Self;
    /// `self * rhs`.
    fn mul(self, rhs: Self) -> Self;
    /// `self / rhs`, truncating an integer quotient toward zero.
    ///
    /// # Panics
    ///
    /// Panics on an integer `rhs` of zero.
    fn div(self, rhs: Self) -> Self;
    /// `self % rhs`, with the sign of `self`.
    ///
    /// # Panics
    ///
    /// Panics on an integer `rhs` of zero.
    fn rem(self, rhs: Self) -> Self;
}

/// A float as a column holds it.
///
/// `-0` and `0` compare equal, hash alike and join, so two rows that
/// differ only in a zero's sign are one row, and which of them a dedup
/// keeps is an accident of arrival. A zero's sign would still show: as
/// text (`-0`), in `1 / x` (`-inf`), in `x ^ -1`. So a column never holds
/// `-0`: every float is normalized where it enters one, by a decoder, a
/// literal, an operation's result, a conversion, an aggregate or a UDF,
/// and nothing that reads a column has a sign of zero to consider.
pub trait OneZero: Copy {
    /// `self`, or `0` for `-0`.
    #[must_use]
    fn one_zero(self) -> Self;
}

/// Numeric operand of `^`.
pub trait Pow: Copy {
    /// `self` raised to `exponent`.
    fn pow(self, exponent: Self) -> Self;
}

/// Numeric operand of the partial operators: each method is the
/// operator's value, or `None` where it has none. A float always has
/// one.
pub trait Checked: Copy {
    /// `self + rhs`, or `None` if the sum leaves the type.
    fn checked_add(self, rhs: Self) -> Option<Self>;
    /// `self - rhs`, or `None` if the difference leaves the type.
    fn checked_sub(self, rhs: Self) -> Option<Self>;
    /// `self * rhs`, or `None` if the product leaves the type.
    fn checked_mul(self, rhs: Self) -> Option<Self>;
    /// `self / rhs`, or `None` for an integer `rhs` of zero or a quotient
    /// that leaves the type, which is `MIN / -1` alone.
    fn checked_div(self, rhs: Self) -> Option<Self>;
    /// `self % rhs`, or `None` for an integer `rhs` of zero.
    fn checked_rem(self, rhs: Self) -> Option<Self>;
    /// `self ^ exponent`, or `None` if the power leaves the type.
    fn checked_pow(self, exponent: Self) -> Option<Self>;
}

/// Integer operand of `bshl`, the one shift that can lose bits it was
/// not asked to drop.
pub trait CheckedShift: Shift {
    /// `self bshl count`, or `None` if `self * 2^count`, the count masked
    /// to the operand width, leaves the type.
    fn checked_bshl(self, count: Self) -> Option<Self>;
}

macro_rules! unsigned_ops {
    ($($t:ty),*) => {$(
        impl Shift for $t {
            #[inline]
            fn bshl(self, count: Self) -> Self {
                self.wrapping_shl(count as u32)
            }
            #[inline]
            fn bshr(self, count: Self) -> Self {
                self.wrapping_shr(count as u32)
            }
            #[inline]
            fn bshru(self, count: Self) -> Self {
                self.wrapping_shr(count as u32)
            }
        }
        impl Pow for $t {
            #[inline]
            fn pow(self, exponent: Self) -> Self {
                let exponent = exponent as u64;
                match u32::try_from(exponent) {
                    Ok(exponent) => self.wrapping_pow(exponent),
                    // `wrapping_pow` takes a `u32`, so a wider exponent
                    // splits into 32-bit halves: `self^exponent` is
                    // `self^low * (self^(2^32))^high`, where `self^(2^32)`
                    // is `(self^(2^16))^(2^16)`. Wrapping multiplication
                    // is exact modulo the width, so the product is too.
                    Err(_) => {
                        let low = exponent as u32;
                        let high = (exponent >> 32) as u32;
                        let self_to_2_32 = self.wrapping_pow(1 << 16).wrapping_pow(1 << 16);
                        self.wrapping_pow(low)
                            .wrapping_mul(self_to_2_32.wrapping_pow(high))
                    }
                }
            }
        }
    )*};
}

macro_rules! signed_ops {
    ($($t:ty => $u:ty),*) => {$(
        impl Shift for $t {
            #[inline]
            fn bshl(self, count: Self) -> Self {
                // `count as u32` keeps the low bits a negative count would
                // supply in Souffle's `count & (width - 1)`.
                self.wrapping_shl(count as u32)
            }
            #[inline]
            fn bshr(self, count: Self) -> Self {
                self.wrapping_shr(count as u32)
            }
            #[inline]
            fn bshru(self, count: Self) -> Self {
                (self as $u).wrapping_shr(count as u32) as $t
            }
        }
        impl Pow for $t {
            #[inline]
            fn pow(self, exponent: Self) -> Self {
                match self {
                    // A unit base is its own inverse, so it stays a unit
                    // under a negative exponent: only the exponent's
                    // parity counts.
                    1 => 1,
                    -1 if exponent % 2 == 0 => 1,
                    -1 => -1,
                    // `1 / self^-exponent` truncates to zero for any other
                    // nonzero base; `0` has no inverse and stays `0`.
                    _ if exponent < 0 => 0,
                    // Wrapping multiplication produces the same bits whether
                    // the base reads as signed or unsigned, and the
                    // exponent is non-negative here, so it converts as is.
                    _ => Pow::pow(self as $u, exponent as $u) as $t,
                }
            }
        }
    )*};
}

macro_rules! float_ops {
    ($($t:ty),*) => {$(
        impl OneZero for $t {
            #[inline]
            fn one_zero(self) -> Self {
                // `-0 + 0` is `0` under the default rounding, and adding
                // `0` changes no other float, a NaN included.
                self + 0.0
            }
        }
        impl OneZero for OrderedFloat<$t> {
            #[inline]
            fn one_zero(self) -> Self {
                OrderedFloat(self.0.one_zero())
            }
        }
        impl Pow for OrderedFloat<$t> {
            #[inline]
            fn pow(self, exponent: Self) -> Self {
                OrderedFloat(self.0.powf(exponent.0)).one_zero()
            }
        }
        // A product, a quotient and a remainder can each be `-0` (`-1 * 0`,
        // `0 / -1`, `-1 % 1`). A sum or difference of column values
        // cannot, and is normalized all the same: one rule for every
        // operation costs an addition and no argument.
        impl Arith for OrderedFloat<$t> {
            #[inline]
            fn add(self, rhs: Self) -> Self {
                (self + rhs).one_zero()
            }
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                (self - rhs).one_zero()
            }
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                (self * rhs).one_zero()
            }
            #[inline]
            fn div(self, rhs: Self) -> Self {
                (self / rhs).one_zero()
            }
            #[inline]
            fn rem(self, rhs: Self) -> Self {
                (self % rhs).one_zero()
            }
        }
    )*};
}

macro_rules! integer_arith {
    ($($t:ty),*) => {$(
        impl Arith for $t {
            #[inline]
            fn add(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                self.wrapping_sub(rhs)
            }
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self.wrapping_mul(rhs)
            }
            #[inline]
            fn div(self, rhs: Self) -> Self {
                self.wrapping_div(rhs)
            }
            #[inline]
            fn rem(self, rhs: Self) -> Self {
                self.wrapping_rem(rhs)
            }
        }
    )*};
}

/// The [`Checked`] operators every integer type computes alike, and its
/// [`CheckedShift`]; `checked_pow` is each signedness's own.
macro_rules! integer_checked {
    () => {
        #[inline]
        fn checked_add(self, rhs: Self) -> Option<Self> {
            self.checked_add(rhs)
        }
        #[inline]
        fn checked_sub(self, rhs: Self) -> Option<Self> {
            self.checked_sub(rhs)
        }
        #[inline]
        fn checked_mul(self, rhs: Self) -> Option<Self> {
            self.checked_mul(rhs)
        }
        #[inline]
        fn checked_div(self, rhs: Self) -> Option<Self> {
            self.checked_div(rhs)
        }
        #[inline]
        fn checked_rem(self, rhs: Self) -> Option<Self> {
            // `MIN % -1` is `0`, though the quotient beside it has no
            // value and Rust's `checked_rem` answers `None` for both.
            (rhs != 0).then(|| self.wrapping_rem(rhs))
        }
    };
}

macro_rules! unsigned_checked {
    ($($t:ty),*) => {$(
        impl Checked for $t {
            integer_checked!();

            #[inline]
            fn checked_pow(self, exponent: Self) -> Option<Self> {
                match self {
                    0 | 1 => Some(Pow::pow(self, exponent)),
                    // Any other base grows with every multiplication, so
                    // an exponent past `u32` has long left the type.
                    _ => self.checked_pow(u32::try_from(exponent).ok()?),
                }
            }
        }
        impl CheckedShift for $t {
            #[inline]
            fn checked_bshl(self, count: Self) -> Option<Self> {
                // A bit that left cannot come back, so the value is kept
                // exactly when shifting back answers the operand.
                let shifted = self.bshl(count);
                (shifted.bshr(count) == self).then_some(shifted)
            }
        }
    )*};
}

macro_rules! signed_checked {
    ($($t:ty),*) => {$(
        impl Checked for $t {
            integer_checked!();

            #[inline]
            fn checked_pow(self, exponent: Self) -> Option<Self> {
                match self {
                    // The powers `pow` defines apart from multiplication:
                    // those of a unit, and every negative exponent.
                    -1..=1 => Some(Pow::pow(self, exponent)),
                    _ if exponent < 0 => Some(0),
                    // Any other base grows with every multiplication, so
                    // an exponent past `u32` has long left the type.
                    _ => self.checked_pow(u32::try_from(exponent).ok()?),
                }
            }
        }
        impl CheckedShift for $t {
            #[inline]
            fn checked_bshl(self, count: Self) -> Option<Self> {
                // A bit that left cannot come back, so the value is kept
                // exactly when shifting back, the sign extended, answers
                // the operand.
                let shifted = self.bshl(count);
                (shifted.bshr(count) == self).then_some(shifted)
            }
        }
    )*};
}

macro_rules! float_checked {
    ($($t:ty),*) => {$(
        impl Checked for OrderedFloat<$t> {
            #[inline]
            fn checked_add(self, rhs: Self) -> Option<Self> {
                Some(Arith::add(self, rhs))
            }
            #[inline]
            fn checked_sub(self, rhs: Self) -> Option<Self> {
                Some(Arith::sub(self, rhs))
            }
            #[inline]
            fn checked_mul(self, rhs: Self) -> Option<Self> {
                Some(Arith::mul(self, rhs))
            }
            #[inline]
            fn checked_div(self, rhs: Self) -> Option<Self> {
                Some(Arith::div(self, rhs))
            }
            #[inline]
            fn checked_rem(self, rhs: Self) -> Option<Self> {
                Some(Arith::rem(self, rhs))
            }
            #[inline]
            fn checked_pow(self, exponent: Self) -> Option<Self> {
                Some(Pow::pow(self, exponent))
            }
        }
    )*};
}

unsigned_ops!(u8, u16, u32, u64);
signed_ops!(i8 => u8, i16 => u16, i32 => u32, i64 => u64);
float_ops!(f32, f64);
integer_arith!(u8, u16, u32, u64, i8, i16, i32, i64);
unsigned_checked!(u8, u16, u32, u64);
signed_checked!(i8, i16, i32, i64);
float_checked!(f32, f64);

/// `x` as a column holds it: `0` for a float's `-0`.
#[inline]
pub fn one_zero<T: OneZero>(x: T) -> T {
    x.one_zero()
}

/// `x + y`.
#[inline]
pub fn add<T: Arith>(x: T, y: T) -> T {
    x.add(y)
}

/// `x - y`.
#[inline]
pub fn sub<T: Arith>(x: T, y: T) -> T {
    x.sub(y)
}

/// `x * y`.
#[inline]
pub fn mul<T: Arith>(x: T, y: T) -> T {
    x.mul(y)
}

/// `x / y`.
///
/// # Panics
///
/// Panics on an integer `y` of zero.
#[inline]
pub fn div<T: Arith>(x: T, y: T) -> T {
    x.div(y)
}

/// `x % y`.
///
/// # Panics
///
/// Panics on an integer `y` of zero.
#[inline]
pub fn rem<T: Arith>(x: T, y: T) -> T {
    x.rem(y)
}

/// `x + y`, or `None` where it has no value.
#[inline]
pub fn checked_add<T: Checked>(x: T, y: T) -> Option<T> {
    x.checked_add(y)
}

/// `x - y`, or `None` where it has no value.
#[inline]
pub fn checked_sub<T: Checked>(x: T, y: T) -> Option<T> {
    x.checked_sub(y)
}

/// `x * y`, or `None` where it has no value.
#[inline]
pub fn checked_mul<T: Checked>(x: T, y: T) -> Option<T> {
    x.checked_mul(y)
}

/// `x / y`, or `None` where it has no value.
#[inline]
pub fn checked_div<T: Checked>(x: T, y: T) -> Option<T> {
    x.checked_div(y)
}

/// `x % y`, or `None` where it has no value.
#[inline]
pub fn checked_rem<T: Checked>(x: T, y: T) -> Option<T> {
    x.checked_rem(y)
}

/// `x ^ exponent`, or `None` where it has no value.
#[inline]
pub fn checked_pow<T: Checked>(x: T, exponent: T) -> Option<T> {
    x.checked_pow(exponent)
}

/// `x bshl count`, or `None` where it has no value.
#[inline]
pub fn checked_bshl<T: CheckedShift>(x: T, count: T) -> Option<T> {
    x.checked_bshl(count)
}

/// `x bshl count`.
#[inline]
pub fn bshl<T: Shift>(x: T, count: T) -> T {
    x.bshl(count)
}

/// `x bshr count`.
#[inline]
pub fn bshr<T: Shift>(x: T, count: T) -> T {
    x.bshr(count)
}

/// `x bshru count`.
#[inline]
pub fn bshru<T: Shift>(x: T, count: T) -> T {
    x.bshru(count)
}

/// `x ^ exponent`.
#[inline]
pub fn pow<T: Pow>(x: T, exponent: T) -> T {
    x.pow(exponent)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    /// The count is masked to the width, so a full-width or negative count
    /// shifts by its low bits instead of overflowing.
    #[rstest]
    #[case::plain(1i64, 4, 16)]
    #[case::full_width(1i64, 64, 1)]
    #[case::negative_count(3i64, -1, i64::MIN)]
    #[case::top_bit_out(i64::MIN, 1, 0)]
    fn bshl_masks_the_count(#[case] x: i64, #[case] count: i64, #[case] expected: i64) {
        assert_eq!(bshl(x, count), expected);
    }

    #[rstest]
    #[case::plain(255u8, 4, 15)]
    #[case::full_width(255u8, 8, 255)]
    fn bshr_masks_the_count_per_width(#[case] x: u8, #[case] count: u8, #[case] expected: u8) {
        assert_eq!(bshr(x, count), expected);
    }

    /// `bshr` keeps the sign, `bshru` fills with zeros; they only differ
    /// on a negative signed operand.
    #[rstest]
    #[case::negative(-8i64, 1, -4, 0x7FFF_FFFF_FFFF_FFFC)]
    #[case::positive(8i64, 1, 4, 4)]
    #[case::shift_out(-1i64, 63, -1, 1)]
    fn bshr_extends_sign_and_bshru_fills_zero(
        #[case] x: i64,
        #[case] count: i64,
        #[case] arithmetic: i64,
        #[case] logical: i64,
    ) {
        assert_eq!(bshr(x, count), arithmetic);
        assert_eq!(bshru(x, count), logical);
    }

    #[test]
    fn unsigned_shifts_agree() {
        assert_eq!(bshr(u64::MAX, 1), bshru(u64::MAX, 1));
        assert_eq!(bshr(u64::MAX, 1), u64::MAX >> 1);
    }

    /// Integer power is exact until it wraps, and a negative exponent
    /// truncates to zero as Souffle's double `pow` does.
    #[rstest]
    #[case::small(2i64, 10, 1024)]
    #[case::zero_exponent(7i64, 0, 1)]
    #[case::negative_exponent(2i64, -1, 0)]
    #[case::wraps(2i64, 64, 0)]
    #[case::negative_base(-2i64, 3, -8)]
    fn integer_pow(#[case] x: i64, #[case] exponent: i64, #[case] expected: i64) {
        assert_eq!(pow(x, exponent), expected);
    }

    /// A base of `1` or `-1` stays a unit under a negative exponent: it
    /// does not truncate to zero, and the sign of `-1` follows the
    /// exponent's parity.
    #[rstest]
    #[case::one_negative_exponent(1i64, -1, 1)]
    #[case::minus_one_odd_negative_exponent(-1i64, -1, -1)]
    #[case::minus_one_even_negative_exponent(-1i64, -2, 1)]
    fn unit_base_pow_is_exact(#[case] x: i64, #[case] exponent: i64, #[case] expected: i64) {
        assert_eq!(pow(x, exponent), expected);
    }

    #[test]
    fn unsigned_pow_wraps() {
        assert_eq!(pow(2u8, 8), 0);
        assert_eq!(pow(3u32, 4), 81);
    }

    /// An exponent past the `u32` that `wrapping_pow` takes still wraps
    /// exactly: the result is the true power modulo `2^64`, as Python's
    /// `pow(x, exponent, 2**64)` computes it. Both 32-bit halves of
    /// `u64::MAX` are nonzero.
    #[test]
    fn unsigned_exponent_past_u32_wraps_exactly() {
        assert_eq!(pow(3u64, u64::MAX), 12_297_829_382_473_034_411);
    }

    /// A signed power past `u32` is the unsigned one on the same bits, so a
    /// negative base keeps the sign of an odd exponent.
    #[test]
    fn signed_exponent_past_u32_reads_the_unsigned_power_as_signed() {
        assert_eq!(pow(-3i64, (1 << 32) + 1), -7_473_929_035_676_909_571);
    }

    #[test]
    fn float_pow_is_powf() {
        assert_eq!(
            pow(OrderedFloat(2.0f64), OrderedFloat(0.5)),
            OrderedFloat(2.0f64.sqrt())
        );
        assert_eq!(
            pow(OrderedFloat(2.0f32), OrderedFloat(-1.0)),
            OrderedFloat(0.5)
        );
    }

    /// The plain functions wrap where an operation has no value, `/` and
    /// `%` at `MIN / -1` included, rather than panic with overflow checks
    /// on: generated code calls them only behind a test, and a missing
    /// test must not abort an engine.
    // Cases: operation, x, y, expected.
    #[rstest]
    #[case::add(add::<i32> as fn(i32, i32) -> i32, i32::MAX, 1, i32::MIN)]
    #[case::sub(sub::<i32> as fn(i32, i32) -> i32, i32::MIN, 1, i32::MAX)]
    #[case::mul(mul::<i32> as fn(i32, i32) -> i32, i32::MAX, 2, -2)]
    #[case::div(div::<i32> as fn(i32, i32) -> i32, i32::MIN, -1, i32::MIN)]
    #[case::rem(rem::<i32> as fn(i32, i32) -> i32, i32::MIN, -1, 0)]
    fn integer_arithmetic_wraps(
        #[case] operation: fn(i32, i32) -> i32,
        #[case] x: i32,
        #[case] y: i32,
        #[case] expected: i32,
    ) {
        assert_eq!(operation(x, y), expected);
    }

    /// An operation whose result leaves the type has no value, at each
    /// type's own width; one that stays has the value the plain function
    /// answers.
    // Cases: operation, x, y, value.
    #[rstest]
    #[case::add_past_max(checked_add::<i32> as fn(i32, i32) -> Option<i32>, i32::MAX, 1, None)]
    #[case::add_at_max(checked_add::<i32> as fn(i32, i32) -> Option<i32>, i32::MAX - 1, 1, Some(i32::MAX))]
    #[case::sub_past_min(checked_sub::<i32> as fn(i32, i32) -> Option<i32>, i32::MIN, 1, None)]
    #[case::negation_of_min(checked_sub::<i32> as fn(i32, i32) -> Option<i32>, 0, i32::MIN, None)]
    #[case::mul_past_max(checked_mul::<i32> as fn(i32, i32) -> Option<i32>, i32::MAX, 2, None)]
    #[case::mul_to_min(checked_mul::<i32> as fn(i32, i32) -> Option<i32>, i32::MIN / 2, 2, Some(i32::MIN))]
    #[case::div_min_by_minus_one(checked_div::<i32> as fn(i32, i32) -> Option<i32>, i32::MIN, -1, None)]
    #[case::div_by_zero(checked_div::<i32> as fn(i32, i32) -> Option<i32>, 7, 0, None)]
    #[case::div_truncates(checked_div::<i32> as fn(i32, i32) -> Option<i32>, -7, 2, Some(-3))]
    #[case::rem_min_by_minus_one(checked_rem::<i32> as fn(i32, i32) -> Option<i32>, i32::MIN, -1, Some(0))]
    #[case::rem_by_zero(checked_rem::<i32> as fn(i32, i32) -> Option<i32>, 7, 0, None)]
    #[case::rem_keeps_the_dividends_sign(checked_rem::<i32> as fn(i32, i32) -> Option<i32>, -7, 2, Some(-1))]
    fn checked_integer_arithmetic_has_no_value_outside_the_type(
        #[case] operation: fn(i32, i32) -> Option<i32>,
        #[case] x: i32,
        #[case] y: i32,
        #[case] expected: Option<i32>,
    ) {
        assert_eq!(operation(x, y), expected);
    }

    #[test]
    fn each_integer_type_is_checked_at_its_own_width() {
        assert_eq!(checked_add(255_u8, 1), None);
        assert_eq!(checked_sub(0_u8, 1), None);
        assert_eq!(checked_add(127_i8, 1), None);
        assert_eq!(checked_add(i64::from(i32::MAX), 1), Some(2_147_483_648));
        assert_eq!(checked_add(i64::MAX, 1), None);
        assert_eq!(checked_mul(u64::MAX, 2), None);
    }

    /// A power has a value where every multiplication on the way stays
    /// in the type; a unit's powers and a negative exponent's truncated
    /// zero always do, as `pow` defines them.
    // Cases: base, exponent, value.
    #[rstest]
    #[case::fits(2, 30, Some(1 << 30))]
    #[case::past_max(2, 31, None)]
    #[case::to_min(-2, 31, Some(i32::MIN))]
    #[case::past_min(-2, 33, None)]
    #[case::odd_base(3, 31, None)]
    #[case::zero_exponent(7, 0, Some(1))]
    #[case::zero_to_zero(0, 0, Some(1))]
    #[case::zero_base(0, 5, Some(0))]
    #[case::zero_base_negative_exponent(0, -1, Some(0))]
    #[case::one(1, i32::MAX, Some(1))]
    #[case::minus_one_odd(-1, i32::MAX, Some(-1))]
    #[case::minus_one_negative_even(-1, -2, Some(1))]
    #[case::negative_exponent(2, -1, Some(0))]
    fn checked_pow_has_no_value_once_a_product_leaves_the_type(
        #[case] x: i32,
        #[case] exponent: i32,
        #[case] expected: Option<i32>,
    ) {
        assert_eq!(checked_pow(x, exponent), expected);
        if let Some(value) = expected {
            assert_eq!(pow(x, exponent), value);
        }
    }

    /// An exponent past the `u32` Rust's `checked_pow` takes is decided
    /// without it: only `0` and the units have such a power.
    #[test]
    fn a_power_past_u32_has_a_value_for_zero_and_the_units_alone() {
        assert_eq!(checked_pow(2_u64, 1 << 33), None);
        assert_eq!(checked_pow(1_u64, u64::MAX), Some(1));
        assert_eq!(checked_pow(0_u64, u64::MAX), Some(0));
        assert_eq!(checked_pow(-1_i64, (1 << 33) + 1), Some(-1));
        assert_eq!(checked_pow(-3_i64, (1 << 32) + 1), None);
    }

    /// `bshl` has a value where `x * 2^count` fits the type, the count
    /// masked to the width first.
    // Cases: x, count, value.
    #[rstest]
    #[case::fits(5, 1, Some(10))]
    #[case::into_the_sign_bit(1 << 30, 1, None)]
    #[case::negative_fits(-8, 1, Some(-16))]
    #[case::minus_one_to_min(-1, 31, Some(i32::MIN))]
    #[case::one_to_the_sign_bit(1, 31, None)]
    #[case::masked_count(5, 33, Some(10))]
    #[case::zero(0, 31, Some(0))]
    fn checked_bshl_has_no_value_where_a_bit_is_lost(
        #[case] x: i32,
        #[case] count: i32,
        #[case] expected: Option<i32>,
    ) {
        assert_eq!(checked_bshl(x, count), expected);
    }

    #[test]
    fn checked_bshl_on_unsigned_operands_keeps_every_bit() {
        assert_eq!(checked_bshl(0x80_u8, 1), None);
        assert_eq!(checked_bshl(0x40_u8, 1), Some(0x80));
    }

    /// Float arithmetic is total: a zero divisor and an overflow have
    /// IEEE's values.
    #[test]
    fn checked_float_arithmetic_always_has_a_value() {
        let (one, zero) = (OrderedFloat(1.0_f64), OrderedFloat(0.0));
        assert_eq!(checked_div(one, zero), Some(OrderedFloat(f64::INFINITY)));
        assert_eq!(
            checked_mul(OrderedFloat(f64::MAX), OrderedFloat(2.0)),
            Some(OrderedFloat(f64::INFINITY))
        );
        assert_eq!(
            checked_pow(OrderedFloat(2.0_f64), OrderedFloat(0.5)),
            Some(OrderedFloat(2.0_f64.sqrt()))
        );
    }

    #[test]
    #[should_panic(expected = "attempt to divide by zero")]
    fn integer_division_by_zero_panics() {
        let _ = div(1i32, 0);
    }

    /// Float arithmetic is IEEE: dividing by zero is infinite, not a panic.
    #[test]
    fn float_division_by_zero_is_infinite() {
        assert_eq!(
            div(OrderedFloat(1.0f64), OrderedFloat(0.0)),
            OrderedFloat(f64::INFINITY)
        );
    }
    /// A column holds one zero: `-0` enters as `0`, and no other float
    /// changes, an infinity and a NaN included.
    #[test]
    fn a_floats_zero_has_no_sign_in_a_column() {
        assert!(one_zero(OrderedFloat(-0.0_f64)).is_sign_positive());
        assert!(one_zero(OrderedFloat(-0.0_f32)).is_sign_positive());
        assert!(one_zero(-0.0_f64).is_sign_positive());
        assert!(one_zero(0.0_f64).is_sign_positive());
        for kept in [
            -0.5,
            1.5,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(one_zero(kept).to_bits(), kept.to_bits());
        }
        assert!(one_zero(f64::NAN).is_nan());
    }

    /// Every float operation answers `0` where IEEE answers `-0`, so no
    /// result brings a zero's sign into a column.
    // Cases: the operation's result, which IEEE gives as `-0`.
    #[rstest]
    #[case::product(mul(OrderedFloat(-1.0_f64), OrderedFloat(0.0)))]
    #[case::quotient(div(OrderedFloat(0.0_f64), OrderedFloat(-1.0)))]
    #[case::underflow(div(OrderedFloat(-f64::MIN_POSITIVE), OrderedFloat(f64::MAX)))]
    #[case::remainder(rem(OrderedFloat(-1.0_f64), OrderedFloat(1.0)))]
    #[case::power(pow(OrderedFloat(-f64::MIN_POSITIVE), OrderedFloat(3.0)))]
    #[case::sum(add(OrderedFloat(0.0_f64), OrderedFloat(0.0)))]
    #[case::difference(sub(OrderedFloat(0.5_f64), OrderedFloat(0.5)))]
    #[case::checked(checked_mul(OrderedFloat(-1.0_f64), OrderedFloat(0.0)).expect("total"))]
    fn a_float_operation_answers_one_zero(#[case] result: OrderedFloat<f64>) {
        assert_eq!(result, OrderedFloat(0.0));
        assert!(result.is_sign_positive(), "{result:?}");
    }

    /// At 32 bits too.
    #[test]
    fn a_32_bit_float_operation_answers_one_zero() {
        let result = mul(OrderedFloat(-1.0_f32), OrderedFloat(0.0));
        assert!(result.is_sign_positive(), "{result:?}");
    }

    /// With one zero in a column, a quotient by zero is the infinity
    /// toward the dividend, and a negative power of zero is positive.
    #[test]
    fn a_float_zero_divides_and_is_raised_as_a_positive_zero() {
        let zero = one_zero(OrderedFloat(-0.0_f64));
        assert_eq!(div(OrderedFloat(1.0), zero), OrderedFloat(f64::INFINITY));
        assert_eq!(
            div(OrderedFloat(-1.0), zero),
            OrderedFloat(f64::NEG_INFINITY)
        );
        assert!(div(zero, zero).is_nan());
        assert_eq!(pow(zero, OrderedFloat(-1.0)), OrderedFloat(f64::INFINITY));
        // Any other divisor divides as IEEE has it.
        assert_eq!(
            div(OrderedFloat(1.0), OrderedFloat(-4.0)),
            OrderedFloat(-0.25)
        );
    }
}
