//! Domains of the partial built-in functions, `to_number`, `substr`,
//! `to_float`, `ftoi`, and the integer conversions (`to_int8` to
//! `to_uint64`), and the conversions between numbers. A partial
//! function has no value outside its domain, so a rule has no row for a
//! binding that would evaluate one there; generated code tests these
//! before it evaluates the call and drops a row that fails.
//!
//! `to_float`, `ftoi`, and the integer conversions are the only ways from
//! one numeric type to another: `as` casts within one primitive, and
//! arithmetic takes operands of one type.
//!
//! [`ToText`] is `to_string`'s text of each column type.

use ordered_float::OrderedFloat;

use crate::arith::OneZero;
use crate::intern::Symbol;
use crate::intern::resolve;

/// Returns `true` if `to_number(text)` is defined: `text` is an `int32`
/// as Rust's `str::parse` reads one, an optional `+` or `-` then ASCII
/// digits, with nothing around them, in range.
#[must_use]
pub fn to_number_defined(text: &str) -> bool {
    text.parse::<i32>().is_ok()
}

/// Returns `true` if `substr(text, start, len)` is defined: `start` is a
/// character position from `0` to `text`'s length, both included, and
/// `len` is not negative. A `len` past the end of `text` is defined and
/// takes the rest, as Souffle's `substr` does; Souffle warns and answers
/// `""` for a `start` outside `text`, where this has no value.
#[must_use]
pub fn substr_defined(text: &str, start: i32, len: i32) -> bool {
    len >= 0 && usize::try_from(start).is_ok_and(|start| start <= text.chars().count())
}

/// A value `to_string` writes: an integer of any width, a float of
/// either, or a bool.
pub trait ToText {
    /// The value's text, as Rust writes it. A float's zero is `0`: a
    /// column holds no other (`arith::OneZero`).
    fn to_text(&self) -> String;
}

macro_rules! display_to_text {
    ($($ty:ty),*) => {$(
        impl ToText for $ty {
            #[inline]
            fn to_text(&self) -> String {
                self.to_string()
            }
        }
    )*};
}

display_to_text!(i8, i16, i32, i64, u8, u16, u32, u64, bool);

macro_rules! float_to_text {
    ($($ty:ty),*) => {$(
        impl ToText for OrderedFloat<$ty> {
            #[inline]
            fn to_text(&self) -> String {
                self.0.to_string()
            }
        }
    )*};
}

float_to_text!(f32, f64);

/// Returns the `f64` that `text` spells, or `None` where `to_float(text)`
/// has no value. `text` is an optional `+` or `-`, ASCII digits, an
/// optional `.` and more digits, and an optional exponent (`e` or `E`, an
/// optional sign, digits), with nothing around them: `3`, `-0.5`,
/// `3.4e38`. The value is the nearest `f64`, and there is none where
/// that is infinite. `inf`, `NaN`, `.5` and `5.`, which Rust's own
/// `str::parse` reads, are not spellings here.
#[must_use]
pub fn float_of_text(text: &str) -> Option<f64> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, Some(exponent)),
        None => (unsigned, None),
    };
    let mantissa_ok = match mantissa.split_once('.') {
        Some((whole, fraction)) => digits(whole) && digits(fraction),
        None => digits(mantissa),
    };
    let exponent_ok = exponent.is_none_or(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e)));
    if !(mantissa_ok && exponent_ok) {
        return None;
    }
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}

/// A value `to_float` converts: an integer of any width, a float of
/// either, or a string.
pub trait ToFloat {
    /// Returns `true` if `to_float(self)` is defined: always for a
    /// number, and for a string where [`float_of_text`] reads it.
    fn to_float_defined(&self) -> bool {
        true
    }

    /// The nearest `f64` to `self`, ties to the even one. A string
    /// outside the domain answers `0`; the step's domain guard drops its
    /// row before this runs.
    fn to_float(&self) -> OrderedFloat<f64>;
}

macro_rules! integer_to_float {
    ($($ty:ty),*) => {$(
        impl ToFloat for $ty {
            #[inline]
            fn to_float(&self) -> OrderedFloat<f64> {
                // `as` rounds an integer past 2^53 to the nearest `f64`,
                // ties to even.
                OrderedFloat(*self as f64)
            }
        }
    )*};
}

integer_to_float!(i8, i16, i32, i64, u8, u16, u32, u64);

impl ToFloat for OrderedFloat<f32> {
    #[inline]
    fn to_float(&self) -> OrderedFloat<f64> {
        OrderedFloat(f64::from(self.0))
    }
}

impl ToFloat for OrderedFloat<f64> {
    #[inline]
    fn to_float(&self) -> OrderedFloat<f64> {
        *self
    }
}

impl ToFloat for str {
    #[inline]
    fn to_float_defined(&self) -> bool {
        float_of_text(self).is_some()
    }

    #[inline]
    fn to_float(&self) -> OrderedFloat<f64> {
        // `-0` and `-0.0e5` spell the zero a column does not hold.
        OrderedFloat(float_of_text(self).unwrap_or(0.0)).one_zero()
    }
}

impl ToFloat for String {
    #[inline]
    fn to_float_defined(&self) -> bool {
        self.as_str().to_float_defined()
    }

    #[inline]
    fn to_float(&self) -> OrderedFloat<f64> {
        self.as_str().to_float()
    }
}

impl ToFloat for Symbol {
    #[inline]
    fn to_float_defined(&self) -> bool {
        resolve(*self).to_float_defined()
    }

    #[inline]
    fn to_float(&self) -> OrderedFloat<f64> {
        resolve(*self).to_float()
    }
}

impl<T: ToFloat + ?Sized> ToFloat for &T {
    #[inline]
    fn to_float_defined(&self) -> bool {
        (**self).to_float_defined()
    }

    #[inline]
    fn to_float(&self) -> OrderedFloat<f64> {
        (**self).to_float()
    }
}

/// A float `ftoi` truncates to an `int32`.
pub trait Ftoi: Copy {
    /// Returns `true` if `ftoi(self)` is defined: `self` is a number,
    /// and with its fraction dropped it is an `int32`.
    fn ftoi_defined(self) -> bool;

    /// `self` with its fraction dropped. Outside the domain it answers
    /// the nearest `int32`, or `0` for a NaN; the step's domain guard
    /// drops the row before this runs.
    fn ftoi(self) -> i32;
}

macro_rules! float_ftoi {
    ($($ty:ty),*) => {$(
        impl Ftoi for OrderedFloat<$ty> {
            #[inline]
            fn ftoi_defined(self) -> bool {
                // Both bounds are exact in either width, and a NaN fails
                // both comparisons.
                let value = f64::from(self.0);
                value > -2_147_483_649.0 && value < 2_147_483_648.0
            }

            #[inline]
            fn ftoi(self) -> i32 {
                // `as` truncates toward zero and saturates.
                self.0 as i32
            }
        }
    )*};
}

float_ftoi!(f32, f64);

/// Returns `true` if an integer conversion to `T` is defined on `value`:
/// `T` holds the number `value` is. It is the domain of `to_int8` to
/// `to_uint64`, each over an integer of any type: a conversion is exact
/// or has no value, as arithmetic whose result leaves its type has none
/// (`crate::arith`).
#[must_use]
#[inline]
pub fn integer_defined<T, S: TryInto<T>>(value: S) -> bool {
    value.try_into().is_ok()
}

/// The number `value` is, as a `T`. Outside the domain
/// [`integer_defined`] gives it answers `0`; the step's domain guard
/// drops the row before this runs.
#[must_use]
#[inline]
pub fn to_integer<T: Default, S: TryInto<T>>(value: S) -> T {
    value.try_into().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    // Cases: text, defined.
    #[rstest]
    #[case::digits("42", true)]
    #[case::signed("-42", true)]
    #[case::plus("+42", true)]
    #[case::leading_zeros("007", true)]
    #[case::min("-2147483648", true)]
    #[case::max("2147483647", true)]
    #[case::past_max("2147483648", false)]
    #[case::past_min("-2147483649", false)]
    #[case::empty("", false)]
    #[case::sign_alone("-", false)]
    #[case::leading_space(" 42", false)]
    #[case::trailing_space("42 ", false)]
    #[case::letters("x", false)]
    #[case::fraction("4.2", false)]
    fn to_number_is_defined_where_the_text_parses_as_an_int32(
        #[case] text: &str,
        #[case] defined: bool,
    ) {
        assert_eq!(to_number_defined(text), defined);
    }

    // Cases: text, start, len, defined.
    #[rstest]
    #[case::whole("abc", 0, 3, true)]
    #[case::past_the_end("abc", 1, 10, true)]
    #[case::empty_at_the_end("abc", 3, 0, true)]
    #[case::empty_text("", 0, 0, true)]
    #[case::start_past_the_end("abc", 4, 0, false)]
    #[case::negative_start("abc", -1, 2, false)]
    #[case::negative_len("abc", 0, -1, false)]
    // `\u{e9}` is two bytes: the end is the third character, not the
    // fourth byte.
    #[case::by_character("\u{e9}ab", 3, 0, true)]
    #[case::by_character_past_the_end("\u{e9}ab", 4, 0, false)]
    fn substr_is_defined_from_the_first_character_to_the_end(
        #[case] text: &str,
        #[case] start: i32,
        #[case] len: i32,
        #[case] defined: bool,
    ) {
        assert_eq!(substr_defined(text, start, len), defined);
    }
    // Cases: text, value.
    #[rstest]
    #[case::digits("3", Some(3.0))]
    #[case::signed("-0.5", Some(-0.5))]
    #[case::plus("+2", Some(2.0))]
    #[case::exponent("3.4e38", Some(3.4e38))]
    #[case::upper_exponent("1E-3", Some(0.001))]
    #[case::signed_exponent("25e+1", Some(250.0))]
    #[case::leading_zeros("007.50", Some(7.5))]
    #[case::rounds_to_nearest("0.1", Some(0.1))]
    #[case::below_the_smallest("1e-400", Some(0.0))]
    #[case::largest("1.7976931348623157e308", Some(f64::MAX))]
    #[case::past_the_largest("1.8e308", None)]
    #[case::empty("", None)]
    #[case::sign_alone("-", None)]
    #[case::no_whole_part(".5", None)]
    #[case::no_fraction("5.", None)]
    #[case::no_exponent_digits("1e", None)]
    #[case::two_signs("--1", None)]
    #[case::leading_space(" 1", None)]
    #[case::trailing_space("1 ", None)]
    #[case::infinity("inf", None)]
    #[case::not_a_number("NaN", None)]
    #[case::hexadecimal("0x10", None)]
    #[case::digits_of_another_script("\u{664}", None)]
    fn float_of_text_reads_a_decimal_and_nothing_else(
        #[case] text: &str,
        #[case] value: Option<f64>,
    ) {
        assert_eq!(float_of_text(text), value);
        assert_eq!(text.to_float_defined(), value.is_some());
    }

    /// A number always has a float: the nearest one, ties to even, where
    /// an integer has more bits than a float's fraction holds.
    #[test]
    fn to_float_of_a_number_is_the_nearest_f64() {
        assert_eq!((-3_i8).to_float(), OrderedFloat(-3.0));
        assert_eq!(
            u64::MAX.to_float(),
            OrderedFloat(18_446_744_073_709_551_616.0)
        );
        // 2^53 + 1 lies between two floats, and takes the even one.
        assert_eq!(
            9_007_199_254_740_993_i64.to_float(),
            OrderedFloat(9_007_199_254_740_992.0)
        );
        assert_eq!(
            9_007_199_254_740_995_i64.to_float(),
            OrderedFloat(9_007_199_254_740_996.0)
        );
        assert_eq!(
            OrderedFloat(0.1_f32).to_float(),
            OrderedFloat(f64::from(0.1_f32))
        );
        assert_eq!(OrderedFloat(0.1_f64).to_float(), OrderedFloat(0.1));
        assert!(7_u8.to_float_defined());
    }

    // Cases: value, its `int32` where it has one.
    /// A text that spells `-0` converts to the one zero a column holds.
    #[test]
    fn to_float_of_a_negative_zeros_text_has_no_sign() {
        for text in ["-0", "-0.0", "-0e5"] {
            let zero = text.to_float();
            assert_eq!(zero, OrderedFloat(0.0), "{text}");
            assert!(zero.is_sign_positive(), "{text}");
        }
        assert_eq!("-0.5".to_float(), OrderedFloat(-0.5));
    }

    #[rstest]
    #[case::whole(3.0, Some(3))]
    #[case::drops_the_fraction(1.7, Some(1))]
    #[case::toward_zero(-1.7, Some(-1))]
    #[case::negative_zero(-0.0, Some(0))]
    #[case::largest(2_147_483_647.9, Some(i32::MAX))]
    #[case::smallest(-2_147_483_648.9, Some(i32::MIN))]
    #[case::past_the_largest(2_147_483_648.0, None)]
    #[case::past_the_smallest(-2_147_483_649.0, None)]
    #[case::infinity(f64::INFINITY, None)]
    #[case::negative_infinity(f64::NEG_INFINITY, None)]
    #[case::not_a_number(f64::NAN, None)]
    fn ftoi_drops_the_fraction_where_an_int32_holds_the_rest(
        #[case] value: f64,
        #[case] expected: Option<i32>,
    ) {
        let value = OrderedFloat(value);
        assert_eq!(value.ftoi_defined().then(|| value.ftoi()), expected);
    }

    /// A wider type of the same sign, and a signed type wider than an
    /// unsigned one, hold every value: the conversion is the number itself.
    #[test]
    fn an_integer_conversion_to_a_type_that_holds_every_value_is_total() {
        assert_eq!(to_integer::<i64, _>(i32::MIN), -2_147_483_648_i64);
        assert_eq!(to_integer::<i64, _>(u32::MAX), 4_294_967_295_i64);
        assert_eq!(to_integer::<u64, _>(u8::MAX), 255_u64);
        assert_eq!(to_integer::<i16, _>(i16::MIN), i16::MIN);
        assert!(integer_defined::<i64, _>(i32::MIN));
        assert!(integer_defined::<i16, _>(u8::MAX));
        assert!(integer_defined::<i8, _>(i8::MIN));
    }

    // Cases: value, its `int8` where it has one.
    #[rstest]
    #[case::least(-128, Some(-128))]
    #[case::greatest(127, Some(127))]
    #[case::zero(0, Some(0))]
    #[case::past_the_greatest(128, None)]
    #[case::past_the_least(-129, None)]
    #[case::far_past(i64::MAX, None)]
    fn a_narrowing_conversion_has_a_value_where_the_target_holds_the_number(
        #[case] value: i64,
        #[case] expected: Option<i8>,
    ) {
        assert_eq!(
            integer_defined::<i8, _>(value).then(|| to_integer::<i8, _>(value)),
            expected
        );
    }

    /// No unsigned type holds a negative number, and a signed type holds
    /// an unsigned one of its width only up to its own greatest: neither
    /// conversion reads the bits as the other type would.
    // Cases: value, its `uint32` where it has one.
    #[rstest]
    #[case::negative(-1, None)]
    #[case::least(i64::MIN, None)]
    #[case::zero(0, Some(0))]
    #[case::greatest(4_294_967_295, Some(u32::MAX))]
    #[case::past_the_greatest(4_294_967_296, None)]
    fn a_conversion_to_an_unsigned_type_has_no_value_for_a_negative_number(
        #[case] value: i64,
        #[case] expected: Option<u32>,
    ) {
        assert_eq!(
            integer_defined::<u32, _>(value).then(|| to_integer::<u32, _>(value)),
            expected
        );
    }

    // Cases: value, its `int32` where it has one.
    #[rstest]
    #[case::zero(0, Some(0))]
    #[case::greatest(2_147_483_647, Some(i32::MAX))]
    #[case::past_the_greatest(2_147_483_648, None)]
    #[case::the_unsigned_greatest(u32::MAX, None)]
    fn a_conversion_from_an_unsigned_type_of_the_same_width_has_half_its_values(
        #[case] value: u32,
        #[case] expected: Option<i32>,
    ) {
        assert_eq!(
            integer_defined::<i32, _>(value).then(|| to_integer::<i32, _>(value)),
            expected
        );
        assert!(!integer_defined::<i64, _>(u64::MAX));
        assert!(!integer_defined::<u64, _>(-1_i8));
    }

    /// An `f32` has the domain of the `f64` it widens to.
    #[test]
    fn ftoi_of_an_f32_is_that_of_its_f64() {
        assert_eq!(OrderedFloat(-2.5_f32).ftoi(), -2);
        assert!(!OrderedFloat(2_147_483_648.0_f32).ftoi_defined());
        assert!(!OrderedFloat(f32::NAN).ftoi_defined());
    }
    /// A float's two zeros are one value and have one text; every other
    /// value is written as Rust writes it.
    #[test]
    fn to_text_writes_either_zero_as_zero() {
        assert_eq!(OrderedFloat(0.0_f64).to_text(), "0");
        assert_eq!(OrderedFloat(0.0_f32).to_text(), "0");
        assert_eq!(OrderedFloat(-0.5_f64).to_text(), "-0.5");
        assert_eq!(OrderedFloat(0.1_f32).to_text(), "0.1");
        assert_eq!(OrderedFloat(1e21_f64).to_text(), "1000000000000000000000");
        assert_eq!(OrderedFloat(f64::NAN).to_text(), "NaN");
        assert_eq!(OrderedFloat(f64::NEG_INFINITY).to_text(), "-inf");
        assert_eq!((-7_i8).to_text(), "-7");
        assert_eq!(u64::MAX.to_text(), "18446744073709551615");
        assert_eq!(true.to_text(), "true");
    }
}
