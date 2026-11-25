//! `hash(v1, ..., vn)` and `hash128(v1, ..., vn)`: an id of a sequence of
//! values, of 64 bits or of 128, the same in every engine, on every
//! platform and in every run.
//!
//! The id is the first eight bytes, or the first sixteen, read big-endian,
//! of the SHA-256 digest of the values' encodings laid end to end. Each
//! value encodes as a tag byte followed by its contents:
//!
//! | Value | Encoding |
//! |-------|----------|
//! | integer of any width | `i`, then the value as a 128-bit big-endian two's complement |
//! | float of either width | `f`, then the value as an `f64`'s big-endian bits |
//! | string | `s`, then its UTF-8 length in bytes as a 64-bit big-endian, then the bytes |
//! | bool | `b`, then `1` for `true` or `0` for `false` |
//! | 128-bit id | `d`, then its 128 bits big-endian |
//!
//! An encoding is decided by the value, not by its column's type: `1` hashes
//! alike as an `int8` and a `uint64`, and an `f32` as the `f64` it widens to
//! exactly. A float's `-0` encodes as `0`, and every NaN as the quiet NaN
//! `0x7FF8000000000000`, so values the engines hold equal hash equal. Every
//! encoding announces its own length, so two sequences encode alike only
//! when they are the same values in the same order.
//!
//! SHA-256 is chosen for its specification, not its strength: any
//! implementation of it, the BEAM's `:crypto` among them, computes the same
//! ids. Over 10 million distinct values two share a 64-bit id with a
//! probability of about 3 × 10⁻⁶, and a 128-bit id with one of about
//! 10⁻²⁵: a program that cannot afford the first takes the second and
//! treats equal ids as equal values.

use ordered_float::OrderedFloat;
use sha2::Digest;
use sha2::Sha256;

use crate::intern::Id;
use crate::intern::Symbol;
use crate::intern::resolve;

/// The bits a NaN of either width hashes as.
const CANONICAL_NAN: u64 = 0x7FF8_0000_0000_0000;

/// A `hash` call's values, absorbed one at a time.
#[derive(Clone, Default)]
#[must_use]
pub struct Hasher(Sha256);

impl Hasher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Absorbs `value` by its own encoding ([`Field`]).
    pub fn field(self, value: impl Field) -> Self {
        value.absorb(self)
    }

    pub fn integer(mut self, value: i128) -> Self {
        self.0.update(b"i");
        self.0.update(value.to_be_bytes());
        self
    }

    pub fn float(mut self, value: f64) -> Self {
        let bits = match value {
            v if v.is_nan() => CANONICAL_NAN,
            // A float pattern matches by `==`, and `-0 == 0`, so this arm
            // takes both zeros.
            0.0 => 0,
            v => v.to_bits(),
        };
        self.0.update(b"f");
        self.0.update(bits.to_be_bytes());
        self
    }

    pub fn text(mut self, value: &str) -> Self {
        self.0.update(b"s");
        self.0.update((value.len() as u64).to_be_bytes());
        self.0.update(value.as_bytes());
        self
    }

    pub fn boolean(mut self, value: bool) -> Self {
        self.0.update([b'b', u8::from(value)]);
        self
    }

    /// Absorbs a 128-bit id by its bits, under a tag of its own: an
    /// integer's encoding is a signed 128 bits and cannot hold one.
    pub fn id(mut self, bits: u128) -> Self {
        self.0.update(b"d");
        self.0.update(bits.to_be_bytes());
        self
    }

    /// The 64-bit id of the values absorbed so far.
    #[must_use]
    pub fn finish(self) -> u64 {
        let digest = self.0.finalize();
        let mut head = [0; 8];
        head.copy_from_slice(&digest[..8]);
        u64::from_be_bytes(head)
    }

    /// The 128-bit id of the values absorbed so far, whose high half is
    /// their 64-bit id.
    #[must_use]
    pub fn finish128(self) -> u128 {
        let digest = self.0.finalize();
        let mut head = [0; 16];
        head.copy_from_slice(&digest[..16]);
        u128::from_be_bytes(head)
    }

    /// The 128-bit id of the values absorbed so far, interned: `hash128`.
    #[must_use]
    pub fn finish_id(self) -> Id {
        Id::of(self.finish128())
    }
}

/// A value `hash` accepts, absorbed by the encoding its kind gives it.
pub trait Field {
    fn absorb(self, hasher: Hasher) -> Hasher;
}

macro_rules! integer_field {
    ($($ty:ty),*) => {$(
        impl Field for $ty {
            #[inline]
            fn absorb(self, hasher: Hasher) -> Hasher {
                hasher.integer(i128::from(self))
            }
        }
    )*};
}

integer_field!(i8, i16, i32, i64, u8, u16, u32, u64);

impl Field for OrderedFloat<f32> {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.float(f64::from(self.0))
    }
}

impl Field for OrderedFloat<f64> {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.float(self.0)
    }
}

impl Field for f32 {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.float(f64::from(self))
    }
}

impl Field for f64 {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.float(self)
    }
}

impl Field for bool {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.boolean(self)
    }
}

impl Field for Symbol {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.text(resolve(self))
    }
}

impl Field for Id {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.id(self.bits())
    }
}

impl Field for &str {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.text(self)
    }
}

impl Field for String {
    #[inline]
    fn absorb(self, hasher: Hasher) -> Hasher {
        hasher.text(&self)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::intern::intern;

    /// Ids computed on the BEAM, as
    /// `<<id::64, _::binary>> = :crypto.hash(:sha256, encoding)`: the
    /// encoding is the module's, not this implementation's.
    #[rstest]
    #[case::nothing(Hasher::new(), 16_406_829_232_824_261_652)]
    #[case::empty_text(Hasher::new().text(""), 8_559_766_167_582_867_106)]
    #[case::text(Hasher::new().text("hello"), 17_882_697_362_519_485_994)]
    #[case::one(Hasher::new().integer(1), 16_304_050_518_116_838_669)]
    #[case::minus_one(Hasher::new().integer(-1), 12_596_678_502_499_993_939)]
    #[case::largest_u64(Hasher::new().field(u64::MAX), 5_816_329_776_564_699_570)]
    #[case::one_and_a_half(Hasher::new().float(1.5), 12_208_416_065_220_454_938)]
    #[case::truth(Hasher::new().boolean(true), 1_151_421_812_079_010_336)]
    #[case::constructor(
        Hasher::new().text("Called").integer(7).text("ctx"),
        5_487_416_791_946_292_471
    )]
    fn ids_are_the_specified_ones(#[case] hasher: Hasher, #[case] id: u64) {
        assert_eq!(hasher.finish(), id);
    }

    /// 128-bit ids computed on the BEAM, as
    /// `<<id::128, _::binary>> = :crypto.hash(:sha256, encoding)`, an id
    /// among the values as `d` and its sixteen bytes. `nested` is the id
    /// of a value that holds another's.
    #[rstest]
    #[case::nothing(Hasher::new(), 302_652_579_918_965_577_886_386_472_538_583_578_916)]
    #[case::empty_text(
        Hasher::new().text(""),
        157_899_815_824_198_774_456_252_631_403_076_753_103
    )]
    #[case::text(
        Hasher::new().text("hello"),
        329_877_541_593_997_757_422_520_266_619_698_261_676
    )]
    #[case::one(
        Hasher::new().integer(1),
        300_756_647_272_532_938_241_368_888_159_139_802_587
    )]
    #[case::minus_one(
        Hasher::new().integer(-1),
        232_367_704_514_416_272_474_726_432_419_771_226_225
    )]
    #[case::largest_u64(
        Hasher::new().field(u64::MAX),
        107_292_346_836_585_272_288_254_357_431_317_767_176
    )]
    #[case::one_and_a_half(
        Hasher::new().float(1.5),
        225_205_526_700_485_909_918_837_438_963_482_344_100
    )]
    #[case::truth(
        Hasher::new().boolean(true),
        21_239_983_488_308_396_937_659_902_433_926_230_135
    )]
    #[case::constructor(
        Hasher::new().text("Called").integer(7).text("ctx"),
        101_224_973_186_809_550_226_407_530_676_825_973_053
    )]
    #[case::an_id(
        Hasher::new().id(0),
        337_140_799_939_060_241_126_031_056_614_464_403_923
    )]
    #[case::largest_id(
        Hasher::new().id(u128::MAX),
        181_998_404_881_857_194_665_501_112_449_045_841_206
    )]
    #[case::nested(
        Hasher::new()
            .text("mfa")
            .field(Hasher::new().text("module.mod").text("Elixir.Enum").finish_id())
            .text("map")
            .integer(2),
        14_617_241_140_984_284_201_461_138_754_685_234_676
    )]
    fn wide_ids_are_the_specified_ones(#[case] hasher: Hasher, #[case] id: u128) {
        assert_eq!(hasher.clone().finish128(), id);
        assert_eq!(hasher.finish_id().bits(), id);
    }

    /// One digest gives both ids: the 64-bit one is the 128-bit one's
    /// high half.
    #[test]
    fn the_narrow_id_is_the_wide_ids_high_half() {
        let hasher = Hasher::new().text("Called").integer(7);
        assert_eq!(
            u128::from(hasher.clone().finish()),
            hasher.finish128() >> 64
        );
    }

    /// An id's tag sets it apart from the integer its bits spell.
    #[test]
    fn an_id_is_told_apart_from_an_integer() {
        assert_ne!(
            Hasher::new().id(5).finish128(),
            Hasher::new().integer(5).finish128()
        );
    }

    #[test]
    fn an_integer_hashes_by_its_value_whatever_its_width() {
        let ids = [
            Hasher::new().field(5_i8).finish(),
            Hasher::new().field(5_u16).finish(),
            Hasher::new().field(5_i32).finish(),
            Hasher::new().field(5_u64).finish(),
        ];
        assert!(ids.iter().all(|&id| id == ids[0]));
    }

    #[test]
    fn an_f32_hashes_as_the_f64_it_widens_to() {
        assert_eq!(
            Hasher::new().field(OrderedFloat(0.1_f32)).finish(),
            Hasher::new().float(f64::from(0.1_f32)).finish()
        );
    }

    #[test]
    fn values_held_equal_hash_equal() {
        assert_eq!(
            Hasher::new().float(-0.0).finish(),
            Hasher::new().float(0.0).finish()
        );
        assert_eq!(
            Hasher::new().float(f64::NAN).finish(),
            Hasher::new()
                .float(-f64::from_bits(0x7FF0_0000_0000_0001))
                .finish()
        );
    }

    #[test]
    fn a_string_hashes_alike_interned_or_not() {
        let id = Hasher::new().field("x").finish();
        assert_eq!(Hasher::new().field(intern("x")).finish(), id);
        assert_eq!(Hasher::new().field(String::from("x")).finish(), id);
    }

    /// Lengths delimit strings, so no split of the same text across two
    /// strings hashes as another split of it.
    #[test]
    fn a_split_of_one_text_is_not_another_split() {
        assert_ne!(
            Hasher::new().text("ab").text("c").finish(),
            Hasher::new().text("a").text("bc").finish()
        );
    }

    /// Tags set kinds apart where their contents coincide: the integer
    /// `1` against the bool `true`, and `1` against the float `1.0`.
    #[test]
    fn kinds_are_told_apart() {
        let one = Hasher::new().integer(1).finish();
        assert_ne!(Hasher::new().boolean(true).finish(), one);
        assert_ne!(Hasher::new().float(1.0).finish(), one);
    }

    #[test]
    fn order_matters() {
        assert_ne!(
            Hasher::new().integer(1).integer(2).finish(),
            Hasher::new().integer(2).integer(1).finish()
        );
    }
}
