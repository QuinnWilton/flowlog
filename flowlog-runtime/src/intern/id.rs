//! 128-bit ids, interned.
//!
//! An `id128` column holds an [`Id`]: the 32-bit key of a 128-bit value in
//! a table shared by every engine in the process, as a `string` column
//! holds a [`Symbol`](super::Symbol) under interning. A row then carries
//! an id in a quarter of its bits, and two ids are compared by their keys.
//!
//! The table never frees a value or gives its key to another, so a key is
//! good for the life of the process and in no other: an id leaves the
//! process as its 128 bits ([`Id::bits`]), which every process agrees on.

use std::cell::Cell;
use std::num::NonZeroU32;
use std::sync::LazyLock;

use dashmap::DashMap;
use rustc_hash::FxBuildHasher;
use serde::Deserialize;
use serde::Serialize;

/// The key of an interned 128-bit id: its position in the shared table,
/// plus one.
///
/// Two keys are equal exactly when their bits are. Keys order by position,
/// the order in which the process first met their bits, which no program
/// can ask for: ids have no order in the language. The representation is a
/// `NonZeroU32`, so an `Option<Id>` costs no more than an `Id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
#[repr(transparent)]
pub struct Id(NonZeroU32);

/// A thread-safe table of 128-bit values, each stored once and numbered in
/// the order the table first received it.
#[derive(Default)]
struct Table {
    keys: DashMap<u128, Id, FxBuildHasher>,
    bits: boxcar::Vec<u128>,
}

/// The ids of every FlowLog engine in the process. Process-local, as the
/// string interner is: keys of two processes are not comparable.
static TABLE: LazyLock<Table> = LazyLock::new(Table::default);

// A lookup in `TABLE` takes a read lock on a `DashMap` shard, and
// generated code interns per row: an id literal in a rule is interned for
// every row the rule tests, and all workers then write the one lock word
// its shard has. Each thread therefore answers repeated lookups from a
// cache of its own, as the string interner does and for the same reason
// (see `super::CACHE_SLOTS`): direct-mapped, a miss overwriting its slot,
// never stale because the table frees nothing. Reading an id's bits takes
// no lock and has no cache.

/// Slot count of the per-thread cache: each slot takes 32 bytes, so a
/// thread that interns ids holds 128 KiB. A power of two, so that `%`
/// compiles to a mask; tests use a handful, so that a few ids already
/// evict one another.
const CACHE_SLOTS: usize = if cfg!(test) { 1 << 4 } else { 1 << 12 };

/// A cached answer: `id` is `None` until the slot is filled.
#[derive(Clone, Copy)]
struct Slot {
    bits: u128,
    id: Option<Id>,
}

thread_local! {
    static CACHE: Box<[Cell<Slot>]> =
        vec![Cell::new(Slot { bits: 0, id: None }); CACHE_SLOTS].into_boxed_slice();
}

impl Table {
    // Out of line, so that the code generated for each `Id::of` carries the
    // cache lookup but not the shared table's lookup and insertion.
    #[inline(never)]
    fn intern(&self, bits: u128) -> Id {
        if let Some(id) = self.keys.get(&bits) {
            return *id;
        }
        *self.keys.entry(bits).or_insert_with(|| {
            let index = self.bits.push(bits);
            Id::from_index(index)
                .unwrap_or_else(|| panic!("id interner cannot hold more than {} ids", u32::MAX))
        })
    }

    fn resolve(&self, id: Id) -> Option<u128> {
        self.bits.get(id.index()).copied()
    }
}

impl Id {
    /// Returns the id whose bits are `bits`, storing them first if no
    /// thread has yet. Every thread receives the same id for the same
    /// bits.
    ///
    /// # Panics
    ///
    /// If `bits` is new and the shared table already holds `u32::MAX` ids.
    #[must_use]
    #[inline]
    pub fn of(bits: u128) -> Self {
        // Both halves pick the slot: a hash's low bits may be given over
        // to a tag, and a small literal has no high ones.
        let slot = (bits ^ bits >> 64) as usize % CACHE_SLOTS;
        CACHE.with(|cache| {
            let cached = cache[slot].get();
            if let Some(id) = cached.id
                && cached.bits == bits
            {
                return id;
            }
            let id = TABLE.intern(bits);
            cache[slot].set(Slot { bits, id: Some(id) });
            id
        })
    }

    /// Returns the 128 bits this id stands for.
    ///
    /// # Panics
    ///
    /// If no bits were interned under this id.
    #[must_use]
    #[inline]
    pub fn bits(self) -> u128 {
        TABLE
            .resolve(self)
            .unwrap_or_else(|| panic!("no bits were interned under id {}", self.ordinal()))
    }

    /// Returns the low 64 bits of the id: `id_low`.
    #[must_use]
    #[inline]
    pub fn low(self) -> u64 {
        // Truncation is the meaning.
        self.bits() as u64
    }

    /// Returns this id with its low `width` bits replaced by the low
    /// `width` bits of `low`: `id_with`.
    ///
    /// `width` is held to what a 64-bit `low` can fill: one below 0 is
    /// taken as 0, which leaves the id as it is, and one above 64 as 64. A
    /// negative `low` gives its two's complement bits.
    #[must_use]
    #[inline]
    pub fn with(self, width: impl Into<i128>, low: impl Into<i128>) -> Self {
        let width = width.into().clamp(0, 64);
        let mask = (1_u128 << width) - 1;
        // A sign-extended `low` is cut to the bits the mask keeps.
        let low = low.into() as u128;
        Self::of(self.bits() & !mask | low & mask)
    }

    /// Returns the position of the id's bits in the shared table.
    #[must_use]
    pub fn index(self) -> usize {
        self.0.get() as usize - 1
    }

    /// Returns the id's number, its position plus one.
    #[must_use]
    pub fn ordinal(self) -> u32 {
        self.0.get()
    }

    /// Returns the id numbered `ordinal`, or `None` for zero, which
    /// numbers no id. The id need not have bits yet.
    #[must_use]
    pub fn from_ordinal(ordinal: u32) -> Option<Self> {
        NonZeroU32::new(ordinal).map(Self)
    }

    /// Returns the id of the bits at `index`, or `None` if `index` lies
    /// beyond the last position an id can name.
    #[must_use]
    fn from_index(index: usize) -> Option<Self> {
        let key = u32::try_from(index).ok()?.checked_add(1)?;
        NonZeroU32::new(key).map(Self)
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use rstest::rstest;

    use super::*;

    #[test]
    fn an_id_stands_for_the_bits_it_was_made_of() {
        assert_eq!(Id::of(u128::MAX - 7).bits(), u128::MAX - 7);
    }

    #[test]
    fn the_same_bits_receive_one_id_and_other_bits_another() {
        assert_eq!(Id::of(1 << 100), Id::of(1 << 100));
        assert_ne!(Id::of(1 << 100), Id::of(1 << 101));
    }

    /// Two values that agree in their low 64 bits are two ids: the table
    /// keys on all 128.
    #[test]
    fn ids_that_share_their_low_half_differ() {
        let low = 0xDEAD_BEEF_u128;
        assert_ne!(Id::of(low), Id::of(low | 1 << 64));
        assert_eq!(Id::of(low).low(), Id::of(low | 1 << 64).low());
    }

    #[test]
    fn an_id_roundtrips_through_its_ordinal() {
        let id = Id::of(41);
        assert_eq!(Id::from_ordinal(id.ordinal()), Some(id));
        assert_eq!(Id::from_ordinal(0), None);
    }

    #[test]
    fn a_new_thread_agrees_on_ids_and_bits() {
        let id = Id::of(0xFEED << 70);
        let (same, bits) = thread::spawn(move || (Id::of(0xFEED << 70), id.bits()))
            .join()
            .expect("the other thread panicked");
        assert_eq!((same, bits), (id, 0xFEED << 70));
    }

    /// Many threads interning the same new values at once agree on one id
    /// for each.
    #[test]
    fn racing_threads_agree() {
        let base = 0xABCD_u128 << 96;
        let handles: Vec<_> = (0..8)
            .map(|_| {
                thread::spawn(move || (0..1_000).map(|i| Id::of(base + i)).collect::<Vec<_>>())
            })
            .collect();
        let ids: Vec<Vec<Id>> = handles
            .into_iter()
            .map(|handle| handle.join().expect("an interning thread panicked"))
            .collect();
        assert!(ids.iter().all(|other| *other == ids[0]));
        for (i, id) in ids[0].iter().enumerate() {
            assert_eq!(id.bits(), base + i as u128);
        }
    }

    /// Twice as many ids as slots: by pigeonhole, slots answer for more
    /// than one id, and the second pass finds answers evicted.
    #[test]
    fn evicted_ids_keep_their_keys() {
        let base = 0x5EED_u128 << 80;
        let all: Vec<u128> = (0..2 * CACHE_SLOTS as u128).map(|i| base + i).collect();
        let ids: Vec<Id> = all.iter().map(|&bits| Id::of(bits)).collect();
        for (&bits, &id) in all.iter().zip(&ids) {
            assert_eq!(Id::of(bits), id);
            assert_eq!(id.bits(), bits);
        }
    }

    const HIGH: u128 = 0x0123_4567_89AB_CDEF << 64;

    // Cases: bits, width, low, the bits of the result.
    #[rstest]
    #[case::two_bits(HIGH | 0xFF, 2, 1, HIGH | 0xFD)]
    #[case::a_byte(HIGH | 0xABCD, 8, 3, HIGH | 0xAB03)]
    #[case::low_cut_to_the_width(HIGH, 4, 0x1F, HIGH | 0xF)]
    #[case::no_bits(HIGH | 9, 0, 0xFF, HIGH | 9)]
    #[case::the_low_half(HIGH | 9, 64, 5, HIGH | 5)]
    #[case::past_the_low_half(HIGH | 9, 200, 5, HIGH | 5)]
    #[case::a_negative_width(HIGH | 9, -3, 5, HIGH | 9)]
    #[case::a_negative_low(HIGH, 8, -1, HIGH | 0xFF)]
    fn with_replaces_low_bits(
        #[case] bits: u128,
        #[case] width: i64,
        #[case] low: i64,
        #[case] expected: u128,
    ) {
        assert_eq!(Id::of(bits).with(width, low).bits(), expected);
    }

    /// The operands are integers of any type, as the language's are.
    #[test]
    fn with_takes_integers_of_any_type() {
        let id = Id::of(HIGH | 0xFF);
        assert_eq!(id.with(4_u8, 1_i32), id.with(4_i64, 1_u64));
        assert_eq!(
            id.with(64_u64, u64::MAX).bits(),
            HIGH | u128::from(u64::MAX)
        );
    }

    #[test]
    #[should_panic(expected = "no bits were interned under id")]
    fn the_bits_of_an_id_never_interned_panic() {
        let _ = Id::from_ordinal(u32::MAX)
            .expect("a nonzero ordinal")
            .bits();
    }
}
