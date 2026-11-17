//! Library-mode engines under test. Each module is one program of
//! `programs/`, compiled by the build script as a host's would be; the
//! tests drive them through the API a host has.

/// Declares a module holding the engine generated from `programs/<name>.dl`.
macro_rules! program {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        // A program need not use every item its engine offers.
        #[allow(dead_code, missing_docs)]
        pub mod $name {
            include!(concat!(env!("OUT_DIR"), "/", stringify!($name), ".rs"));
        }
    };
}

program!(
    /// A count that never ends, held to 50 rows, and what reads it.
    limit_count
);
