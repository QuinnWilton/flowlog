//! Library-mode engines under test. Each module is one program of
//! `programs/`, compiled by the build script as a host's would be; the
//! tests drive them through the API a host has.

/// Declares a module holding the engine generated from `programs/<name>.dl`.
macro_rules! program {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        // A program need not use every item its engine offers, and these
        // tests are of what generated code does, not of how it reads.
        #[allow(dead_code, missing_docs, clippy::all)]
        pub mod $name {
            include!(concat!(env!("OUT_DIR"), "/", stringify!($name), ".rs"));
        }
    };
}

program!(
    /// A count that never ends, held to 50 rows, and what reads it.
    limit_count
);
program!(
    /// A closure held to six rows, over edges that come and go.
    limit_swap
);
program!(
    /// Shortest distances over static edges, held to three nodes.
    limit_dist_static
);
program!(
    /// Shortest distances over edges that come and go, held to three
    /// nodes.
    limit_dist_mutable
);
program!(
    /// A relation outside any loop, held to three rows.
    limit_pairs
);
