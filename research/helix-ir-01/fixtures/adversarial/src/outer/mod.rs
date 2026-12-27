// Private alias to parent module `outer`: visible to child module `outer::child`
// in a DIFFERENT file, never `pub`, never `pub(crate)`.
type ChildShared = std::collections::BTreeSet<u32>;

pub mod child;

pub fn make_shared() -> ChildShared {
    ChildShared::from([1, 2])
}
