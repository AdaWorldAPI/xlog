// Ordinary non-test function in src/ (compiled in production library target):
// syntactically production scope, but never called from production_entry() at runtime.
pub fn helper_unscoped(s: &mut std::collections::BTreeSet<u32>) {
    s.insert(77); // @H_UNSCOPED compiled in production, only called by tests
}

pub fn target_btree(s: &mut std::collections::BTreeSet<u32>) {
    s.insert(555); // @S_TARGET_BTREE inside target_btree, production item scope, not initially called from prod
}
