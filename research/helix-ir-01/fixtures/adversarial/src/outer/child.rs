use super::ChildShared;

pub fn child_mutation(s: &mut ChildShared) {
    s.insert(9); // @S_CHILD_METHOD cross-module private alias, method-only statement
}

pub fn child_type_mention(s: &ChildShared) -> usize {
    let local_ref: &ChildShared = s; // @S_CHILD_SIG local binding through private cross-module alias
    local_ref.len()
}
