use std::collections::BTreeSet;

pub fn oracle_reference(values: &[u32]) -> BTreeSet<u32> {
    let mut out: BTreeSet<u32> = values.iter().copied().collect();
    out.insert(1234); // @T_UNIT_MODULE collection insert inside #[cfg(test)]-declared module file
    out
}

#[test]
fn oracle_agrees_with_len() {
    assert_eq!(oracle_reference(&[1, 2, 2]).len(), 3);
}
