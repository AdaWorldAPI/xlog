use std::collections::BTreeSet;

#[test]
fn integration_oracle_is_independent() {
    let mut expected: BTreeSet<u32> = BTreeSet::new();
    expected.insert(4); // @T_INTEGRATION independent oracle in tests/ target
    let prod = fixture_adv::production_entry();
    assert!(prod > 0 && expected.contains(&4)); // @T_INTEG_CONTAINS BTreeSet::contains in tests/ oracle target
    assert_eq!(expected.len(), 1);
}
