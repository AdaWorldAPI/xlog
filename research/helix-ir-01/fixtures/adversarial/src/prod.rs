use crate::aliases_a::{ChainTop, CrateSet, ImportedRenamed, PubMap, ReExportedPrivPath};
use crate::outer::child::child_mutation;
use crate::outer::make_shared;
use crate::shadow_mod::Coll;
use crate::widget::Widget;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

type LocalPrivate = HashMap<String, u32>;

pub fn run_production() -> u32 {
    let mut total = 0u32;
    // @PROD_PATH_ANCHOR
    total += step_public_alias();
    total += step_chain();
    total += step_crate_set();
    total += step_import_renamed();
    total += step_reexported();
    total += step_private_map();
    total += step_cross_module_private();
    total += step_decoy_shadow();
    total += step_decoy_widget();
    total += step_generic_pair(7);
    total += step_dead_branch(false);
    total += step_method_swap();
    total
}

fn step_public_alias() -> u32 {
    let mut m: PubMap = PubMap::new();
    m.insert(1, 10); // @S_PUB_ALIAS method-only call on variable typed by pub alias
    m.get(&1).copied().unwrap_or(0) // @S_GET method-only read op on BTreeMap alias
}

fn step_chain() -> u32 {
    let mut s: ChainTop = ChainTop::new();
    s.insert(5); // @S_CHAIN3 3-hop transitive alias ChainTop -> ChainMid -> ChainBase -> HashSet
    s.len() as u32
}

fn step_crate_set() -> u32 {
    let mut c: CrateSet = CrateSet::new();
    c.insert(42); // @S_CRATESET pub(crate) alias receiver
    c.len() as u32
}

fn step_import_renamed() -> u32 {
    let mut r: ImportedRenamed = ImportedRenamed::new();
    r.insert(3); // @S_IMP_REN type alias whose RHS is a `use ... as` import rename
    r.len() as u32
}

fn step_reexported() -> u32 {
    let mut h: ReExportedPrivPath = ReExportedPrivPath::new();
    h.insert(11, 4); // @S_REEXPORT alias to pub item inside a private module
    h.len() as u32
}

fn step_private_map() -> u32 {
    let mut local: LocalPrivate = LocalPrivate::new();
    local.insert("a".to_string(), 1); // @S_LOCAL_PRIV private alias in same file
    let direct = HashSet::from([1u32, 2]);
    local.len() as u32 + direct.len() as u32
}

fn step_cross_module_private() -> u32 {
    let mut s = make_shared();
    child_mutation(&mut s); // static call edge to fn with private-alias typed parameter
    let mut direct_local: std::collections::BTreeSet<u32> = make_shared();
    direct_local.extend(s.iter().copied()); // @S_EXTEND direct collection extend plus nested iter call on same line
    let mut probe: BTreeSet<u32> = BTreeSet::new();
    for v in direct_local.iter() {
        probe.insert(*v); // @S_LOOP_INNER method-only insert in loop body
    }
    probe.len() as u32
}

fn step_decoy_shadow() -> u32 {
    // File imports `Coll` struct explicitly, yet crate has `pub type PubMap` etc.
    // Here `Coll` is a unit struct with an inherent `insert` method.
    let c: Coll = Coll;
    c.insert(99) // @N_STRUCT_COLL unrelated struct named like crate alias test token
}

fn step_decoy_widget() -> u32 {
    let mut w = Widget::new();
    w.insert(8); // @N_WIDGET_METHOD inherent Widget::insert, method name identical to BTreeSet::insert
    w.get(0).unwrap_or(0)
}

fn step_generic_pair(x: u32) -> u32 {
    let p: crate::widget::Pair<Widget> = crate::widget::Pair { inner: Widget::new() };
    let _ = p.forward(x);
    x
}

fn step_dead_branch(flag: bool) -> u32 {
    if flag {
        let mut hidden_at_runtime = HashMap::new();
        hidden_at_runtime.insert(1u32, 1u32); // @S_UNEXEC_BRANCH statically present & call-reachable, never executed in run_production
        return hidden_at_runtime.len() as u32;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_test_oracle_and_methods() {
        let mut expected = BTreeSet::new();
        expected.insert(1); // @T_INLINE_CFGTEST method-only call in #[cfg(test)] module
        let local_btree: BTreeMap<u8, u8> = BTreeMap::new(); // @T_INLINE_TYPE inline test type mention
        assert_eq!(local_btree.len(), 0);
        let mut h = helper_unscoped_vec();
        crate::helper_unscoped::helper_unscoped(&mut h);
        assert!(h.contains(&77)); // @T_SET_CONTAINS BTreeSet::contains in unit test scope
    }

    fn helper_unscoped_vec() -> BTreeSet<u32> {
        BTreeSet::new()
    }
}

fn step_method_swap() -> u32 {
    let mut s: HashSet<u32> = HashSet::new();
    let mut w = Widget::new();
    s.clear(); // @M_SWAP method invocation swap target between HashSet and Widget
    let _ = w.len();
    s.len() as u32
}
