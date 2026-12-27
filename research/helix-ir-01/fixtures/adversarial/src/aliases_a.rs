use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
pub type PubMap = BTreeMap<u32, u32>;
pub type ChainTop = ChainMid;
pub type ChainMid = ChainBase;
pub type ChainBase = HashSet<u16>;
pub(crate) type CrateSet = BTreeSet<u64>;
pub type ImportedRenamed = RenamedBTree<u8>;
use std::collections::BTreeSet as RenamedBTree;

mod private_mod {
    pub type HiddenInPrivateMod = std::collections::HashMap<u32, u64>;
}
pub use private_mod::HiddenInPrivateMod as ReExportedPrivPath;

pub fn unused_hash_hint() {
    let _ = core::mem::size_of::<HashMap<u8, u8>>();
}
