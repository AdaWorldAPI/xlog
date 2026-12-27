//! State read at an ordinal: a value lane beside the number that names it, and
//! a set of labels as a presence plane.
//!
//! A relation's label, its id in the plan, and its id in the cube are small
//! numbers handed out in order. Such a number is an address already: the slot
//! is read at it, and nothing is searched, hashed, or kept sorted. Iteration
//! follows the ordinals.

use std::marker::PhantomData;

use xlog_core::RelId;

use crate::{Label, WIDE};

/// A number that addresses a slot.
pub(crate) trait Ordinal: Copy {
    fn at(self) -> usize;
    fn of(at: usize) -> Self;
}

impl Ordinal for Label {
    fn at(self) -> usize {
        usize::from(self)
    }
    fn of(at: usize) -> Self {
        at as Label
    }
}

/// How many of the lowest ids of a map: at most as many as it has positions.
impl Ordinal for u16 {
    fn at(self) -> usize {
        usize::from(self)
    }
    fn of(at: usize) -> Self {
        at as u16
    }
}

/// The compiler numbers relations from zero.
impl Ordinal for RelId {
    fn at(self) -> usize {
        self.0 as usize
    }
    fn of(at: usize) -> Self {
        RelId(at as u32)
    }
}

/// The id of a wide relation in the cube, tagged [`WIDE`]. The cube numbers
/// them from zero.
#[derive(Clone, Copy)]
pub(crate) struct WideId(pub(crate) u32);

impl Ordinal for WideId {
    fn at(self) -> usize {
        (self.0 & !WIDE) as usize
    }
    fn of(at: usize) -> Self {
        WideId(at as u32 | WIDE)
    }
}

/// Slots past this are not kept. No program numbers that many relations, and
/// an id made up by a caller must not size an allocation. A relation without a
/// slot is refused as unregistered where a rule reads it.
const SLOTS: usize = 1 << 16;

/// One value per ordinal, present or not.
#[derive(Clone, Debug)]
pub(crate) struct Lane<K, T> {
    slots: Vec<Option<T>>,
    key: PhantomData<K>,
}

impl<K, T> Default for Lane<K, T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            key: PhantomData,
        }
    }
}

impl<K: Ordinal, T> Lane<K, T> {
    pub(crate) fn get(&self, k: K) -> Option<&T> {
        self.slots.get(k.at())?.as_ref()
    }

    pub(crate) fn get_mut(&mut self, k: K) -> Option<&mut T> {
        self.slots.get_mut(k.at())?.as_mut()
    }

    pub(crate) fn has(&self, k: K) -> bool {
        self.get(k).is_some()
    }

    pub(crate) fn put(&mut self, k: K, value: T) {
        if let Some(slot) = self.slot(k) {
            *slot = Some(value);
        }
    }

    pub(crate) fn take(&mut self, k: K) -> Option<T> {
        self.slots.get_mut(k.at())?.take()
    }

    fn slot(&mut self, k: K) -> Option<&mut Option<T>> {
        let at = k.at();
        if at >= SLOTS {
            return None;
        }
        if at >= self.slots.len() {
            self.slots.resize_with(at + 1, || None);
        }
        self.slots.get_mut(at)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (K, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(at, v)| Some((K::of(at), v.as_ref()?)))
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.iter().map(|(k, _)| k)
    }

    pub(crate) fn into_iter(self) -> impl Iterator<Item = (K, T)> {
        self.slots
            .into_iter()
            .enumerate()
            .filter_map(|(at, v)| Some((K::of(at), v?)))
    }
}

impl<T: Default> Lane<Label, T> {
    /// The value at `l`, made empty when there is none. Every label has a slot.
    pub(crate) fn at(&mut self, l: Label) -> &mut T {
        self.slot(l)
            .expect("a label is one byte")
            .get_or_insert_default()
    }
}

impl<K: Ordinal, T> FromIterator<(K, T)> for Lane<K, T> {
    fn from_iter<I: IntoIterator<Item = (K, T)>>(items: I) -> Self {
        let mut lane = Self::default();
        for (k, v) in items {
            lane.put(k, v);
        }
        lane
    }
}

/// A set of labels: one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Labels([u64; 4]);

impl Labels {
    pub(crate) fn has(&self, l: Label) -> bool {
        self.0[usize::from(l) / 64] >> (l % 64) & 1 == 1
    }

    pub(crate) fn put(&mut self, l: Label) {
        self.0[usize::from(l) / 64] |= 1 << (l % 64);
    }

    /// Clears `l`; whether it was set.
    pub(crate) fn take(&mut self, l: Label) -> bool {
        let was = self.has(l);
        self.0[usize::from(l) / 64] &= !(1 << (l % 64));
        was
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }

    /// The labels in order, by their bits.
    pub(crate) fn iter(&self) -> impl Iterator<Item = Label> {
        self.0.into_iter().enumerate().flat_map(|(w, mut bits)| {
            std::iter::from_fn(move || {
                let bit = (bits != 0).then(|| bits.trailing_zeros())?;
                bits &= bits - 1;
                Some((w as u32 * 64 + bit) as Label)
            })
        })
    }
}

impl FromIterator<Label> for Labels {
    fn from_iter<I: IntoIterator<Item = Label>>(labels: I) -> Self {
        let mut set = Self::default();
        for l in labels {
            set.put(l);
        }
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_keep_every_bit_apart() {
        let some = [0, 1, 63, 64, 127, 128, 191, 192, 255];
        let mut set: Labels = some.into_iter().collect();
        assert!((0..=255).all(|l| set.has(l) == some.contains(&l)));
        assert_eq!(set.iter().collect::<Vec<_>>(), some);
        assert!(set.take(64) && !set.take(64));
        assert!(set.has(0) && set.has(128) && !set.has(64));
        assert!(!set.is_empty() && Labels::default().is_empty());
    }

    #[test]
    fn a_lane_reads_at_its_ordinal() {
        let mut lane: Lane<Label, Vec<u32>> = [(200, vec![2]), (3, vec![1])].into_iter().collect();
        lane.at(3).push(7);
        lane.at(9).push(8);
        assert_eq!(lane.get(3), Some(&vec![1, 7]));
        assert_eq!(lane.keys().collect::<Vec<_>>(), [3, 9, 200]);
        assert!(!lane.has(4) && !lane.has(255));
        assert_eq!(lane.take(3), Some(vec![1, 7]));
        assert!(lane.take(3).is_none() && lane.has(9));
    }

    #[test]
    fn an_id_out_of_range_allocates_nothing() {
        let mut lane: Lane<RelId, u8> = Lane::default();
        lane.put(RelId(u32::MAX), 1);
        lane.put(RelId(SLOTS as u32), 1);
        assert_eq!((lane.slots.len(), lane.get(RelId(u32::MAX))), (0, None));
        lane.put(RelId(SLOTS as u32 - 1), 1);
        assert!(lane.has(RelId(SLOTS as u32 - 1)));
    }
}
