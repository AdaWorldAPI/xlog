//! Flat, sorted-unique arena of relation rows for the CPU path.
//!
//! Replaces `BTreeSet<Vec<u32>>` for `Rows` in `xlog-cube`: rows of one relation
//! have one width `w`, are packed contiguously in `buf` and kept sorted and
//! deduplicated in place on each batch extension. There are no BTree node
//! allocations and no per-row `Vec` heap allocations inside the arena; owned
//! `Vec<u32>` rows are materialized only where a caller consumes by value.
//!
//! Boundary only: this arena is a materialized download/decode buffer for the
//! host-facing row view, never a multiplicity or correlation carrier. In DR³,
//! multiplicity and cross-column correlation are carried by register-contract
//! coordinate addressing (row-ordinal positions binding parallel column lanes,
//! addressed per tile coordinate as `ordinal * 256 + local`) -- not by bag row
//! counts and not by payload deduplication. Position-addressed n-ary lanes in
//! the cube (`add_nary_relation`) remain the place correlation lives.

/// A set of equal-width rows stored in a contiguous, lexicographically sorted
/// and deduplicated `u32` buffer.
#[derive(Default)]
pub(crate) struct Rows {
    width: usize,
    buf: Vec<u32>,
    /// Whether the distinct zero-column row `[]` is present (arity-0 relation).
    unit: bool,
    /// Reused compaction buffer so `normalize` does not allocate per batch.
    scratch: Vec<u32>,
}

impl Rows {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Number of distinct rows currently held.
    pub(crate) fn len(&self) -> usize {
        self.buf
            .len()
            .checked_div(self.width)
            .unwrap_or(usize::from(self.unit))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.width == 0 && !self.unit
    }

    /// Membership test by binary search over the sorted arena.
    pub(crate) fn contains(&self, row: &[u32]) -> bool {
        if row.is_empty() {
            return self.width == 0 && self.unit;
        }
        if self.width == 0 || row.len() != self.width {
            return false;
        }
        let w = self.width;
        let (mut lo, mut hi) = (0usize, self.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.buf[mid * w..(mid + 1) * w].cmp(row) {
                std::cmp::Ordering::Equal => return true,
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        false
    }

    pub(crate) fn first(&self) -> Option<&[u32]> {
        if self.width != 0 && !self.buf.is_empty() {
            Some(&self.buf[..self.width])
        } else if self.width == 0 && self.unit {
            Some(&self.buf[..0])
        } else {
            None
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &[u32]> {
        let w = self.width;
        self.buf
            .chunks_exact(w.max(1))
            .take(self.buf.len().checked_div(w).unwrap_or(0))
            .chain(if self.width == 0 && self.unit {
                Some(&self.buf[..0])
            } else {
                None
            })
    }

    /// Adds a batch of rows (each an owned tuple, already produced by a rule or
    /// recipe), then restores sorted-unique order once for the whole batch.
    pub(crate) fn extend<I: IntoIterator<Item = Vec<u32>>>(&mut self, rows: I) {
        let mut added = false;
        for row in rows {
            if row.is_empty() {
                if self.width == 0 {
                    self.unit = true;
                }
                continue;
            }
            if self.width == 0 && !self.unit {
                self.width = row.len();
            }
            if self.width != 0 && row.len() == self.width {
                self.buf.extend_from_slice(&row);
                added = true;
            }
        }
        if added {
            self.normalize();
        }
    }

    fn normalize(&mut self) {
        let w = self.width;
        let n = self.buf.len() / w;
        if n <= 1 {
            return;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| {
            self.buf[a * w..(a + 1) * w].cmp(&self.buf[b * w..(b + 1) * w])
        });
        self.scratch.clear();
        let mut last: Option<usize> = None;
        for &i in &order {
            if last.is_some_and(|p| self.buf[p * w..(p + 1) * w] == self.buf[i * w..(i + 1) * w]) {
                continue;
            }
            self.scratch
                .extend_from_slice(&self.buf[i * w..(i + 1) * w]);
            last = Some(i);
        }
        std::mem::swap(&mut self.buf, &mut self.scratch);
    }
}

impl FromIterator<Vec<u32>> for Rows {
    fn from_iter<I: IntoIterator<Item = Vec<u32>>>(rows: I) -> Self {
        let mut out = Self::new();
        out.extend(rows);
        out
    }
}

impl Clone for Rows {
    fn clone(&self) -> Self {
        Self {
            width: self.width,
            buf: self.buf.clone(),
            unit: self.unit,
            scratch: Vec::new(),
        }
    }
}

impl std::fmt::Debug for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for Rows {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}
impl Eq for Rows {}

impl<'a> IntoIterator for &'a Rows {
    type Item = &'a [u32];
    type IntoIter = Box<dyn Iterator<Item = &'a [u32]> + 'a>;

    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

impl IntoIterator for Rows {
    type Item = Vec<u32>;
    type IntoIter = std::vec::IntoIter<Vec<u32>>;

    fn into_iter(self) -> Self::IntoIter {
        if self.width == 0 {
            return if self.unit {
                vec![Vec::new()]
            } else {
                Vec::new()
            }
            .into_iter();
        }
        self.buf
            .chunks_exact(self.width)
            .map(<[u32]>::to_vec)
            .collect::<Vec<Vec<u32>>>()
            .into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::Rows;

    fn oracle(mut rows: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    #[test]
    fn batches_dedup_and_stay_sorted_against_vec_oracle() {
        let batches = [
            vec![vec![3, 1, 4], vec![1, 5, 9], vec![3, 1, 4], vec![2, 6, 5]],
            vec![vec![1, 5, 9], vec![0, 0, 0], vec![9, 9, 9], vec![2, 6, 5]],
            vec![vec![0, 0, 0], vec![7, 7, 7]],
        ];
        let mut r = Rows::new();
        let mut all = Vec::new();
        for b in batches {
            all.extend(b.clone());
            r.extend(b);
            let want = oracle(all.clone());
            assert_eq!(r.len(), want.len());
            assert_eq!(r.iter().map(<[u32]>::to_vec).collect::<Vec<_>>(), want);
            assert_eq!(r.clone().into_iter().collect::<Vec<_>>(), want);
        }
        for probe in [vec![0, 0, 0], vec![3, 1, 4], vec![4, 4, 4], vec![1, 5]] {
            assert_eq!(r.contains(&probe), oracle(all.clone()).contains(&probe));
        }
        assert_eq!(r.first(), Some(&[0u32, 0, 0][..]));
    }

    #[test]
    fn default_empty_and_from_iter_and_borrowed_into_iter() {
        let empty = Rows::new();
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert!(!empty.contains(&[]));
        let mut arity0 = Rows::new();
        arity0.extend(vec![vec![], vec![]]);
        assert_eq!(arity0.len(), 1);
        assert!(!arity0.is_empty());
        assert!(arity0.contains(&[]));
        assert_eq!(arity0.first(), Some(&[][..]));
        assert_eq!(arity0.iter().count(), 1);
        assert_eq!(
            arity0.into_iter().collect::<Vec<_>>(),
            vec![Vec::<u32>::new()]
        );
        let rows: Rows = vec![vec![5u32], vec![2], vec![5], vec![9]]
            .into_iter()
            .collect();
        assert_eq!(rows.len(), 3);
        let via_ref: Vec<Vec<u32>> = (Option::from(&rows))
            .into_iter()
            .flatten()
            .map(<[u32]>::to_vec)
            .collect();
        assert_eq!(via_ref, vec![vec![2], vec![5], vec![9]]);
        assert_eq!(rows.first(), Some(&[2u32][..]));
    }

    #[test]
    fn wide_arity_rows_pack_without_per_row_containers() {
        let w = 12usize;
        let mk = |seed: u32| {
            (0..w)
                .map(|i| (seed * 31 + i as u32) % 7)
                .collect::<Vec<u32>>()
        };
        let mut r = Rows::new();
        for s in (0..80u32).rev() {
            r.extend(vec![mk(s), mk(s / 3)]);
        }
        let mut raw: Vec<Vec<u32>> = (0..80u32)
            .rev()
            .flat_map(|s| vec![mk(s), mk(s / 3)])
            .collect();
        raw = oracle(raw);
        assert_eq!(r.iter().map(<[u32]>::to_vec).collect::<Vec<_>>(), raw);
        for row in &raw {
            assert!(r.contains(row));
        }
    }
}
