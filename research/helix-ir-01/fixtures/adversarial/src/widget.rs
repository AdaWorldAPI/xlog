pub struct Widget {
    pub items: Vec<u32>,
}

impl Widget {
    pub fn new() -> Self { Self { items: vec![] } }
    pub fn insert(&mut self, x: u32) { self.items.push(x); }
    pub fn get(&self, i: usize) -> Option<u32> { self.items.get(i).copied() }
    pub fn len(&self) -> usize { self.items.len() }
    pub fn clear(&mut self) { self.items.clear(); }
}

pub trait CustomInsert {
    fn insert(&self, x: u32) -> u32;
}

impl CustomInsert for Widget {
    fn insert(&self, x: u32) -> u32 { self.items.len() as u32 + x }
}

pub struct Pair<T> {
    pub inner: T,
}

impl<T: CustomInsert> Pair<T> {
    pub fn forward(&self, x: u32) -> u32 {
        self.inner.insert(x)
    }
}

pub struct Lookalike;
impl Lookalike {
    pub fn new() -> Self { Self }
    pub fn insert(&mut self, _x: u64) {}
    pub fn len(&self) -> usize { 0 }
}
