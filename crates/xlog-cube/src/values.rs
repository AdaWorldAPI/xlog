//! Typed columns. An id is all the cube sees; what value it stands for is
//! read here, by the type of the column.
//!
//! - `u32`, `u64` and symbols: the id is the number (a `u64` past `u32` is
//!   refused when it is put).
//! - `i32`, `f32` and `bool`: the id is the value's bits.
//! - `i64` and `f64`: the id is the value's place in a value lane, which holds
//!   the bits there, so a value is read at its id. The values put come first,
//!   in order; a value a rule computes is appended.
//!
//! Equal values get equal ids and different values different ones, as XLOG
//! tells them apart: `-0.0` is not `0.0`, and two NaNs with the same bits are
//! equal. So a join needs no types. An order is made by XLOG's own
//! [`compare_arithmetic_values`], once per id of the map for a constant and
//! once per pair of ids for two columns.
//!
//! A relation put as plain ids (`put_relation` and its siblings) says nothing
//! about types. A comparison of any type but `u32` and `u64` therefore runs
//! only when every relation put that way is declared
//! ([`CubeExecutor::declare`]) and has no column of that type.

use std::fmt;

use xlog_core::{f64_total_order_key, symbol, ScalarType};
use xlog_ir::{CompareOp, ConstValue, Expr};
use xlog_logic::ast::CompOp;
use xlog_logic::{compare_arithmetic_values, ArithmeticValue};

use crate::{binary, distinct, refs, CubeExecutor};

/// Why [`CubeExecutor::put_values`] refused rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueRefusal {
    /// A row has another number of columns than the types given.
    Width,
    /// A value of another type than its column.
    Type(ScalarType),
    /// A `u64` value past `u32::MAX`.
    Range(u64),
}

impl fmt::Display for ValueRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueRefusal::Width => write!(f, "a row of another width than its types"),
            ValueRefusal::Type(t) => write!(f, "a value that is no {t:?} in a {t:?} column"),
            ValueRefusal::Range(v) => write!(f, "{v} is past the ids a u64 column may hold"),
        }
    }
}

impl std::error::Error for ValueRefusal {}

/// Rows of a typed relation: each cell the bits of its value.
#[derive(Debug)]
pub(crate) struct Typed {
    types: Vec<ScalarType>,
    rows: Vec<Vec<u64>>,
}

/// The number of a scalar type.
pub(crate) fn slot(t: ScalarType) -> usize {
    match t {
        ScalarType::U32 => 0,
        ScalarType::U64 => 1,
        ScalarType::I32 => 2,
        ScalarType::I64 => 3,
        ScalarType::F32 => 4,
        ScalarType::F64 => 5,
        ScalarType::Bool => 6,
        ScalarType::Symbol => 7,
    }
}

/// How many scalar types there are.
pub(crate) const TYPES: usize = 8;

/// Whether an id of this type is its number, whoever put it.
pub(crate) fn plain(t: ScalarType) -> bool {
    matches!(t, ScalarType::U32 | ScalarType::U64)
}

/// The bits of the values that are named by their place.
#[derive(Clone, Debug, Default)]
pub(crate) struct Values {
    i64s: Vec<u64>,
    f64s: Vec<u64>,
}

impl Values {
    /// How many values are named by their place.
    pub(crate) fn named(&self) -> usize {
        self.i64s.len() + self.f64s.len()
    }

    /// The value the id `id` stands for in a column of type `t`; `None` for an
    /// id no value of that type has.
    pub(crate) fn read(&self, id: u32, t: ScalarType) -> Option<ArithmeticValue> {
        let ranked = |lane: &[u64]| lane.get(id as usize).copied();
        Some(match t {
            ScalarType::U32 => ArithmeticValue::U32(id),
            ScalarType::U64 => ArithmeticValue::U64(u64::from(id)),
            ScalarType::I32 => ArithmeticValue::I32(id as i32),
            ScalarType::I64 => ArithmeticValue::I64(ranked(&self.i64s)? as i64),
            ScalarType::F32 => ArithmeticValue::F32(f32::from_bits(id)),
            ScalarType::F64 => ArithmeticValue::F64(f64::from_bits(ranked(&self.f64s)?)),
            ScalarType::Bool if id > 1 => return None,
            ScalarType::Bool => ArithmeticValue::Bool(id == 1),
            ScalarType::Symbol => ArithmeticValue::Symbol(id),
        })
    }

    /// The id of a value, which joins the lane when it is new there; `None`
    /// for a value no id stands for.
    pub(crate) fn id_of(&mut self, v: &ArithmeticValue) -> Option<u32> {
        fn place(lane: &mut Vec<u64>, bits: u64) -> Option<u32> {
            let at = lane.iter().position(|&b| b == bits).unwrap_or(lane.len());
            if at == lane.len() {
                lane.push(bits);
            }
            u32::try_from(at).ok()
        }
        match v {
            ArithmeticValue::U32(v) | ArithmeticValue::Symbol(v) => Some(*v),
            ArithmeticValue::U64(v) => u32::try_from(*v).ok(),
            ArithmeticValue::I32(v) => Some(*v as u32),
            ArithmeticValue::F32(v) => Some(v.to_bits()),
            ArithmeticValue::Bool(v) => Some(u32::from(*v)),
            ArithmeticValue::I64(v) => place(&mut self.i64s, *v as u64),
            ArithmeticValue::F64(v) => place(&mut self.f64s, v.to_bits()),
            ArithmeticValue::String(_) => None,
        }
    }
}

/// The bits of `v` in a column of type `t`.
fn bits(v: &ConstValue, t: ScalarType) -> Result<u64, ValueRefusal> {
    Ok(match (t, v) {
        (ScalarType::U32, ConstValue::U32(v)) => u64::from(*v),
        (ScalarType::U64, ConstValue::U64(v)) if *v > u64::from(u32::MAX) => {
            return Err(ValueRefusal::Range(*v))
        }
        (ScalarType::U64, ConstValue::U64(v)) => *v,
        (ScalarType::I32, ConstValue::I32(v)) => u64::from(*v as u32),
        (ScalarType::I64, ConstValue::I64(v)) => *v as u64,
        (ScalarType::F32, ConstValue::F32(v)) => u64::from(v.to_bits()),
        (ScalarType::F64, ConstValue::F64(v)) => v.to_bits(),
        (ScalarType::Bool, ConstValue::Bool(v)) => u64::from(*v),
        (ScalarType::Symbol, ConstValue::Symbol(v)) => u64::from(symbol::intern(v)),
        _ => return Err(ValueRefusal::Type(t)),
    })
}

/// `left op right`, as XLOG compares them; `None` for values it does not
/// compare.
pub(crate) fn compare(left: &ArithmeticValue, op: CompOp, right: &ArithmeticValue) -> Option<bool> {
    compare_arithmetic_values(left, op, right).ok()
}

/// A comparison `col op v`.
#[derive(Clone, Debug)]
pub(crate) struct Test {
    pub(crate) op: CompareOp,
    pub(crate) v: ArithmeticValue,
    /// The type of the constant, which the compiler gives the column's type.
    pub(crate) t: ScalarType,
}

impl Test {
    /// Whether a number passes. Only for constants that are [`plain`].
    pub(crate) fn passes(&self, n: u32) -> bool {
        let (n, v) = match self.v {
            ArithmeticValue::U32(v) => (u64::from(n), u64::from(v)),
            ArithmeticValue::U64(v) => (u64::from(n), v),
            _ => return false,
        };
        match self.op {
            CompareOp::Eq => n == v,
            CompareOp::Ne => n != v,
            CompareOp::Lt => n < v,
            CompareOp::Le => n <= v,
            CompareOp::Gt => n > v,
            CompareOp::Ge => n >= v,
        }
    }

    /// The column and the test of a comparison with a constant, which may
    /// stand on either side.
    pub(crate) fn of(predicate: &Expr) -> Option<(usize, Self)> {
        let Expr::Compare { left, op, right } = predicate else {
            return None;
        };
        let (c, op, v) = match (left.as_ref(), right.as_ref()) {
            (Expr::Column(c), Expr::Const(v)) => (*c, *op, v),
            (Expr::Const(v), Expr::Column(c)) => (*c, mirrored(*op), v),
            _ => return None,
        };
        let v = ArithmeticValue::from_const(v);
        let t = v.scalar_type()?;
        Some((c, Self { op, v, t }))
    }
}

/// `left < right`, or `left <= right` when not `strict`, between two columns.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Order {
    pub(crate) left: usize,
    pub(crate) right: usize,
    pub(crate) strict: bool,
}

impl Order {
    pub(crate) fn of(predicate: &Expr) -> Option<Self> {
        let Expr::Compare { left, op, right } = predicate else {
            return None;
        };
        let (Expr::Column(a), Expr::Column(b)) = (left.as_ref(), right.as_ref()) else {
            return None;
        };
        let (left, right, strict) = match op {
            CompareOp::Lt => (*a, *b, true),
            CompareOp::Le => (*a, *b, false),
            CompareOp::Gt => (*b, *a, true),
            CompareOp::Ge => (*b, *a, false),
            CompareOp::Eq | CompareOp::Ne => return None,
        };
        Some(Self {
            left,
            right,
            strict,
        })
    }
}

/// The operator with its sides exchanged.
fn mirrored(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Lt => CompareOp::Gt,
        CompareOp::Le => CompareOp::Ge,
        CompareOp::Gt => CompareOp::Lt,
        CompareOp::Ge => CompareOp::Le,
        CompareOp::Eq | CompareOp::Ne => op,
    }
}

impl CubeExecutor {
    /// The types of a relation's columns, as `Compiler::schemas` has them. An
    /// order between two columns needs them, for derived relations too; so
    /// does [`Self::values`].
    pub fn declare(&mut self, name: &str, types: &[ScalarType]) {
        match self.declared.iter_mut().find(|(n, _)| n == name) {
            Some((_, known)) => *known = types.to_vec(),
            None => self.declared.push((name.to_string(), types.to_vec())),
        }
    }

    /// A relation given as typed rows of any width. It replaces what was put
    /// for `name` before, and declares its columns. A repeated row counts
    /// once.
    pub fn put_values(
        &mut self,
        name: &str,
        types: &[ScalarType],
        rows: &[&[ConstValue]],
    ) -> Result<(), ValueRefusal> {
        let rows = rows.iter().map(|row| {
            if row.len() != types.len() {
                return Err(ValueRefusal::Width);
            }
            let cells = row.iter().zip(types);
            cells.map(|(v, &t)| bits(v, t)).collect()
        });
        let rows = rows.collect::<Result<_, _>>()?;
        self.declare(name, types);
        let types = types.to_vec();
        self.put(name).typed = Some(Typed { types, rows });
        Ok(())
    }

    /// Whether some typed relation has a column of a type in `ts`.
    pub(crate) fn holds_typed(&self, ts: &[ScalarType]) -> bool {
        let typed = self.host.iter().filter_map(|(_, g)| g.typed.as_ref());
        typed
            .flat_map(|r| &r.types)
            .any(|t| ts.iter().any(|x| x == t))
    }

    /// Give the values put their ids, and the typed relations their rows.
    pub(crate) fn number_values(&mut self) {
        /// The bits of every value of type `t`, in order, each once; and, in
        /// the same pass, the rank of each cell written over its bits.
        fn rank(typed: &mut [Typed], t: ScalarType, key: fn(u64) -> u64) -> Vec<u64> {
            let mut cells: Vec<(u64, &mut u64)> = Vec::new();
            for Typed { types, rows } in typed {
                for row in rows {
                    let row = row.iter_mut().zip(types.iter());
                    cells.extend(row.filter(|(_, x)| **x == t).map(|(v, _)| (key(*v), v)));
                }
            }
            cells.sort_unstable_by_key(|c| c.0);
            let mut lane: Vec<u64> = Vec::new();
            let mut last = None;
            for (k, cell) in cells {
                if last != Some(k) {
                    last = Some(k);
                    lane.push(*cell);
                }
                *cell = lane.len() as u64 - 1;
            }
            lane
        }
        let given = self.host.iter().filter_map(|(_, g)| g.typed.as_ref());
        let mut typed: Vec<Typed> = given
            .map(|r| Typed {
                types: r.types.clone(),
                rows: r.rows.clone(),
            })
            .collect();
        self.read = Values {
            i64s: rank(&mut typed, ScalarType::I64, |v| v ^ 1 << 63),
            f64s: rank(&mut typed, ScalarType::F64, |v| {
                f64_total_order_key(f64::from_bits(v))
            }),
        };
        let given = self.host.iter_mut().map(|(_, g)| g);
        for (given, r) in given.filter(|g| g.typed.is_some()).zip(typed) {
            let rows = distinct(
                r.rows
                    .iter()
                    .map(|row| row.iter().map(|&v| v as u32).collect()),
            );
            (given.pairs, given.set, given.wide, given.truth) = match r.types.len() {
                0 => (None, None, None, Some(!rows.is_empty())),
                1 => (None, Some(rows.concat()), None, None),
                2 => (binary(&refs(&rows)), None, None, None),
                k => (None, None, Some((k, rows)), None),
            };
        }
    }

    /// The first relation put as plain ids that may hold values of type `t`.
    pub(crate) fn untyped(&self, t: ScalarType) -> Option<&str> {
        if plain(t) {
            return None;
        }
        let ids = self.host.iter().filter(|(_, g)| {
            g.typed.is_none()
                && (g.pairs.as_ref().is_some_and(|r| !r.is_empty())
                    || g.set.as_ref().is_some_and(|r| !r.is_empty())
                    || g.wide.as_ref().is_some_and(|(_, r)| !r.is_empty()))
        });
        let mut ids = ids.map(|(n, _)| n.as_str());
        ids.find(|n| {
            // The seeds of the plan's own demand are numbers.
            !self.seeds.iter().any(|s| s == n)
                && self.types_of(n).is_none_or(|types| types.contains(&t))
        })
    }

    /// The declared types of a relation's columns.
    pub(crate) fn types_of(&self, name: &str) -> Option<&[ScalarType]> {
        let known = self.declared.iter().find(|(n, _)| n == name)?;
        Some(&known.1)
    }

    /// [`Self::relation`] with each id read as its column's type. `None` for a
    /// relation that is not declared, or that may hold ids that say nothing
    /// about their values.
    pub fn values(&self, name: &str) -> Option<Vec<Vec<ConstValue>>> {
        let types = self.types_of(name)?;
        if types.iter().any(|&t| self.untyped(t).is_some()) {
            return None;
        }
        let cell = |(&id, &t): (&u32, &ScalarType)| {
            Some(match self.read.read(id, t)? {
                ArithmeticValue::U32(v) => ConstValue::U32(v),
                ArithmeticValue::U64(v) => ConstValue::U64(v),
                ArithmeticValue::I32(v) => ConstValue::I32(v),
                ArithmeticValue::I64(v) => ConstValue::I64(v),
                ArithmeticValue::F32(v) => ConstValue::F32(v),
                ArithmeticValue::F64(v) => ConstValue::F64(v),
                ArithmeticValue::Bool(v) => ConstValue::Bool(v),
                ArithmeticValue::Symbol(v) => ConstValue::Symbol(symbol::resolve_checked(v)?),
                ArithmeticValue::String(_) => return None,
            })
        };
        let rows = self.relation(name)?;
        rows.iter()
            .map(|row| {
                let cells = (row.len() == types.len()).then(|| row.iter().zip(types))?;
                cells.map(cell).collect()
            })
            .collect()
    }
}
