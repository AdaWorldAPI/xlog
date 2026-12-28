//! Allocation attribution across execution and row download boundaries using
//! public executor APIs only. Separates fresh allocations, reallocations,
//! requested fresh bytes, peak live heap delta, and wall time. Uses no map or
//! set containers.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

thread_local! {
    static FRESH_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static REALLOCS: Cell<u64> = const { Cell::new(0) };
    static FRESH_BYTES: Cell<u64> = const { Cell::new(0) };
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK_LIVE: Cell<i64> = const { Cell::new(0) };
    static BASE_LIVE: Cell<i64> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let ptr = System.alloc(l);
        if !ptr.is_null() {
            FRESH_ALLOCS.with(|c| c.set(c.get() + 1));
            FRESH_BYTES.with(|c| c.set(c.get() + l.size() as u64));
            LIVE.with(|c| {
                c.set(c.get() + l.size() as i64);
                PEAK_LIVE.with(|p| p.set(p.get().max(c.get())));
            });
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, l: Layout) {
        LIVE.with(|c| c.set(c.get() - l.size() as i64));
        System.dealloc(ptr, l);
    }
    unsafe fn realloc(&self, ptr: *mut u8, l: Layout, ns: usize) -> *mut u8 {
        let np = System.realloc(ptr, l, ns);
        if !np.is_null() {
            REALLOCS.with(|c| c.set(c.get() + 1));
            LIVE.with(|c| {
                c.set(c.get() + ns as i64 - l.size() as i64);
                PEAK_LIVE.with(|p| p.set(p.get().max(c.get())));
            });
        }
        np
    }
}

#[global_allocator]
static GA: Counting = Counting;

fn reset() {
    FRESH_ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    FRESH_BYTES.with(|c| c.set(0));
    PEAK_LIVE.with(|p| p.set(LIVE.with(|l| l.get())));
    BASE_LIVE.with(|b| b.set(LIVE.with(|l| l.get())));
}

fn metrics() -> (u64, u64, u64, i64) {
    (
        FRESH_ALLOCS.with(|c| c.get()),
        REALLOCS.with(|c| c.get()),
        FRESH_BYTES.with(|c| c.get()),
        PEAK_LIVE.with(|p| p.get()) - BASE_LIVE.with(|b| b.get()),
    )
}

fn build(n: usize) -> (xlog_cube::CubeExecutor, xlog_ir::ExecutionPlan) {
    let src = r#"
        pred e(u32, u32). pred r(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
    "#;
    let mut c = xlog_logic::Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = xlog_cube::CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    let e: Vec<(u32, u32)> = (0..n as u32 - 1).map(|i| (i, i + 1)).collect();
    ex.put_relation("e", &e);
    (ex, plan)
}

#[test]
fn execution_and_download_allocation_boundaries() {
    for n in [80usize, 160, 256] {
        let (mut ex, plan) = build(n);
        ex.demand(&["r"]);
        reset();
        let t0 = Instant::now();
        let report = ex.execute_plan(&plan).expect("plan");
        let exec_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (fa, ra, fb, pk) = metrics();
        assert_eq!(report.continued, vec!["r".to_string()]);
        assert!(report.refused.is_empty());

        reset();
        let t1 = Instant::now();
        let rows = ex.relation("r").expect("decoded r");
        let dl_ms = t1.elapsed().as_secs_f64() * 1e3;
        let (dfa, dra, dfb, dpk) = metrics();
        assert_eq!(rows.len(), (n * (n - 1)) / 2);
        assert!(
            dfa >= rows.len() as u64,
            "download clone allocates per-row Vecs"
        );

        println!(
            "PUBLIC_ALLOC {{\"boundary\":\"exec_then_download\",\"n\":{},\"rows\":{},\"exec_fresh_allocs\":{},\"exec_reallocs\":{},\"exec_fresh_bytes\":{},\"exec_peak_live_delta\":{},\"exec_ms\":{:.4},\"download_fresh_allocs\":{},\"download_reallocs\":{},\"download_fresh_bytes\":{},\"download_peak_live_delta\":{},\"download_ms\":{:.4},\"operands_prepared\":{},\"operand_words\":{}}}",
            n, rows.len(), fa, ra, fb, pk, exec_ms, dfa, dra, dfb, dpk, dl_ms, report.stats.operands_prepared, report.stats.operand_words
        );
        drop(rows);

        // Demand that excludes r: an unread continued head stays as presence planes.
        let (mut ex_d, plan_d) = build(n);
        ex_d.demand(&["e"]);
        reset();
        let report_d = ex_d.execute_plan(&plan_d).expect("plan");
        let (da, _, db, _) = metrics();
        let r_len = ex_d.relation("r").map(|v| v.len()).unwrap_or(0);
        assert_eq!(r_len, 0, "undemanded r stays undecoded");
        assert_eq!(report_d.undecoded, vec!["r".to_string()]);
        assert!(report_d.refused.is_empty());
        println!(
            "PUBLIC_ALLOC {{\"boundary\":\"demand_excludes_continued_head\",\"n\":{},\"exec_fresh_allocs\":{},\"exec_fresh_bytes\":{},\"materialized_r_rows\":{}}}",
            n, da, db, r_len
        );

        // Downstream SCC joins the continued head but does not demand its rows.
        let src_q = r#"
            pred e(u32, u32). pred r(u32, u32). pred q(u32, u32).
            r(X, Y) :- e(X, Y).
            r(X, Z) :- r(X, Y), e(Y, Z).
            q(X, Z) :- r(X, Y), e(Y, Z).
        "#;
        let mut cq = xlog_logic::Compiler::new();
        let plan_q = cq.compile(src_q).expect("compile");
        let mut ex_q = xlog_cube::CubeExecutor::new();
        for (name, id) in cq.rel_ids() {
            ex_q.register_relation(*id, name);
        }
        let e_q: Vec<(u32, u32)> = (0..n as u32 - 1).map(|i| (i, i + 1)).collect();
        ex_q.put_relation("e", &e_q);
        ex_q.demand(&["q"]);
        reset();
        let tq = Instant::now();
        let rq = ex_q.execute_plan(&plan_q).expect("plan");
        let q_ms = tq.elapsed().as_secs_f64() * 1e3;
        let (qa, qra, qb, qpk) = metrics();
        assert!(rq.refused.is_empty(), "{:?}", rq.refused);
        let r_reingested = rq.reingested.iter().filter(|(h, _)| h == "r").count();
        assert_eq!(r_reingested, 0, "{:?}", rq.reingested);
        let q_rows = ex_q.relation("q").expect("q downloadable").len();
        assert_eq!(q_rows, (n - 2) * (n - 1) / 2);
        reset();
        let r_rows = ex_q.relation("r").expect("r downloadable from plane").len();
        let (ra_dl, _, rb_dl, _) = metrics();
        assert_eq!(r_rows, (n * (n - 1)) / 2);
        println!(
            "PUBLIC_ALLOC {{\"boundary\":\"cross_scc_borrowed_plane\",\"n\":{},\"exec_fresh_allocs\":{},\"exec_reallocs\":{},\"exec_fresh_bytes\":{},\"exec_peak_live_delta\":{},\"exec_ms\":{:.4},\"q_rows\":{},\"r_reingested\":{},\"explicit_r_download_allocs\":{},\"explicit_r_download_bytes\":{}}}",
            n, qa, qra, qb, qpk, q_ms, q_rows, r_reingested, ra_dl, rb_dl
        );

        // Warm repeated execution on one executor instance.
        let (mut ex_w, plan_w) = build(n);
        ex_w.demand(&["r"]);
        for iter in 0..5 {
            reset();
            let t2 = Instant::now();
            let rw = ex_w.execute_plan(&plan_w).expect("plan");
            let ms = t2.elapsed().as_secs_f64() * 1e3;
            let (wa, wra, wb, wpk) = metrics();
            assert_eq!(
                ex_w.relation("r").map(|v| v.len()).unwrap_or(0),
                (n * (n - 1)) / 2
            );
            println!(
                "PUBLIC_ALLOC {{\"boundary\":\"warm_execute_plan\",\"n\":{},\"iter\":{},\"fresh_allocs\":{},\"reallocs\":{},\"fresh_bytes\":{},\"peak_live_delta\":{},\"ms\":{:.4},\"rounds\":{},\"operand_words\":{}}}",
                n, iter, wa, wra, wb, wpk, ms, rw.rounds, rw.stats.operand_words
            );
        }
    }
}

/// N = 320 exceeds the single W256 tile's 256 coordinate positions: both the
/// demanded closure and a borrowed cross-SCC consumer refuse with `Domain`
/// rather than returning a partial closure.
#[test]
fn past_tile_positions_is_a_typed_domain_refusal() {
    for downstream in [false, true] {
        let (mut ex, plan) = if !downstream {
            build(320)
        } else {
            let src = r#"
                pred e(u32, u32). pred r(u32, u32). pred q(u32, u32).
                r(X, Y) :- e(X, Y).
                r(X, Z) :- r(X, Y), e(Y, Z).
                q(X, Z) :- r(X, Y), e(Y, Z).
            "#;
            let mut c = xlog_logic::Compiler::new();
            let plan = c.compile(src).expect("compile");
            let mut ex = xlog_cube::CubeExecutor::new();
            for (name, id) in c.rel_ids() {
                ex.register_relation(*id, name);
            }
            let e: Vec<(u32, u32)> = (0..319u32).map(|i| (i, i + 1)).collect();
            ex.put_relation("e", &e);
            (ex, plan)
        };
        ex.demand(if downstream { &["q"] } else { &["r"] });
        assert_eq!(
            ex.execute_plan(&plan).err(),
            Some(xlog_cube::PlanRefusal::Domain)
        );
    }
}
