fn main() {
    // Real production entry execution; records that run_production() ran and returns value.
    let total = fixture_adv::production_entry();
    println!("production_entry returned {}", total);
}
