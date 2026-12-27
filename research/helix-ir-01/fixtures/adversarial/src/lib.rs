// Adversarial fixture for HELIX-IR-01. Compiles cleanly with cargo test.
pub mod aliases_a;
pub mod shadow_mod;
pub mod prod;
pub mod outer;
pub mod widget;
#[cfg(test)]
pub mod unit_oracle;
pub mod helper_unscoped;

pub fn production_entry() -> u32 {
    prod::run_production()
}
