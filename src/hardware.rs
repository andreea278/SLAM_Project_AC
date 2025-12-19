// src/hardware.rs
// (simulare CPU-only; fără RHDL)

#[allow(dead_code)]
pub fn bresenham_step(current_x: i16, target_x: i16) -> i16 {
    if current_x < target_x {
        current_x + 1
    } else if current_x > target_x {
        current_x - 1
    } else {
        current_x
    }
}
