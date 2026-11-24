use serde::{Deserialize, Serialize};

/// Single-source simulation configuration parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulationSettings {
    pub fixed_time_step: f32,
    pub max_sub_steps: usize,
    pub velocity_iterations: usize,
    pub position_iterations: usize,
    pub broad_phase_velocity_expansion: f32,
    pub sleep_linear_threshold: f32,
    pub sleep_angular_threshold: f32,
    pub time_to_sleep: f32,
    pub enable_sleeping: bool,
    pub enable_substepping: bool,
    pub substep_count: u32,
    pub enable_speculative_contacts: bool,
    pub max_speculative_distance: f32,
    pub enable_gyroscopic_torque: bool,
    pub thread_count: usize,
}

impl Default for SimulationSettings {
    fn default() -> Self {
        Self {
            fixed_time_step: 1.0 / 60.0,
            max_sub_steps: 8,
            velocity_iterations: 12,
            position_iterations: 4,
            broad_phase_velocity_expansion: 0.02,
            sleep_linear_threshold: 0.05,
            sleep_angular_threshold: 0.05,
            time_to_sleep: 0.5,
            enable_sleeping: true,
            enable_substepping: false,
            substep_count: 1,
            enable_speculative_contacts: false,
            max_speculative_distance: 15.0,
            enable_gyroscopic_torque: false,
            thread_count: 1,
        }
    }
}
