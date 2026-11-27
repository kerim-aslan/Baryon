/// Central physics tuning constants matching Baryon's solver and collision thresholds.
pub struct PhysicsConstants;

impl PhysicsConstants {
    // --- Solver constants ---
    pub const LINEAR_SLOP: f32 = 0.005;
    pub const POSITION_CORRECTION_FACTOR: f32 = 0.25;
    pub const MAX_LINEAR_CORRECTION: f32 = 0.2;
    pub const MAX_ANGULAR_CORRECTION: f32 = 0.25;

    // --- Sleep system thresholds ---
    pub const SLEEP_LINEAR_THRESHOLD: f32 = 0.05;
    pub const SLEEP_LINEAR_THRESHOLD_SQ: f32 =
        Self::SLEEP_LINEAR_THRESHOLD * Self::SLEEP_LINEAR_THRESHOLD;

    pub const SLEEP_ANGULAR_THRESHOLD: f32 = 0.05;
    pub const SLEEP_ANGULAR_THRESHOLD_SQ: f32 =
        Self::SLEEP_ANGULAR_THRESHOLD * Self::SLEEP_ANGULAR_THRESHOLD;

    pub const TIME_TO_SLEEP: f32 = 0.5;
    pub const VELOCITY_DEAD_ZONE_SQ: f32 = 1e-6;
    pub const RESTITUTION_VELOCITY_THRESHOLD: f32 = 1.0;

    // --- Collision & manifold constants ---
    pub const MANIFOLD_NORMAL_ALIGNMENT_THRESHOLD: f32 = 0.95;
    pub const CONTACT_POINT_MATCH_RADIUS_SQ: f32 = 0.0025;
    pub const AABB_VELOCITY_INFLATION_TIME: f32 = 0.02;
    pub const ROLLING_FRICTION_COEFFICIENT: f32 = 0.0;
    pub const ROLLING_FRICTION_ANGULAR_VELOCITY_THRESHOLD: f32 = 1e-4;
    pub const DEFAULT_MESH_QUERY_EXTENT: f32 = 3.0;
    pub const INFINITY: f32 = 1e10;
}
