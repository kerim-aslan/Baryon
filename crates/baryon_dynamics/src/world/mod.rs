// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

mod body_mut;
mod buoyancy;
mod character;
mod force_fields;
mod fracture;
mod hooks;
mod joint_mut;
mod queries;
mod slice;
#[cfg(feature = "serde")]
mod snapshot_io;
mod step;
mod vehicle;

pub use body_mut::BodyMut;
pub use buoyancy::{BuoyancyFluid, BuoyancySample};
pub use character::{
	CharacterContact, CharacterControllerConfig, CharacterMoveResult, GroundState, KinematicCharacterController,
};
pub use force_fields::{ExplosionDesc, FieldRegion, ForceFalloff, GravityZoneDesc, RadialForceFieldDesc, WindFieldDesc};
pub use fracture::{FractureOptions, FracturePiece, FractureResult};
pub use hooks::{ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext};
pub use joint_mut::JointMut;
pub use queries::QueryFilter;
pub use slice::{SliceJointPolicy, SliceOptions, SliceResult};
pub use vehicle::{
	AntiRollBarDesc, RaycastVehicle, RaycastVehicleDesc, TireModel, VehicleControl, WheelCastMode, WheelDesc,
	WheelState,
};

use crate::body::{BodyDesc, BodyRecord, BodyView};
use crate::collision_system::{BroadphaseWorkspace, ManifoldStore};
use crate::events::{CollisionEvent, ContactImpulseEvent, JointBreakEvent};
use crate::island::IslandBuilder;
use crate::joint::{Joint, JointDesc};
use crate::scratch::ScratchArena;
use crate::solver::SolverWorkspace;
pub use crate::solver::SolverProfile;
use crate::storage::BodyStorage;
use baryon_collision::{ContactManifold, DynamicBvh};
use baryon_core::{BodyHandle, BodyPairKey, BodyType, JointHandle, PhysicsError, SimulationSettings};
use baryon_math::Vec3;
use slotmap::{SecondaryMap, SlotMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard};

/// Profiling breakdown recorded on the last [`PhysicsWorld::step`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepProfile {
	/// Time spent in velocity and position integration (ms).
	pub integrator_ms: f64,
	/// Time spent in continuous collision detection (ms).
	pub ccd_ms: f64,
	/// Time spent in dynamic BVH broadphase and pair culling (ms).
	pub broadphase_ms: f64,
	/// Time spent in narrowphase contact generation and lifecycle updates (ms).
	pub narrowphase_ms: f64,
	/// Time spent constructing simulation islands (ms).
	pub island_ms: f64,
	/// Time spent solving velocity and NGS position constraints (ms).
	pub solver_ms: f64,
	/// Total wall-clock step duration (ms).
	pub total_ms: f64,
	/// Number of active simulation islands on the final substep.
	pub island_count: usize,
	/// Active persistent contact manifold count at step completion.
	pub manifold_count: usize,
	/// Total contact points across all manifolds at step completion.
	pub contact_count: usize,
	/// Candidate pair count emitted by broadphase on the final substep.
	pub broadphase_pair_count: usize,
}

/// BVH tree residency for a live body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BvhTree {
	#[default]
	None,
	Static,
	Dynamic,
	Sleeping(u32),
}

/// Top-level 3D rigid body physics simulation world backed by generational SoA storage.
pub struct PhysicsWorld {
	pub(crate) storage: BodyStorage,
	pub(crate) joints: SlotMap<JointHandle, Joint>,
	pub(crate) body_to_joints: SecondaryMap<BodyHandle, Vec<JointHandle>>,
	pub(crate) static_bvh: DynamicBvh<BodyHandle>,
	pub(crate) dynamic_bvh: RwLock<DynamicBvh<BodyHandle>>,
	pub(crate) dynamic_bvh_empty: AtomicBool,
	pub(crate) bvh_query_dirty: AtomicBool,
	pub(crate) sleeping_bvh: DynamicBvh<BodyHandle>,
	pub(crate) sleeping_bvh_dirty: bool,
	pub(crate) sleeping_bvh_empty: AtomicBool,
	pub(crate) body_bvh_tree: SecondaryMap<BodyHandle, BvhTree>,
	pub(crate) awake_non_static_handles: Vec<BodyHandle>,
	pub(crate) awake_non_static_dirty: bool,
	pub(crate) manifolds: ManifoldStore,
	pub(crate) island_builder: IslandBuilder,
	pub(crate) solver_workspace: SolverWorkspace,
	pub(crate) broadphase_workspace: BroadphaseWorkspace,
	pub(crate) scratch_arena: ScratchArena,
	pub(crate) settings: SimulationSettings,
	pub(crate) acceleration_field: Vec3,
	pub(crate) last_step_profile: StepProfile,
	pub(crate) ordered_handles: Vec<BodyHandle>,
	pub(crate) dynamic_handles: Vec<BodyHandle>,
	pub(crate) dynamic_dense: Vec<usize>,
	pub(crate) non_static_handles: Vec<BodyHandle>,
	pub(crate) non_static_dense: Vec<usize>,
	pub(crate) joint_handles: Vec<JointHandle>,
	pub(crate) ordered_handles_dirty: bool,
	pub(crate) dynamic_handles_dirty: bool,
	pub(crate) joint_handles_dirty: bool,
	pub(crate) has_dirty_aabbs: bool,
	pub(crate) accumulator: f32,
	pub(crate) max_body_capacity: Option<usize>,
	#[cfg(feature = "parallel")]
	pub(crate) thread_pool: Option<(usize, rayon::ThreadPool)>,
	pub(crate) collect_contact_impulse_events: bool,
	pub(crate) last_collision_events: Vec<CollisionEvent>,
	pub(crate) last_joint_break_events: Vec<JointBreakEvent>,
	pub(crate) last_contact_impulse_events: Vec<ContactImpulseEvent>,
	pub(crate) contact_filter: Option<Arc<dyn ContactFilter>>,
	pub(crate) contact_modify: Option<Arc<dyn ContactModify>>,
}

impl std::fmt::Debug for PhysicsWorld {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("PhysicsWorld")
			.field("body_count", &self.storage.len())
			.field("joint_count", &self.joints.len())
			.field("manifold_count", &self.manifolds.len())
			.field("accumulator", &self.accumulator)
			.field("max_body_capacity", &self.max_body_capacity)
			.field("has_contact_filter", &self.contact_filter.is_some())
			.field("has_contact_modify", &self.contact_modify.is_some())
			.finish()
	}
}

impl Clone for PhysicsWorld {
	fn clone(&self) -> Self {
		let synced_dynamic_bvh = if self.bvh_query_dirty.load(Ordering::Acquire) {
			self.dynamic_bvh_for_query().clone()
		} else {
			self.dynamic_bvh
				.read()
				.unwrap_or_else(PoisonError::into_inner)
				.clone()
		};
		let dynamic_bvh_empty = synced_dynamic_bvh.is_empty();
		Self {
			storage: self.storage.clone(),
			joints: self.joints.clone(),
			body_to_joints: self.body_to_joints.clone(),
			static_bvh: self.static_bvh.clone(),
			dynamic_bvh: RwLock::new(synced_dynamic_bvh),
			dynamic_bvh_empty: AtomicBool::new(dynamic_bvh_empty),
			bvh_query_dirty: AtomicBool::new(false),
			sleeping_bvh: self.sleeping_bvh.clone(),
			sleeping_bvh_dirty: self.sleeping_bvh_dirty,
			sleeping_bvh_empty: AtomicBool::new(self.sleeping_bvh_empty.load(Ordering::Acquire)),
			body_bvh_tree: self.body_bvh_tree.clone(),
			awake_non_static_handles: Vec::new(),
			awake_non_static_dirty: true,
			manifolds: self.manifolds.clone(),
			island_builder: self.island_builder.clone(),
			solver_workspace: SolverWorkspace::default(),
			broadphase_workspace: BroadphaseWorkspace::default(),
			scratch_arena: ScratchArena::new(),
			settings: self.settings,
			acceleration_field: self.acceleration_field,
			last_step_profile: self.last_step_profile,
			ordered_handles: Vec::new(),
			dynamic_handles: Vec::new(),
			dynamic_dense: Vec::new(),
			non_static_handles: Vec::new(),
			non_static_dense: Vec::new(),
			joint_handles: Vec::new(),
			ordered_handles_dirty: true,
			dynamic_handles_dirty: true,
			joint_handles_dirty: true,
			has_dirty_aabbs: self.has_dirty_aabbs,
			accumulator: self.accumulator,
			max_body_capacity: self.max_body_capacity,
			#[cfg(feature = "parallel")]
			thread_pool: None,
			collect_contact_impulse_events: self.collect_contact_impulse_events,
			last_collision_events: self.last_collision_events.clone(),
			last_joint_break_events: self.last_joint_break_events.clone(),
			last_contact_impulse_events: self.last_contact_impulse_events.clone(),
			contact_filter: self.contact_filter.clone(),
			contact_modify: self.contact_modify.clone(),
		}
	}
}

impl Default for PhysicsWorld {
	fn default() -> Self {
		Self::new()
	}
}

impl PhysicsWorld {
	/// Creates an empty [`PhysicsWorld`] with default [`SimulationSettings`].
	#[must_use]
	pub fn new() -> Self {
		Self {
			storage: BodyStorage::new(),
			joints: SlotMap::with_key(),
			body_to_joints: SecondaryMap::new(),
			static_bvh: DynamicBvh::new(),
			dynamic_bvh: RwLock::new(DynamicBvh::new()),
			dynamic_bvh_empty: AtomicBool::new(true),
			bvh_query_dirty: AtomicBool::new(false),
			sleeping_bvh: DynamicBvh::new(),
			sleeping_bvh_dirty: false,
			sleeping_bvh_empty: AtomicBool::new(true),
			body_bvh_tree: SecondaryMap::new(),
			awake_non_static_handles: Vec::new(),
			awake_non_static_dirty: false,
			manifolds: ManifoldStore::new(),
			island_builder: IslandBuilder::new(),
			solver_workspace: SolverWorkspace::default(),
			broadphase_workspace: BroadphaseWorkspace::default(),
			scratch_arena: ScratchArena::new(),
			settings: SimulationSettings::default(),
			acceleration_field: Vec3::ZERO,
			last_step_profile: StepProfile::default(),
			ordered_handles: Vec::new(),
			dynamic_handles: Vec::new(),
			dynamic_dense: Vec::new(),
			non_static_handles: Vec::new(),
			non_static_dense: Vec::new(),
			joint_handles: Vec::new(),
			ordered_handles_dirty: false,
			dynamic_handles_dirty: false,
			joint_handles_dirty: false,
			has_dirty_aabbs: false,
			accumulator: 0.0,
			max_body_capacity: None,
			#[cfg(feature = "parallel")]
			thread_pool: None,
			collect_contact_impulse_events: false,
			last_collision_events: Vec::new(),
			last_joint_break_events: Vec::new(),
			last_contact_impulse_events: Vec::new(),
			contact_filter: None,
			contact_modify: None,
		}
	}

	#[inline]
	pub(crate) fn dynamic_bvh_mut(&mut self) -> &mut DynamicBvh<BodyHandle> {
		self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner)
	}

	#[inline]
	pub(crate) fn dynamic_bvh_for_query(&self) -> RwLockReadGuard<'_, DynamicBvh<BodyHandle>> {
		if self.bvh_query_dirty.load(Ordering::Acquire) {
			self.sync_bvh_for_queries_lazy();
		}
		self.dynamic_bvh.read().unwrap_or_else(PoisonError::into_inner)
	}

	#[cold]
	fn sync_bvh_for_queries_lazy(&self) {
		let mut dynamic_bvh = self.dynamic_bvh.write().unwrap_or_else(PoisonError::into_inner);
		if !self.bvh_query_dirty.load(Ordering::Acquire) {
			return;
		}
		let expansion = self
			.settings
			.broad_phase_velocity_expansion
			.max(self.settings.fixed_time_step);
		let handles_dirty =
			self.ordered_handles_dirty || self.dynamic_handles_dirty || self.awake_non_static_dirty;
		crate::collision_system::sync_bvh_for_queries_readonly(
			&self.storage,
			&self.awake_non_static_handles,
			handles_dirty,
			&mut dynamic_bvh,
			expansion,
		);
		self.dynamic_bvh_empty.store(dynamic_bvh.is_empty(), Ordering::Release);
		self.bvh_query_dirty.store(false, Ordering::Release);
	}

	#[inline]
	pub(crate) fn ensure_sleeping_bvh_flat(&mut self) {
		if self.sleeping_bvh_dirty {
			self.sleeping_bvh.build_flat_bvh8();
			self.sleeping_bvh_dirty = false;
		}
	}

	pub(crate) fn refresh_awake_non_static_handles(&mut self) {
		if self.awake_non_static_dirty {
			self.awake_non_static_handles.clear();
			for &h in &self.non_static_handles {
				if self.body_bvh_tree.get(h).copied() == Some(BvhTree::Dynamic) {
					self.awake_non_static_handles.push(h);
				}
			}
			self.broadphase_workspace
				.rebuild_slot_map(&self.awake_non_static_handles);
			self.awake_non_static_dirty = false;
		}
	}

	pub(crate) fn sync_dirty_sleeping_bodies(&mut self) {
		for i in 0..self.dynamic_handles.len() {
			let h = self.dynamic_handles[i];
			if let Some(BvhTree::Sleeping(node_idx)) = self.body_bvh_tree.get(h).copied()
				&& let Some(d) = self.storage.dense_index(h)
				&& self.storage.colliders[d].aabb_dirty
			{
				let world_aabb = self.storage.colliders[d].world_aabb(&self.storage.poses[d]);
				let new_node = self.sleeping_bvh.update_leaf_with_margin(
					node_idx,
					&world_aabb,
					DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN,
				);
				self.body_bvh_tree.insert(h, BvhTree::Sleeping(new_node));
				self.storage.colliders[d].aabb_dirty = false;
				self.sleeping_bvh_dirty = true;
			}
		}
	}

	pub(crate) fn reconcile_sleeping_bvh(&mut self) {
		let mut moved = false;
		{
			let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
			for &h in &self.dynamic_handles {
				let Some(d) = self.storage.dense_index(h) else {
					continue;
				};
				let is_sleeping = self.storage.states[d].is_sleeping();
				let tree = self.body_bvh_tree.get(h).copied().unwrap_or(BvhTree::None);
				match (is_sleeping, tree) {
					(true, BvhTree::Dynamic) => {
						if let Some(node_idx) = self.storage.colliders[d].tree_node.take() {
							dynamic_bvh.remove_leaf(node_idx);
						}
						let world_aabb = self.storage.colliders[d].world_aabb(&self.storage.poses[d]);
						let sleep_node = self.sleeping_bvh.insert_leaf_with_margin(
							h,
							&world_aabb,
							DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN,
						);
						self.storage.colliders[d].aabb_dirty = false;
						self.body_bvh_tree.insert(h, BvhTree::Sleeping(sleep_node));
						self.sleeping_bvh_dirty = true;
						self.awake_non_static_dirty = true;
						moved = true;
					}
					(false, BvhTree::Sleeping(sleep_node)) => {
						self.sleeping_bvh.remove_leaf(sleep_node);
						let world_aabb = self.storage.colliders[d].world_aabb(&self.storage.poses[d]);
						let dyn_node = dynamic_bvh.insert_leaf_with_margin(
							h,
							&world_aabb,
							DynamicBvh::<BodyHandle>::DEFAULT_FAT_MARGIN,
						);
						self.storage.colliders[d].tree_node = Some(dyn_node);
						self.storage.colliders[d].aabb_dirty = false;
						self.body_bvh_tree.insert(h, BvhTree::Dynamic);
						self.sleeping_bvh_dirty = true;
						self.awake_non_static_dirty = true;
						moved = true;
					}
					_ => {}
				}
			}
			if moved {
				*self.dynamic_bvh_empty.get_mut() = dynamic_bvh.is_empty();
			}
		}
		if moved {
			*self.sleeping_bvh_empty.get_mut() = self.sleeping_bvh.is_empty();
		}
	}

	pub(crate) fn wake_body_dense(&mut self, handle: BodyHandle, dense: usize) {
		self.storage.states[dense].wake();
		if matches!(self.body_bvh_tree.get(handle).copied(), Some(BvhTree::Sleeping(_))) {
			let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
			body_mut::migrate_sleeping_to_dynamic(
				handle,
				dense,
				&mut self.storage,
				dynamic_bvh,
				&mut self.sleeping_bvh,
				&mut self.body_bvh_tree,
				&self.dynamic_bvh_empty,
				&self.sleeping_bvh_empty,
				&mut self.sleeping_bvh_dirty,
				&mut self.awake_non_static_dirty,
			);
		}
	}

	pub(crate) fn wake_all_bodies(&mut self) {
		for st in &mut self.storage.states {
			st.wake();
		}
		if !self.sleeping_bvh.is_empty() {
			self.refresh_handle_caches();
			self.reconcile_sleeping_bvh();
			self.ensure_sleeping_bvh_flat();
		}
	}

	pub(crate) fn wake_dynamic_island(&mut self, mut seeds: Vec<BodyHandle>) {
		if seeds.is_empty() {
			return;
		}
		seeds.sort_unstable();
		seeds.dedup();
		let mut woken = body_mut::wake_dynamic_island_from_seeds(
			&mut self.storage,
			&self.manifolds,
			&self.joints,
			&self.body_to_joints,
			seeds,
		);
		if woken.is_empty() {
			return;
		}
		woken.sort_unstable_by_key(|&(h, _)| h);
		let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
		for (h, d) in woken {
			body_mut::migrate_sleeping_to_dynamic(
				h,
				d,
				&mut self.storage,
				dynamic_bvh,
				&mut self.sleeping_bvh,
				&mut self.body_bvh_tree,
				&self.dynamic_bvh_empty,
				&self.sleeping_bvh_empty,
				&mut self.sleeping_bvh_dirty,
				&mut self.awake_non_static_dirty,
			);
		}
	}

	pub(crate) fn ensure_bvh_synced_mut(&mut self) {
		self.refresh_handle_caches();
		self.reconcile_sleeping_bvh();
		if self.has_dirty_aabbs {
			self.broadphase_workspace.invalidate_static_meta();
			self.sync_dirty_sleeping_bodies();
			let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
			crate::collision_system::sync_dirty_bodies(
				&mut self.storage,
				&self.ordered_handles,
				&mut self.static_bvh,
				dynamic_bvh,
			);
			*self.dynamic_bvh_empty.get_mut() = dynamic_bvh.is_empty();
			self.has_dirty_aabbs = false;
		}
		if *self.bvh_query_dirty.get_mut() {
			self.refresh_awake_non_static_handles();
			let expansion = self
				.settings
				.broad_phase_velocity_expansion
				.max(self.settings.fixed_time_step);
			let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
			crate::collision_system::sync_bvh_for_queries(
				&mut self.storage,
				&self.awake_non_static_handles,
				dynamic_bvh,
				&mut self.broadphase_workspace,
				expansion,
				self.settings.thread_count,
			);
			*self.dynamic_bvh_empty.get_mut() = dynamic_bvh.is_empty();
			*self.bvh_query_dirty.get_mut() = false;
		}
		self.ensure_sleeping_bvh_flat();
	}

	/// Borrows the active [`SimulationSettings`].
	#[inline]
	#[must_use]
	pub const fn settings(&self) -> &SimulationSettings {
		&self.settings
	}

	/// Replaces the active [`SimulationSettings`], sanitizing invalid step bounds.
	pub fn set_settings(&mut self, settings: SimulationSettings) {
		self.settings = settings.sanitized();
		if !self.settings.sleeping_enabled() {
			self.wake_all_bodies();
		}
	}

	/// Sets the uniform world acceleration field (gravity in m/s^2).
	pub fn set_acceleration_field(&mut self, acceleration: Vec3) {
		if acceleration.is_finite() {
			if (self.acceleration_field - acceleration).length_squared() > 1e-12 {
				self.wake_all_bodies();
			}
			self.acceleration_field = acceleration;
		}
	}

	/// Returns the uniform world acceleration field (gravity in m/s^2).
	#[inline]
	#[must_use]
	pub const fn acceleration_field(&self) -> Vec3 {
		self.acceleration_field
	}

	/// Sets an optional upper cap on the number of active bodies in this world.
	pub fn set_max_body_capacity(&mut self, cap: Option<usize>) {
		self.max_body_capacity = cap;
	}

	/// Registers or clears a pre-narrowphase [`ContactFilter`] callback.
	pub fn set_contact_filter(&mut self, filter: Option<Box<dyn ContactFilter>>) {
		self.contact_filter = filter.map(Arc::from);
	}

	/// Registers or clears a post-narrowphase [`ContactModify`] callback.
	pub fn set_contact_modify(&mut self, modify: Option<Box<dyn ContactModify>>) {
		self.contact_modify = modify.map(Arc::from);
	}

	/// Returns the number of live bodies in this world.
	#[inline]
	#[must_use]
	pub fn body_count(&self) -> usize {
		self.storage.len()
	}

	/// Returns the number of live joints in this world.
	#[inline]
	#[must_use]
	pub fn joint_count(&self) -> usize {
		self.joints.len()
	}

	/// Returns `true` if `handle` refers to a currently live body.
	#[inline]
	#[must_use]
	pub fn is_body_alive(&self, handle: BodyHandle) -> bool {
		self.storage.contains(handle)
	}

	/// Returns the profiling metrics recorded during the latest [`Self::step`] call.
	#[inline]
	#[must_use]
	pub const fn last_step_profile(&self) -> &StepProfile {
		&self.last_step_profile
	}

	/// Returns detailed constraint-solver profiling metrics recorded during the latest [`Self::step`] call.
	#[inline]
	#[must_use]
	pub const fn last_solver_profile(&self) -> &SolverProfile {
		self.solver_workspace.last_profile()
	}

	/// Returns collision and trigger lifecycle events emitted during the latest [`Self::step`] call.
	#[inline]
	#[must_use]
	pub fn last_collision_events(&self) -> &[CollisionEvent] {
		&self.last_collision_events
	}

	/// Returns joint break events emitted during the latest [`Self::step`] call.
	#[inline]
	#[must_use]
	pub fn last_joint_break_events(&self) -> &[JointBreakEvent] {
		&self.last_joint_break_events
	}

	/// Enables or disables recording post-solver [`ContactImpulseEvent`]s during [`Self::step`].
	///
	/// Disabled by default to avoid unnecessary per-manifold impulse aggregation when no listener inspects them.
	pub fn set_contact_impulse_events_enabled(&mut self, enabled: bool) {
		self.collect_contact_impulse_events = enabled;
		if !enabled {
			self.last_contact_impulse_events.clear();
		}
	}

	/// Returns `true` if post-solver [`ContactImpulseEvent`] recording is enabled.
	#[inline]
	#[must_use]
	pub const fn contact_impulse_events_enabled(&self) -> bool {
		self.collect_contact_impulse_events
	}

	/// Returns post-solver contact normal impulse events recorded during the latest [`Self::step`] call.
	#[inline]
	#[must_use]
	pub fn last_contact_impulse_events(&self) -> &[ContactImpulseEvent] {
		&self.last_contact_impulse_events
	}

	/// Returns the cumulative number of BVH leaf updates performed by this world.
	#[inline]
	#[must_use]
	pub fn bvh_update_leaf_calls(&self) -> u64 {
		self.static_bvh.update_leaf_calls()
			+ self
				.dynamic_bvh
				.read()
				.unwrap_or_else(PoisonError::into_inner)
				.update_leaf_calls()
			+ self.sleeping_bvh.update_leaf_calls()
	}

	/// Removes all bodies, joints, manifolds, and BVH nodes while preserving settings.
	pub fn clear(&mut self) {
		self.storage.clear();
		self.joints.clear();
		self.body_to_joints.clear();
		self.static_bvh.clear();
		self.dynamic_bvh_mut().clear();
		*self.dynamic_bvh_empty.get_mut() = true;
		*self.bvh_query_dirty.get_mut() = false;
		self.sleeping_bvh.clear();
		self.sleeping_bvh_dirty = false;
		*self.sleeping_bvh_empty.get_mut() = true;
		self.body_bvh_tree.clear();
		self.awake_non_static_handles.clear();
		self.awake_non_static_dirty = false;
		self.manifolds.clear();
		self.solver_workspace.clear();
		self.broadphase_workspace.clear();
		self.scratch_arena.reset();
		self.ordered_handles.clear();
		self.dynamic_handles.clear();
		self.dynamic_dense.clear();
		self.non_static_handles.clear();
		self.non_static_dense.clear();
		self.joint_handles.clear();
		self.ordered_handles_dirty = false;
		self.dynamic_handles_dirty = false;
		self.joint_handles_dirty = false;
		self.has_dirty_aabbs = false;
		self.accumulator = 0.0;
		self.last_collision_events.clear();
		self.last_joint_break_events.clear();
		self.last_contact_impulse_events.clear();
		self.last_step_profile = StepProfile::default();
	}

	pub(super) fn insert_body_record(&mut self, record: BodyRecord) -> BodyHandle {
		let world_aabb = record.collider.world_aabb(&record.pose);
		let body_type = record.state.body_type;
		let is_static = body_type == BodyType::Static;
		let is_sleeping_dyn = body_type == BodyType::Dynamic && record.state.is_sleeping();
		let handle = self.storage.insert(record);
		if let Some(dense) = self.storage.dense_index(handle) {
			if is_static {
				self.broadphase_workspace.invalidate_static_meta();
				let node = self.static_bvh.insert_leaf_with_margin(
					handle,
					&world_aabb,
					DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN,
				);
				self.storage.colliders[dense].tree_node = Some(node);
				self.body_bvh_tree.insert(handle, BvhTree::Static);
			} else if is_sleeping_dyn {
				let sleep_node = self.sleeping_bvh.insert_leaf_with_margin(
					handle,
					&world_aabb,
					DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN,
				);
				self.storage.colliders[dense].tree_node = None;
				self.body_bvh_tree.insert(handle, BvhTree::Sleeping(sleep_node));
				self.sleeping_bvh_dirty = true;
				*self.sleeping_bvh_empty.get_mut() = false;
			} else {
				*self.dynamic_bvh_empty.get_mut() = false;
				let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
				let node = dynamic_bvh.insert_leaf_with_margin(
					handle,
					&world_aabb,
					DynamicBvh::<BodyHandle>::DEFAULT_FAT_MARGIN,
				);
				self.storage.colliders[dense].tree_node = Some(node);
				self.body_bvh_tree.insert(handle, BvhTree::Dynamic);
			}

			if !self.ordered_handles_dirty && !self.dynamic_handles_dirty {
				if self.ordered_handles.last().is_none_or(|&last| handle > last) {
					self.ordered_handles.push(handle);
					if body_type == BodyType::Dynamic {
						self.dynamic_handles.push(handle);
						self.dynamic_dense.push(dense);
					}
					if !is_static {
						self.non_static_handles.push(handle);
						self.non_static_dense.push(dense);
						if !is_sleeping_dyn && !self.awake_non_static_dirty {
							let pos = self.awake_non_static_handles.len();
							self.awake_non_static_handles.push(handle);
							self.broadphase_workspace
								.insert_slot_map_entry(handle, pos, &self.awake_non_static_handles);
						} else if !is_sleeping_dyn {
							self.awake_non_static_dirty = true;
						}
					}
				} else {
					if let Err(pos) = self.ordered_handles.binary_search(&handle) {
						self.ordered_handles.insert(pos, handle);
					}
					if body_type == BodyType::Dynamic
						&& let Err(pos) = self.dynamic_handles.binary_search(&handle)
					{
						self.dynamic_handles.insert(pos, handle);
						self.dynamic_dense.insert(pos, dense);
					}
					if !is_static && let Err(pos) = self.non_static_handles.binary_search(&handle) {
						self.non_static_handles.insert(pos, handle);
						self.non_static_dense.insert(pos, dense);
						if !is_sleeping_dyn && !self.awake_non_static_dirty {
							if let Err(awake_pos) = self.awake_non_static_handles.binary_search(&handle) {
								self.awake_non_static_handles.insert(awake_pos, handle);
								self.broadphase_workspace.insert_slot_map_entry(
									handle,
									awake_pos,
									&self.awake_non_static_handles,
								);
							}
						} else if !is_sleeping_dyn {
							self.awake_non_static_dirty = true;
						}
					}
				}
			} else {
				self.ordered_handles_dirty = true;
				self.dynamic_handles_dirty = true;
				self.awake_non_static_dirty = true;
			}
		} else {
			self.ordered_handles_dirty = true;
			self.dynamic_handles_dirty = true;
			self.awake_non_static_dirty = true;
		}
		self.body_to_joints.insert(handle, Vec::new());
		handle
	}

	/// Spawns a new rigid body described by `desc` and returns its generational [`BodyHandle`].
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::CapacityExceeded`] if `max_body_capacity` is reached,
	/// [`PhysicsError::InvalidValue`] for invalid numeric fields,
	/// [`PhysicsError::DegenerateGeometry`] for invalid geometry, or
	/// [`PhysicsError::SingularInertiaTensor`] for non-invertible inertia.
	pub fn create_body(&mut self, desc: BodyDesc) -> Result<BodyHandle, PhysicsError> {
		if let Some(cap) = self.max_body_capacity
			&& self.storage.len() >= cap
		{
			return Err(PhysicsError::CapacityExceeded);
		}
		let record = BodyRecord::from_desc(desc)?;
		Ok(self.insert_body_record(record))
	}

	/// Destroys a body, wakes overlapping/connected islands, and removes attached joints and manifolds.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `handle` is invalid or already destroyed.
	pub fn destroy_body(&mut self, handle: BodyHandle) -> Result<(), PhysicsError> {
		if !self.storage.contains(handle) {
			return Err(PhysicsError::BodyNotFound);
		}
		self.ensure_bvh_synced_mut();
		let Some(dense) = self.storage.dense_index(handle) else {
			return Err(PhysicsError::BodyNotFound);
		};
		let tree_node = self.storage.colliders[dense].tree_node;
		let owning_tree = self.body_bvh_tree.get(handle).copied().unwrap_or(BvhTree::None);

		let mut to_wake: Vec<BodyHandle> = Vec::new();
		let aabb = match owning_tree {
			BvhTree::Static => tree_node.and_then(|node_idx| self.static_bvh.node_aabb(node_idx)),
			BvhTree::Dynamic => tree_node.and_then(|node_idx| {
				self.dynamic_bvh
					.get_mut()
					.unwrap_or_else(PoisonError::into_inner)
					.node_aabb(node_idx)
			}),
			BvhTree::Sleeping(sleep_node) => self.sleeping_bvh.node_aabb(sleep_node),
			BvhTree::None => None,
		};
		if let Some(aabb) = aabb {
			let query = aabb.expanded(Vec3::splat(0.05));
			let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
			if !dynamic_bvh.is_empty() {
				dynamic_bvh.query_aabb(&query, |other| {
					if other != handle {
						to_wake.push(other);
					}
				});
			}
			if !self.sleeping_bvh.is_empty() {
				self.sleeping_bvh.query_aabb(&query, |other| {
					if other != handle {
						to_wake.push(other);
					}
				});
			}
		}

		for m in &self.manifolds.meta {
			if m.body_a == handle {
				to_wake.push(m.body_b);
			} else if m.body_b == handle {
				to_wake.push(m.body_a);
			}
		}
		self.manifolds.retain_body_not(handle);

		if let Some(attached_joints) = self.body_to_joints.remove(handle) {
			for jh in attached_joints {
				if let Some(joint) = self.joints.remove(jh) {
					let other = if joint.common.body_a == handle {
						joint.common.body_b
					} else {
						joint.common.body_a
					};
					to_wake.push(other);
					if let Some(list) = self.body_to_joints.get_mut(other) {
						list.retain(|&x| x != jh);
					}
				}
			}
		}

		match owning_tree {
			BvhTree::Static => {
				if let Some(node_idx) = tree_node {
					self.broadphase_workspace.invalidate_static_meta();
					self.static_bvh.remove_leaf(node_idx);
				}
			}
			BvhTree::Dynamic => {
				if let Some(node_idx) = tree_node {
					let dyn_empty = {
						let dynamic_bvh = self.dynamic_bvh_mut();
						dynamic_bvh.remove_leaf(node_idx);
						dynamic_bvh.is_empty()
					};
					*self.dynamic_bvh_empty.get_mut() = dyn_empty;
				}
			}
			BvhTree::Sleeping(sleep_node) => {
				self.sleeping_bvh.remove_leaf(sleep_node);
				self.sleeping_bvh_dirty = true;
				*self.sleeping_bvh_empty.get_mut() = self.sleeping_bvh.is_empty();
			}
			BvhTree::None => {}
		}
		self.body_bvh_tree.remove(handle);
		for linkage in &mut self.storage.linkages {
			if linkage.is_some_and(|l| l.parent == Some(handle)) {
				*linkage = None;
			}
		}
		let body_type = self.storage.states[dense].body_type;
		let _ = self.storage.remove(handle);
		if !self.ordered_handles_dirty && !self.dynamic_handles_dirty {
			if let Ok(pos) = self.ordered_handles.binary_search(&handle) {
				self.ordered_handles.remove(pos);
			}
			if body_type == BodyType::Dynamic
				&& let Ok(pos) = self.dynamic_handles.binary_search(&handle)
			{
				self.dynamic_handles.remove(pos);
				self.dynamic_dense.remove(pos);
			}
			if body_type != BodyType::Static
				&& let Ok(pos) = self.non_static_handles.binary_search(&handle)
			{
				self.non_static_handles.remove(pos);
				self.non_static_dense.remove(pos);
			}
			if owning_tree == BvhTree::Dynamic && !self.awake_non_static_dirty {
				if let Ok(pos) = self.awake_non_static_handles.binary_search(&handle) {
					self.awake_non_static_handles.remove(pos);
					self.broadphase_workspace
						.remove_slot_map_entry(handle, pos, &self.awake_non_static_handles);
				} else {
					self.awake_non_static_dirty = true;
				}
			}
			if dense < self.storage.handles.len() {
				let moved_handle = self.storage.handles[dense];
				let moved_bt = self.storage.states[dense].body_type;
				if moved_bt == BodyType::Dynamic
					&& let Ok(pos) = self.dynamic_handles.binary_search(&moved_handle)
				{
					self.dynamic_dense[pos] = dense;
				}
				if moved_bt != BodyType::Static
					&& let Ok(pos) = self.non_static_handles.binary_search(&moved_handle)
				{
					self.non_static_dense[pos] = dense;
				}
			}
		} else {
			self.ordered_handles_dirty = true;
			self.dynamic_handles_dirty = true;
			self.awake_non_static_dirty = true;
		}
		self.joint_handles_dirty = true;

		self.wake_dynamic_island(to_wake);
		self.ensure_sleeping_bvh_flat();
		Ok(())
	}

	/// Returns a zero-copy read-only view of the body identified by `handle`.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `handle` is not alive.
	pub fn body(&self, handle: BodyHandle) -> Result<BodyView<'_>, PhysicsError> {
		self.storage.view(handle).ok_or(PhysicsError::BodyNotFound)
	}

	/// Returns a scoped mutable accessor [`BodyMut`] for modifying the body identified by `handle`.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `handle` is not alive.
	pub fn body_mut(&mut self, handle: BodyHandle) -> Result<BodyMut<'_>, PhysicsError> {
		let dense = self.storage.dense_index(handle).ok_or(PhysicsError::BodyNotFound)?;
		Ok(BodyMut {
			handle,
			dense,
			storage: &mut self.storage,
			static_bvh: &mut self.static_bvh,
			dynamic_bvh: self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner),
			sleeping_bvh: &mut self.sleeping_bvh,
			body_bvh_tree: &mut self.body_bvh_tree,
			manifolds: &self.manifolds,
			joints: &self.joints,
			body_to_joints: &self.body_to_joints,
			dynamic_handles_dirty: &mut self.dynamic_handles_dirty,
			awake_non_static_dirty: &mut self.awake_non_static_dirty,
			sleeping_bvh_dirty: &mut self.sleeping_bvh_dirty,
			static_meta_valid: &mut self.broadphase_workspace.static_meta_valid,
			dynamic_bvh_empty: &self.dynamic_bvh_empty,
			sleeping_bvh_empty: &self.sleeping_bvh_empty,
		})
	}

	/// Iterates over all live bodies without copying component buffers.
	pub fn iter_bodies(&self) -> impl ExactSizeIterator<Item = BodyView<'_>> {
		self.storage.iter()
	}

	/// Creates a joint described by `desc` between two live bodies.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if either body handle is not alive, or
	/// [`PhysicsError::InvalidValue`] if the endpoints match or descriptor fields are non-finite.
	pub fn create_joint(&mut self, desc: JointDesc) -> Result<JointHandle, PhysicsError> {
		let da = self
			.storage
			.dense_index(desc.body_a)
			.ok_or(PhysicsError::BodyNotFound)?;
		let db = self
			.storage
			.dense_index(desc.body_b)
			.ok_or(PhysicsError::BodyNotFound)?;
		let pose_a = self.storage.poses[da];
		let pose_b = self.storage.poses[db];
		let joint = Joint::from_desc(desc, &pose_a, &pose_b)?;
		let jh = self.joints.insert(joint);
		if let Some(list) = self.body_to_joints.get_mut(desc.body_a) {
			list.push(jh);
		}
		if let Some(list) = self.body_to_joints.get_mut(desc.body_b) {
			list.push(jh);
		}
		self.wake_body_dense(desc.body_a, da);
		self.wake_body_dense(desc.body_b, db);
		self.joint_handles_dirty = true;
		Ok(jh)
	}

	/// Removes a joint from the world and wakes its previously connected bodies.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::JointNotFound`] if `handle` is invalid or already destroyed.
	pub fn destroy_joint(&mut self, handle: JointHandle) -> Result<(), PhysicsError> {
		let Some(joint) = self.joints.remove(handle) else {
			return Err(PhysicsError::JointNotFound);
		};
		if let Some(list) = self.body_to_joints.get_mut(joint.common.body_a) {
			list.retain(|&x| x != handle);
		}
		if let Some(list) = self.body_to_joints.get_mut(joint.common.body_b) {
			list.retain(|&x| x != handle);
		}
		if let Some(da) = self.storage.dense_index(joint.common.body_a) {
			self.wake_body_dense(joint.common.body_a, da);
		}
		if let Some(db) = self.storage.dense_index(joint.common.body_b) {
			self.wake_body_dense(joint.common.body_b, db);
		}
		self.joint_handles_dirty = true;
		Ok(())
	}

	/// Borrows the joint identified by `handle` immutably.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::JointNotFound`] if `handle` is not alive.
	pub fn joint(&self, handle: JointHandle) -> Result<&Joint, PhysicsError> {
		self.joints.get(handle).ok_or(PhysicsError::JointNotFound)
	}

	/// Returns a scoped mutable accessor [`JointMut`] for modifying the joint identified by `handle`.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::JointNotFound`] if `handle` is not alive.
	pub fn joint_mut(&mut self, handle: JointHandle) -> Result<JointMut<'_>, PhysicsError> {
		let joint = self.joints.get_mut(handle).ok_or(PhysicsError::JointNotFound)?;
		Ok(JointMut {
			handle,
			joint,
			storage: &mut self.storage,
		})
	}

	/// Iterates over all live `(JointHandle, &Joint)` pairs.
	pub fn iter_joints(&self) -> impl Iterator<Item = (JointHandle, &Joint)> {
		self.joints.iter()
	}

	/// Returns a zero-copy slice of all active persistent [`ContactManifold`] entries.
	#[inline]
	#[must_use]
	pub fn manifolds(&self) -> &[ContactManifold] {
		self.manifolds.as_slice()
	}

	/// Looks up an active [`ContactManifold`] for the unordered `pair` key in O(1).
	#[inline]
	#[must_use]
	pub fn manifold(&self, pair: &BodyPairKey) -> Option<&ContactManifold> {
		self.manifolds.get(pair)
	}
}
