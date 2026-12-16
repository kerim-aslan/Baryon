// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::body::{BodyRecord, BodyView, ColliderState};
use baryon_core::{BodyHandle, BodyState, Linkage, MassProps, MassPropsCold, MassPropsHot, Material, Motion, MotionCold, MotionHot};
use baryon_math::Pose;
use slotmap::SlotMap;

/// Generational SoA storage holding all rigid body columns in 1:1 dense alignment.
#[derive(Debug, Clone, Default)]
pub(crate) struct BodyStorage {
	pub(crate) slot_to_dense: SlotMap<BodyHandle, u32>,
	pub(crate) handles: Vec<BodyHandle>,
	pub(crate) poses: Vec<Pose>,
	pub(crate) motions_hot: Vec<MotionHot>,
	pub(crate) motions_cold: Vec<MotionCold>,
	pub(crate) masses_hot: Vec<MassPropsHot>,
	pub(crate) masses_cold: Vec<MassPropsCold>,
	pub(crate) materials: Vec<Material>,
	pub(crate) states: Vec<BodyState>,
	pub(crate) colliders: Vec<ColliderState>,
	pub(crate) linkages: Vec<Option<Linkage>>,
}

impl BodyStorage {
	#[must_use]
	pub(crate) fn new() -> Self {
		Self::default()
	}

	#[inline]
	#[must_use]
	pub(crate) fn len(&self) -> usize {
		self.handles.len()
	}

	pub(crate) fn clear(&mut self) {
		self.slot_to_dense.clear();
		self.handles.clear();
		self.poses.clear();
		self.motions_hot.clear();
		self.motions_cold.clear();
		self.masses_hot.clear();
		self.masses_cold.clear();
		self.materials.clear();
		self.states.clear();
		self.colliders.clear();
		self.linkages.clear();
	}

	#[inline]
	#[must_use]
	pub(crate) fn contains(&self, handle: BodyHandle) -> bool {
		self.slot_to_dense.contains_key(handle)
	}

	#[inline]
	#[must_use]
	pub(crate) fn dense_index(&self, handle: BodyHandle) -> Option<usize> {
		self.slot_to_dense.get(handle).map(|&idx| idx as usize)
	}

	pub(crate) fn insert(&mut self, record: BodyRecord) -> BodyHandle {
		let dense = self.handles.len() as u32;
		let handle = self.slot_to_dense.insert(dense);
		let (mh, mc) = record.motion.to_hot_cold();
		let (mph, mpc) = record.mass_props.to_hot_cold();
		self.handles.push(handle);
		self.poses.push(record.pose);
		self.motions_hot.push(mh);
		self.motions_cold.push(mc);
		self.masses_hot.push(mph);
		self.masses_cold.push(mpc);
		self.materials.push(record.material);
		self.states.push(record.state);
		self.colliders.push(record.collider);
		self.linkages.push(record.linkage);
		handle
	}

	pub(crate) fn remove(&mut self, handle: BodyHandle) -> Option<BodyRecord> {
		let dense = self.slot_to_dense.remove(handle)? as usize;
		let _ = self.handles.swap_remove(dense);
		let pose = self.poses.swap_remove(dense);
		let mh = self.motions_hot.swap_remove(dense);
		let mc = self.motions_cold.swap_remove(dense);
		let mph = self.masses_hot.swap_remove(dense);
		let mpc = self.masses_cold.swap_remove(dense);
		let material = self.materials.swap_remove(dense);
		let state = self.states.swap_remove(dense);
		let collider = self.colliders.swap_remove(dense);
		let linkage = self.linkages.swap_remove(dense);

		if dense < self.handles.len() {
			let moved_handle = self.handles[dense];
			if let Some(slot) = self.slot_to_dense.get_mut(moved_handle) {
				*slot = dense as u32;
			}
		}

		Some(BodyRecord {
			pose,
			motion: Motion::from_hot_cold(mh, mc),
			mass_props: MassProps::from_hot_cold(mph, mpc),
			material,
			state,
			collider,
			linkage,
		})
	}

	#[inline]
	#[must_use]
	pub(crate) fn view_dense(&self, dense: usize) -> BodyView<'_> {
		BodyView {
			handle: self.handles[dense],
			pose: &self.poses[dense],
			motion: Motion::from_hot_cold(self.motions_hot[dense], self.motions_cold[dense]),
			mass_props: MassProps::from_hot_cold(self.masses_hot[dense], self.masses_cold[dense]),
			material: &self.materials[dense],
			state: &self.states[dense],
			collider: &self.colliders[dense],
			linkage: self.linkages[dense].as_ref(),
		}
	}

	#[inline]
	#[must_use]
	pub(crate) fn view(&self, handle: BodyHandle) -> Option<BodyView<'_>> {
		let dense = self.dense_index(handle)?;
		Some(self.view_dense(dense))
	}

	#[inline]
	pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = BodyView<'_>> {
		(0..self.handles.len()).map(|idx| self.view_dense(idx))
	}

	#[inline]
	#[must_use]
	pub(crate) fn motion(&self, dense: usize) -> Motion {
		Motion::from_hot_cold(self.motions_hot[dense], self.motions_cold[dense])
	}

	#[inline]
	#[must_use]
	pub(crate) fn mass_props(&self, dense: usize) -> MassProps {
		MassProps::from_hot_cold(self.masses_hot[dense], self.masses_cold[dense])
	}

	#[inline]
	pub(crate) fn update_world_inertia(&mut self, dense: usize) {
		let orient = self.poses[dense].orientation;
		let st = self.states[dense];
		self.masses_hot[dense].inverse_inertia_tensor =
			self.masses_cold[dense].compute_world_inertia(orient, st.body_type, st.locked_axes);
	}

	#[inline]
	pub(crate) fn set_local_inertia(
		&mut self,
		dense: usize,
		inertia: baryon_math::Mat3,
	) -> Result<(), baryon_core::PhysicsError> {
		let inv_local =
			baryon_math::try_inverse_mat3(inertia).ok_or(baryon_core::PhysicsError::SingularInertiaTensor)?;
		self.masses_cold[dense].local_inertia_tensor = inertia;
		self.masses_cold[dense].inverse_local_inertia_tensor = inv_local;
		Ok(())
	}
}

#[cfg(feature = "serde")]
pub(crate) fn reconstruct_slotmap<V>(
	items: impl IntoIterator<Item = (BodyHandle, V)>,
	mut make_placeholder: impl FnMut() -> V,
) -> SlotMap<BodyHandle, V> {
	use slotmap::Key;

	let mut entries: Vec<(u32, BodyHandle, Option<V>)> = items
		.into_iter()
		.map(|(h, v)| ((h.data().as_ffi() & 0xFFFF_FFFF) as u32, h, Some(v)))
		.collect();
	if entries.is_empty() {
		return SlotMap::with_key();
	}
	entries.sort_unstable_by_key(|(idx, _, _)| *idx);
	let max_idx = entries.last().map_or(0, |(idx, _, _)| *idx);
	let mut map: SlotMap<BodyHandle, V> = SlotMap::with_capacity_and_key(max_idx as usize);
	let mut to_remove: Vec<BodyHandle> = Vec::new();
	let mut cursor = 0usize;

	for slot_idx in 1..=max_idx {
		let mut k = map.insert(make_placeholder());
		if cursor < entries.len() && entries[cursor].0 == slot_idx {
			let target_h = entries[cursor].1;
			let target_ver = (target_h.data().as_ffi() >> 32) as u32;
			if target_ver != 0 && (target_ver & 1) == 1 {
				while k != target_h {
					let cur_ver = (k.data().as_ffi() >> 32) as u32;
					if cur_ver >= target_ver {
						break;
					}
					map.remove(k);
					k = map.insert(make_placeholder());
				}
			}
			if let Some(val) = entries[cursor].2.take()
				&& let Some(dst) = map.get_mut(k)
			{
				*dst = val;
			}
			cursor += 1;
		} else {
			to_remove.push(k);
		}
	}
	for k in to_remove {
		map.remove(k);
	}
	map
}

#[cfg(feature = "serde")]
impl BodyStorage {
	pub(crate) fn to_records_slotmap(&self) -> SlotMap<BodyHandle, BodyRecord> {
		use crate::body::BodyDesc;

		let items = (0..self.handles.len()).map(|i| {
			(
				self.handles[i],
				BodyRecord {
					pose: self.poses[i],
					motion: Motion::from_hot_cold(self.motions_hot[i], self.motions_cold[i]),
					mass_props: MassProps::from_hot_cold(self.masses_hot[i], self.masses_cold[i]),
					material: self.materials[i],
					state: self.states[i],
					collider: self.colliders[i].clone(),
					linkage: self.linkages[i],
				},
			)
		});
		reconstruct_slotmap(items, || {
			BodyRecord::from_desc(BodyDesc::default()).expect("default BodyDesc is valid")
		})
	}

	pub(crate) fn from_records_slotmap(records: &SlotMap<BodyHandle, BodyRecord>) -> Self {
		let n = records.len();
		let mut handles = Vec::with_capacity(n);
		let mut poses = Vec::with_capacity(n);
		let mut motions_hot = Vec::with_capacity(n);
		let mut motions_cold = Vec::with_capacity(n);
		let mut masses_hot = Vec::with_capacity(n);
		let mut masses_cold = Vec::with_capacity(n);
		let mut materials = Vec::with_capacity(n);
		let mut states = Vec::with_capacity(n);
		let mut colliders = Vec::with_capacity(n);
		let mut linkages = Vec::with_capacity(n);
		let mut dense_entries = Vec::with_capacity(n);

		for (handle, rec) in records {
			let dense = handles.len() as u32;
			let (mh, mc) = rec.motion.to_hot_cold();
			let (mph, mpc) = rec.mass_props.to_hot_cold();
			handles.push(handle);
			poses.push(rec.pose);
			motions_hot.push(mh);
			motions_cold.push(mc);
			masses_hot.push(mph);
			masses_cold.push(mpc);
			materials.push(rec.material);
			states.push(rec.state);
			colliders.push(rec.collider.clone());
			linkages.push(rec.linkage);
			dense_entries.push((handle, dense));
		}

		let slot_to_dense = reconstruct_slotmap(dense_entries, || u32::MAX);
		Self {
			slot_to_dense,
			handles,
			poses,
			motions_hot,
			motions_cold,
			masses_hot,
			masses_cold,
			materials,
			states,
			colliders,
			linkages,
		}
	}
}
