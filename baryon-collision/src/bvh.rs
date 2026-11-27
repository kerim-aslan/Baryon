use crate::aabb::Aabb;
use crate::ray::Ray;
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct BvhNode<T: Copy + Eq> {
    aabb: Aabb,
    payload: Option<T>,
    parent: Option<u32>,
    left: Option<u32>,
    right: Option<u32>,
    height: i32,
}

impl<T: Copy + Eq> BvhNode<T> {
    fn new_empty() -> Self {
        Self {
            aabb: Aabb::default(),
            payload: None,
            parent: None,
            left: None,
            right: None,
            height: -1,
        }
    }

    #[inline]
    fn is_leaf(&self) -> bool {
        self.left.is_none()
    }
}

/// Arena-based AVL-balanced dynamic AABB tree using `Option<u32>` indices (no `-1` sentinels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicBvh<T: Copy + Eq> {
    nodes: Vec<BvhNode<T>>,
    root: Option<u32>,
    free_list: Option<u32>,
    update_leaf_calls: u64,
}

impl<T: Copy + Eq> Default for DynamicBvh<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Eq> DynamicBvh<T> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(256),
            root: None,
            free_list: None,
            update_leaf_calls: 0,
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root = None;
        self.free_list = None;
    }

    #[inline]
    #[must_use]
    pub fn update_leaf_calls(&self) -> u64 {
        self.update_leaf_calls
    }

    #[inline]
    #[must_use]
    pub fn node_aabb(&self, node_index: u32) -> Option<Aabb> {
        self.nodes.get(node_index as usize).map(|n| n.aabb)
    }

    fn allocate_node(&mut self) -> u32 {
        if let Some(node_idx) = self.free_list {
            let next_free = self.nodes[node_idx as usize].parent;
            self.free_list = next_free;
            let node = &mut self.nodes[node_idx as usize];
            node.parent = None;
            node.left = None;
            node.right = None;
            node.payload = None;
            node.height = 0;
            return node_idx;
        }
        let idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode::new_empty());
        idx
    }

    fn free_node(&mut self, node_index: u32) {
        let node = &mut self.nodes[node_index as usize];
        node.height = -1;
        node.payload = None;
        node.left = None;
        node.right = None;
        node.parent = self.free_list;
        self.free_list = Some(node_index);
    }

    pub fn insert_leaf(&mut self, payload: T, aabb: &Aabb) -> u32 {
        let leaf = self.allocate_node();
        let fat = Vec3::splat(0.1);
        self.nodes[leaf as usize].aabb = aabb.expanded(fat);
        self.nodes[leaf as usize].payload = Some(payload);
        self.nodes[leaf as usize].height = 0;
        self.insert_leaf_into_tree(leaf);
        leaf
    }

    pub fn remove_leaf(&mut self, leaf: u32) {
        if (leaf as usize) >= self.nodes.len() || self.nodes[leaf as usize].height < 0 {
            return;
        }
        self.remove_leaf_from_tree(leaf);
        self.free_node(leaf);
    }

    pub fn update_leaf(&mut self, node_index: u32, new_aabb: &Aabb) -> u32 {
        self.update_leaf_calls += 1;
        if self.nodes[node_index as usize].aabb.contains(new_aabb) {
            return node_index;
        }
        let payload = self.nodes[node_index as usize]
            .payload
            .expect("leaf must carry payload");
        self.remove_leaf(node_index);
        self.insert_leaf(payload, new_aabb)
    }

    pub fn update_leaf_with_displacement(
        &mut self,
        node_index: u32,
        new_aabb: &Aabb,
        displacement: Vec3,
    ) -> u32 {
        self.update_leaf_calls += 1;
        if self.nodes[node_index as usize].aabb.contains(new_aabb) {
            return node_index;
        }
        let payload = self.nodes[node_index as usize]
            .payload
            .expect("leaf must carry payload");
        self.remove_leaf(node_index);
        let mut expanded = *new_aabb;
        let d = displacement * 2.0;
        if d.x < 0.0 {
            expanded.min.x += d.x;
        } else {
            expanded.max.x += d.x;
        }
        if d.y < 0.0 {
            expanded.min.y += d.y;
        } else {
            expanded.max.y += d.y;
        }
        if d.z < 0.0 {
            expanded.min.z += d.z;
        } else {
            expanded.max.z += d.z;
        }
        self.insert_leaf(payload, &expanded)
    }

    pub fn query_aabb(&self, query: &Aabb, mut callback: impl FnMut(T)) {
        let Some(root) = self.root else {
            return;
        };
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        stack[0] = root;
        let mut overflow: Vec<u32> = Vec::new();
        while sp > 0 || !overflow.is_empty() {
            let idx = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                stack[sp]
            };
            let node = &self.nodes[idx as usize];
            if !node.aabb.intersects(query) {
                continue;
            }
            if node.is_leaf() {
                if let Some(payload) = node.payload {
                    callback(payload);
                }
            } else {
                if let Some(l) = node.left {
                    if sp < stack.len() && overflow.is_empty() {
                        stack[sp] = l;
                        sp += 1;
                    } else {
                        overflow.push(l);
                    }
                }
                if let Some(r) = node.right {
                    if sp < stack.len() && overflow.is_empty() {
                        stack[sp] = r;
                        sp += 1;
                    } else {
                        overflow.push(r);
                    }
                }
            }
        }
    }

    pub fn query_ray(&self, ray: &Ray, mut callback: impl FnMut(T)) {
        let Some(root) = self.root else {
            return;
        };
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        stack[0] = root;
        let mut overflow: Vec<u32> = Vec::new();
        while sp > 0 || !overflow.is_empty() {
            let idx = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                stack[sp]
            };
            let node = &self.nodes[idx as usize];
            if node.aabb.test_ray(ray).is_none() {
                continue;
            }
            if node.is_leaf() {
                if let Some(payload) = node.payload {
                    callback(payload);
                }
            } else {
                if let Some(l) = node.left {
                    if sp < stack.len() && overflow.is_empty() {
                        stack[sp] = l;
                        sp += 1;
                    } else {
                        overflow.push(l);
                    }
                }
                if let Some(r) = node.right {
                    if sp < stack.len() && overflow.is_empty() {
                        stack[sp] = r;
                        sp += 1;
                    } else {
                        overflow.push(r);
                    }
                }
            }
        }
    }

    fn insert_leaf_into_tree(&mut self, leaf_idx: u32) {
        let Some(mut search_idx) = self.root else {
            self.root = Some(leaf_idx);
            self.nodes[leaf_idx as usize].parent = None;
            return;
        };

        let leaf_aabb = self.nodes[leaf_idx as usize].aabb;
        while !self.nodes[search_idx as usize].is_leaf() {
            let left = self.nodes[search_idx as usize].left.unwrap();
            let right = self.nodes[search_idx as usize].right.unwrap();

            let cur_area = self.nodes[search_idx as usize].aabb.surface_area();
            let combined_area = self.nodes[search_idx as usize]
                .aabb
                .merged(&leaf_aabb)
                .surface_area();

            let cost_node = 2.0 * combined_area;
            let inheritance_cost = 2.0 * (combined_area - cur_area);

            let combined_left_area = self.nodes[left as usize].aabb.merged(&leaf_aabb).surface_area();
            let cost_left = if self.nodes[left as usize].is_leaf() {
                combined_left_area + inheritance_cost
            } else {
                (combined_left_area - self.nodes[left as usize].aabb.surface_area())
                    + inheritance_cost
            };

            let combined_right_area = self.nodes[right as usize].aabb.merged(&leaf_aabb).surface_area();
            let cost_right = if self.nodes[right as usize].is_leaf() {
                combined_right_area + inheritance_cost
            } else {
                (combined_right_area - self.nodes[right as usize].aabb.surface_area())
                    + inheritance_cost
            };

            if cost_node < cost_left && cost_node < cost_right {
                break;
            }
            search_idx = if cost_left < cost_right { left } else { right };
        }

        let sibling = search_idx;
        let old_parent = self.nodes[sibling as usize].parent;
        let new_parent = self.allocate_node();
        self.nodes[new_parent as usize].parent = old_parent;
        self.nodes[new_parent as usize].aabb = self.nodes[sibling as usize].aabb.merged(&leaf_aabb);
        self.nodes[new_parent as usize].height = self.nodes[sibling as usize].height + 1;

        if let Some(op) = old_parent {
            if self.nodes[op as usize].left == Some(sibling) {
                self.nodes[op as usize].left = Some(new_parent);
            } else {
                self.nodes[op as usize].right = Some(new_parent);
            }
        } else {
            self.root = Some(new_parent);
        }

        self.nodes[new_parent as usize].left = Some(sibling);
        self.nodes[new_parent as usize].right = Some(leaf_idx);
        self.nodes[sibling as usize].parent = Some(new_parent);
        self.nodes[leaf_idx as usize].parent = Some(new_parent);

        self.fix_upwards(Some(new_parent));
    }

    fn remove_leaf_from_tree(&mut self, leaf_idx: u32) {
        if self.root == Some(leaf_idx) {
            self.root = None;
            return;
        }
        let parent = self.nodes[leaf_idx as usize].parent.unwrap();
        let grandparent = self.nodes[parent as usize].parent;
        let sibling = if self.nodes[parent as usize].left == Some(leaf_idx) {
            self.nodes[parent as usize].right.unwrap()
        } else {
            self.nodes[parent as usize].left.unwrap()
        };

        if let Some(gp) = grandparent {
            if self.nodes[gp as usize].left == Some(parent) {
                self.nodes[gp as usize].left = Some(sibling);
            } else {
                self.nodes[gp as usize].right = Some(sibling);
            }
            self.nodes[sibling as usize].parent = Some(gp);
        } else {
            self.root = Some(sibling);
            self.nodes[sibling as usize].parent = None;
        }

        self.free_node(parent);
        self.fix_upwards(grandparent);
    }

    fn balance(&mut self, i_a: u32) -> u32 {
        let node_a = self.nodes[i_a as usize];
        if node_a.is_leaf() || node_a.height < 2 {
            return i_a;
        }
        let i_b = node_a.left.unwrap();
        let i_c = node_a.right.unwrap();
        let balance_factor = self.nodes[i_c as usize].height - self.nodes[i_b as usize].height;

        if balance_factor > 1 {
            let i_f = self.nodes[i_c as usize].left.unwrap();
            let i_g = self.nodes[i_c as usize].right.unwrap();
            let a_parent = self.nodes[i_a as usize].parent;

            self.nodes[i_c as usize].left = Some(i_a);
            self.nodes[i_c as usize].parent = a_parent;
            self.nodes[i_a as usize].parent = Some(i_c);

            if let Some(cp) = a_parent {
                if self.nodes[cp as usize].left == Some(i_a) {
                    self.nodes[cp as usize].left = Some(i_c);
                } else {
                    self.nodes[cp as usize].right = Some(i_c);
                }
            } else {
                self.root = Some(i_c);
            }

            let h_f = self.nodes[i_f as usize].height;
            let h_g = self.nodes[i_g as usize].height;
            if h_f > h_g {
                self.nodes[i_c as usize].right = Some(i_f);
                self.nodes[i_a as usize].right = Some(i_g);
                self.nodes[i_g as usize].parent = Some(i_a);
                let aabb_b = self.nodes[i_b as usize].aabb;
                let aabb_g = self.nodes[i_g as usize].aabb;
                let aabb_f = self.nodes[i_f as usize].aabb;
                let aabb_a = aabb_b.merged(&aabb_g);
                self.nodes[i_a as usize].aabb = aabb_a;
                self.nodes[i_c as usize].aabb = aabb_a.merged(&aabb_f);
                let h_b = self.nodes[i_b as usize].height;
                self.nodes[i_a as usize].height = 1 + h_b.max(h_g);
                self.nodes[i_c as usize].height = 1 + self.nodes[i_a as usize].height.max(h_f);
            } else {
                self.nodes[i_c as usize].right = Some(i_g);
                self.nodes[i_a as usize].right = Some(i_f);
                self.nodes[i_f as usize].parent = Some(i_a);
                let aabb_b = self.nodes[i_b as usize].aabb;
                let aabb_f = self.nodes[i_f as usize].aabb;
                let aabb_g = self.nodes[i_g as usize].aabb;
                let aabb_a = aabb_b.merged(&aabb_f);
                self.nodes[i_a as usize].aabb = aabb_a;
                self.nodes[i_c as usize].aabb = aabb_a.merged(&aabb_g);
                let h_b = self.nodes[i_b as usize].height;
                self.nodes[i_a as usize].height = 1 + h_b.max(h_f);
                self.nodes[i_c as usize].height = 1 + self.nodes[i_a as usize].height.max(h_g);
            }
            return i_c;
        }

        if balance_factor < -1 {
            let i_d = self.nodes[i_b as usize].left.unwrap();
            let i_e = self.nodes[i_b as usize].right.unwrap();
            let a_parent = self.nodes[i_a as usize].parent;

            self.nodes[i_b as usize].left = Some(i_a);
            self.nodes[i_b as usize].parent = a_parent;
            self.nodes[i_a as usize].parent = Some(i_b);

            if let Some(bp) = a_parent {
                if self.nodes[bp as usize].left == Some(i_a) {
                    self.nodes[bp as usize].left = Some(i_b);
                } else {
                    self.nodes[bp as usize].right = Some(i_b);
                }
            } else {
                self.root = Some(i_b);
            }

            let h_d = self.nodes[i_d as usize].height;
            let h_e = self.nodes[i_e as usize].height;
            if h_d > h_e {
                self.nodes[i_b as usize].right = Some(i_d);
                self.nodes[i_a as usize].left = Some(i_e);
                self.nodes[i_e as usize].parent = Some(i_a);
                let aabb_c = self.nodes[i_c as usize].aabb;
                let aabb_e = self.nodes[i_e as usize].aabb;
                let aabb_d = self.nodes[i_d as usize].aabb;
                let aabb_a = aabb_c.merged(&aabb_e);
                self.nodes[i_a as usize].aabb = aabb_a;
                self.nodes[i_b as usize].aabb = aabb_a.merged(&aabb_d);
                let h_c = self.nodes[i_c as usize].height;
                self.nodes[i_a as usize].height = 1 + h_c.max(h_e);
                self.nodes[i_b as usize].height = 1 + self.nodes[i_a as usize].height.max(h_d);
            } else {
                self.nodes[i_b as usize].right = Some(i_e);
                self.nodes[i_a as usize].left = Some(i_d);
                self.nodes[i_d as usize].parent = Some(i_a);
                let aabb_c = self.nodes[i_c as usize].aabb;
                let aabb_d = self.nodes[i_d as usize].aabb;
                let aabb_e = self.nodes[i_e as usize].aabb;
                let aabb_a = aabb_c.merged(&aabb_d);
                self.nodes[i_a as usize].aabb = aabb_a;
                self.nodes[i_b as usize].aabb = aabb_a.merged(&aabb_e);
                let h_c = self.nodes[i_c as usize].height;
                self.nodes[i_a as usize].height = 1 + h_c.max(h_d);
                self.nodes[i_b as usize].height = 1 + self.nodes[i_a as usize].height.max(h_e);
            }
            return i_b;
        }

        i_a
    }

    fn fix_upwards(&mut self, mut node_opt: Option<u32>) {
        while let Some(mut idx) = node_opt {
            idx = self.balance(idx);
            let left = self.nodes[idx as usize].left.unwrap();
            let right = self.nodes[idx as usize].right.unwrap();
            self.nodes[idx as usize].height =
                1 + self.nodes[left as usize].height.max(self.nodes[right as usize].height);
            let merged = self.nodes[left as usize]
                .aabb
                .merged(&self.nodes[right as usize].aabb);
            self.nodes[idx as usize].aabb = merged;
            node_opt = self.nodes[idx as usize].parent;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_tree_overflow_stack_visits_all_leaves() {
        let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
        let depth = 200u32;
        let aabb = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        // Build a degenerate chain of depth > 128 to exercise the heap overflow stack.
        let mut prev_node: Option<u32> = None;
        for i in 0..depth {
            let leaf = bvh.allocate_node();
            bvh.nodes[leaf as usize].aabb = aabb;
            bvh.nodes[leaf as usize].payload = Some(i);
            bvh.nodes[leaf as usize].height = 0;

            if let Some(child) = prev_node {
                let dummy = bvh.allocate_node();
                bvh.nodes[dummy as usize].aabb =
                    Aabb::new(Vec3::splat(100.0), Vec3::splat(101.0));
                bvh.nodes[dummy as usize].payload = Some(1000 + i);
                bvh.nodes[dummy as usize].height = 0;

                let internal = bvh.allocate_node();
                bvh.nodes[internal as usize].aabb =
                    aabb.merged(&bvh.nodes[dummy as usize].aabb);
                bvh.nodes[internal as usize].left = Some(child);
                bvh.nodes[internal as usize].right = Some(dummy);
                bvh.nodes[internal as usize].height = (i as i32) + 1;
                bvh.nodes[child as usize].parent = Some(internal);
                bvh.nodes[dummy as usize].parent = Some(internal);

                let top = bvh.allocate_node();
                bvh.nodes[top as usize].aabb = aabb.merged(&bvh.nodes[internal as usize].aabb);
                bvh.nodes[top as usize].left = Some(leaf);
                bvh.nodes[top as usize].right = Some(internal);
                bvh.nodes[top as usize].height = (i as i32) + 2;
                bvh.nodes[leaf as usize].parent = Some(top);
                bvh.nodes[internal as usize].parent = Some(top);
                prev_node = Some(top);
            } else {
                prev_node = Some(leaf);
            }
        }
        bvh.root = prev_node;

        let mut hits = Vec::new();
        bvh.query_aabb(&aabb, |p| hits.push(p));
        hits.sort_unstable();
        let expected: Vec<u32> = (0..depth).collect();
        assert_eq!(hits, expected);

        let ray = Ray::try_new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 20.0).unwrap();
        let mut ray_hits = Vec::new();
        bvh.query_ray(&ray, |p| ray_hits.push(p));
        ray_hits.sort_unstable();
        assert_eq!(ray_hits, expected);
    }
}
