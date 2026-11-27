//! Deterministic stage and dependency-ordered system scheduling.

use std::any::type_name;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fmt;

use crate::commands::Commands;
use crate::error::EcsError;
use crate::World;

/// A unit of executable logic operating on `&mut World`.
pub trait System: Send + Sync {
    /// Returns the system's identifier used for ordering constraints and diagnostics.
    fn name(&self) -> &str;

    /// Executes the system against `world`.
    fn run(&mut self, world: &mut World);
}

/// [`System`] wrapper around a closure or function pointer `F: FnMut(&mut World)`.
pub struct FunctionSystem<F> {
    name: String,
    func: F,
}

impl<F> FunctionSystem<F> {
    /// Wraps `func` with an explicit system `name`.
    pub fn new(name: impl Into<String>, func: F) -> Self {
        Self {
            name: name.into(),
            func,
        }
    }
}

impl<F> fmt::Debug for FunctionSystem<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FunctionSystem")
            .field("name", &self.name)
            .finish()
    }
}

impl<F> System for FunctionSystem<F>
where
    F: FnMut(&mut World) + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&mut self, world: &mut World) {
        (self.func)(world);
    }
}

/// Conversion trait allowing systems, closures, and `(name, closure)` pairs
/// to be registered in [`SystemStage`] and [`Schedule`].
pub trait IntoSystem<Marker> {
    /// Converts `self` into a boxed [`System`] trait object.
    fn into_system(self) -> Box<dyn System>;
}

impl<S: System + 'static> IntoSystem<()> for S {
    fn into_system(self) -> Box<dyn System> {
        Box::new(self)
    }
}

impl<F> IntoSystem<fn(&mut World)> for F
where
    F: FnMut(&mut World) + Send + Sync + 'static,
{
    fn into_system(self) -> Box<dyn System> {
        Box::new(FunctionSystem::new(type_name::<F>(), self))
    }
}

impl<N, F> IntoSystem<(String, fn(&mut World))> for (N, F)
where
    N: Into<String>,
    F: FnMut(&mut World) + Send + Sync + 'static,
{
    fn into_system(self) -> Box<dyn System> {
        Box::new(FunctionSystem::new(self.0, self.1))
    }
}

/// Ordering constraints for a system relative to named peer systems in the same stage.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SystemOrdering {
    /// Peer system names that must run *after* this system.
    pub before: Vec<String>,
    /// Peer system names that must run *before* this system.
    pub after: Vec<String>,
}

impl SystemOrdering {
    /// Creates an unconstrained [`SystemOrdering`].
    pub fn none() -> Self {
        Self::default()
    }

    /// Constrains this system to execute before `name`.
    pub fn before(name: impl Into<String>) -> Self {
        Self {
            before: vec![name.into()],
            after: Vec::new(),
        }
    }

    /// Constrains this system to execute after `name`.
    pub fn after(name: impl Into<String>) -> Self {
        Self {
            before: Vec::new(),
            after: vec![name.into()],
        }
    }

    /// Appends an additional `before` constraint.
    pub fn and_before(mut self, name: impl Into<String>) -> Self {
        self.before.push(name.into());
        self
    }

    /// Appends an additional `after` constraint.
    pub fn and_after(mut self, name: impl Into<String>) -> Self {
        self.after.push(name.into());
        self
    }
}

struct SystemNode {
    system: Box<dyn System>,
    ordering: SystemOrdering,
}

/// Ordered stage containing systems sorted deterministically via Kahn's
/// topological sort with registration-index tie-breaking (`BinaryHeap<Reverse<usize>>`).
pub struct SystemStage {
    name: String,
    systems: Vec<SystemNode>,
    execution_order: Vec<usize>,
    dirty: bool,
    flush_commands: bool,
}

impl fmt::Debug for SystemStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.systems.iter().map(|s| s.system.name()).collect();
        f.debug_struct("SystemStage")
            .field("name", &self.name)
            .field("systems", &names)
            .field("flush_commands", &self.flush_commands)
            .field("dirty", &self.dirty)
            .finish()
    }
}

impl SystemStage {
    /// Creates a new stage with `name` and command auto-flushing enabled.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            systems: Vec::new(),
            execution_order: Vec::new(),
            dirty: false,
            flush_commands: true,
        }
    }

    /// Returns the stage name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Configures whether [`Schedule::run`] flushes a [`Commands`] resource
    /// after this stage completes.
    pub fn set_flush_commands(&mut self, flush: bool) -> &mut Self {
        self.flush_commands = flush;
        self
    }

    /// Returns `true` if command auto-flushing is enabled for this stage.
    #[inline]
    pub fn flush_commands(&self) -> bool {
        self.flush_commands
    }

    /// Returns the number of systems registered in this stage.
    #[inline]
    pub fn system_count(&self) -> usize {
        self.systems.len()
    }

    /// Adds an unconstrained system to this stage.
    pub fn add_system<M>(&mut self, system: impl IntoSystem<M>) -> &mut Self {
        self.add_system_ordered(system, SystemOrdering::none())
    }

    /// Adds a system with explicit `before`/`after` ordering constraints.
    pub fn add_system_ordered<M>(
        &mut self,
        system: impl IntoSystem<M>,
        ordering: SystemOrdering,
    ) -> &mut Self {
        self.systems.push(SystemNode {
            system: system.into_system(),
            ordering,
        });
        self.dirty = true;
        self
    }

    /// Validates dependencies and computes the deterministic execution order if dirty.
    pub fn build(&mut self) -> Result<(), EcsError> {
        if !self.dirty {
            return Ok(());
        }

        let n = self.systems.len();
        let mut name_to_indices: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (idx, node) in self.systems.iter().enumerate() {
            name_to_indices
                .entry(node.system.name())
                .or_default()
                .push(idx);
        }

        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        let mut in_degree: Vec<usize> = vec![0; n];

        for (i, node) in self.systems.iter().enumerate() {
            for target in &node.ordering.before {
                let Some(targets) = name_to_indices.get(target.as_str()) else {
                    return Err(EcsError::UnknownSystem {
                        stage: self.name.clone(),
                        system: target.clone(),
                    });
                };
                for &t in targets {
                    if t == i {
                        return Err(EcsError::ScheduleCycle {
                            stage: self.name.clone(),
                        });
                    }
                    if adj[i].insert(t) {
                        in_degree[t] += 1;
                    }
                }
            }

            for target in &node.ordering.after {
                let Some(targets) = name_to_indices.get(target.as_str()) else {
                    return Err(EcsError::UnknownSystem {
                        stage: self.name.clone(),
                        system: target.clone(),
                    });
                };
                for &t in targets {
                    if t == i {
                        return Err(EcsError::ScheduleCycle {
                            stage: self.name.clone(),
                        });
                    }
                    if adj[t].insert(i) {
                        in_degree[i] += 1;
                    }
                }
            }
        }

        let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for (idx, &deg) in in_degree.iter().enumerate() {
            if deg == 0 {
                ready.push(Reverse(idx));
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(Reverse(u)) = ready.pop() {
            order.push(u);
            for &v in &adj[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    ready.push(Reverse(v));
                }
            }
        }

        if order.len() != n {
            return Err(EcsError::ScheduleCycle {
                stage: self.name.clone(),
            });
        }

        self.execution_order = order;
        self.dirty = false;
        Ok(())
    }

    /// Builds if needed and returns the resolved system names in execution order.
    pub fn execution_order(&mut self) -> Result<Vec<&str>, EcsError> {
        self.build()?;
        Ok(self
            .execution_order
            .iter()
            .map(|&idx| self.systems[idx].system.name())
            .collect())
    }

    /// Builds if needed and runs all systems in deterministic topological order.
    pub fn run(&mut self, world: &mut World) -> Result<(), EcsError> {
        self.build()?;
        for &idx in &self.execution_order {
            self.systems[idx].system.run(world);
        }
        Ok(())
    }
}

/// Multi-stage deterministic system schedule.
///
/// Stages run in exact insertion order. Between stages, if `auto_flush_commands`
/// is enabled (default) and the stage permits flushing, any [`Commands`]
/// resource stored in `world` is automatically applied and reinserted.
#[derive(Debug)]
pub struct Schedule {
    stages: Vec<SystemStage>,
    stage_indices: BTreeMap<String, usize>,
    auto_flush_commands: bool,
}

impl Default for Schedule {
    fn default() -> Self {
        Self::new()
    }
}

impl Schedule {
    /// Creates an empty [`Schedule`] with `auto_flush_commands = true`.
    pub fn new() -> Self {
        Self {
            stages: Vec::new(),
            stage_indices: BTreeMap::new(),
            auto_flush_commands: true,
        }
    }

    /// Enables or disables automatic flushing of a [`Commands`] resource
    /// between stages.
    pub fn set_auto_flush_commands(&mut self, auto_flush: bool) -> &mut Self {
        self.auto_flush_commands = auto_flush;
        self
    }

    /// Returns `true` if automatic inter-stage command flushing is enabled.
    #[inline]
    pub fn auto_flush_commands(&self) -> bool {
        self.auto_flush_commands
    }

    /// Appends a new stage with `name` if it does not already exist.
    pub fn add_stage(&mut self, name: impl Into<String>) -> &mut Self {
        let name = name.into();
        if !self.stage_indices.contains_key(&name) {
            let idx = self.stages.len();
            self.stage_indices.insert(name.clone(), idx);
            self.stages.push(SystemStage::new(name));
        }
        self
    }

    /// Returns a shared reference to the stage named `name`, if present.
    pub fn stage(&self, name: &str) -> Option<&SystemStage> {
        let &idx = self.stage_indices.get(name)?;
        self.stages.get(idx)
    }

    /// Returns a mutable reference to the stage named `name`, if present.
    pub fn stage_mut(&mut self, name: &str) -> Option<&mut SystemStage> {
        let &idx = self.stage_indices.get(name)?;
        self.stages.get_mut(idx)
    }

    /// Iterates over stage names in execution (insertion) order.
    pub fn stage_names(&self) -> impl Iterator<Item = &str> {
        self.stages.iter().map(SystemStage::name)
    }

    /// Adds an unconstrained system to the named stage.
    pub fn add_system<M>(
        &mut self,
        stage: &str,
        system: impl IntoSystem<M>,
    ) -> Result<&mut Self, EcsError> {
        let Some(&idx) = self.stage_indices.get(stage) else {
            return Err(EcsError::StageNotFound(stage.to_owned()));
        };
        self.stages[idx].add_system(system);
        Ok(self)
    }

    /// Adds a system with explicit ordering constraints to the named stage.
    pub fn add_system_ordered<M>(
        &mut self,
        stage: &str,
        system: impl IntoSystem<M>,
        ordering: SystemOrdering,
    ) -> Result<&mut Self, EcsError> {
        let Some(&idx) = self.stage_indices.get(stage) else {
            return Err(EcsError::StageNotFound(stage.to_owned()));
        };
        self.stages[idx].add_system_ordered(system, ordering);
        Ok(self)
    }

    /// Validates and builds the execution order for all stages.
    pub fn build(&mut self) -> Result<(), EcsError> {
        for stage in &mut self.stages {
            stage.build()?;
        }
        Ok(())
    }

    /// Builds any dirty stages, then executes all stages in order against `world`.
    pub fn run(&mut self, world: &mut World) -> Result<(), EcsError> {
        self.build()?;
        for stage in &mut self.stages {
            stage.run(world)?;
            if self.auto_flush_commands && stage.flush_commands() {
                if let Some(mut cmds) = world.remove_resource::<Commands>() {
                    cmds.apply(world);
                    let _ = world.insert_resource(cmds);
                }
            }
        }
        Ok(())
    }
}
