// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::GpuBuffer;

/// Mutable state for one LIF tick. The membrane length is the neuron count.
pub struct LifState<'a> {
    pub membrane: &'a mut GpuBuffer<f32>,
    pub refractory: &'a mut GpuBuffer<u32>,
    pub spikes_out: &'a mut GpuBuffer<u32>,
}

/// Row-major synaptic weights and the input spike vector for a weighted tick.
pub struct WeightedInput<'a> {
    pub weights: &'a GpuBuffer<f32>,
    pub input_spikes: &'a GpuBuffer<f32>,
}

/// Row-major query and key matrices with a common vector width.
#[derive(Clone, Copy)]
pub struct CosineBatch<'a> {
    pub queries: &'a GpuBuffer<f32>,
    pub keys: &'a GpuBuffer<f32>,
    pub n_queries: usize,
    pub n_keys: usize,
    pub dim: usize,
}

/// Destination and requested number of key indices per query.
pub struct TopKSelection<'a> {
    pub indices: &'a mut GpuBuffer<i32>,
    pub count: usize,
}

/// Per-neuron LIF coefficients with a shared reset voltage and refractory period.
///
/// Each threshold, decay, and reset must be zero or a normal finite f32. Decay must
/// also lie in [0, 1]. CUDA fast math flushes subnormal coefficients to zero.
/// The wrappers check the reset and buffer lengths without reading back device values.
pub struct PerNeuronDynamics<'a> {
    pub decay: &'a GpuBuffer<f32>,
    pub threshold: &'a GpuBuffer<f32>,
    pub reset: f32,
    pub refractory_ticks: u32,
}

impl PerNeuronDynamics<'_> {
    pub(crate) fn validate_reset(&self) -> Result<(), &'static str> {
        if !self.reset.is_finite() || self.reset.is_subnormal() {
            return Err(
                "lif_step_weighted_per_neuron: lif_reset must be zero or a normal finite value",
            );
        }
        Ok(())
    }
}
