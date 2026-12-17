// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(not(feature = "cuda"))]
use myelin_accelerator::{CosineBatch, LifState, TopKSelection, WeightedInput};
use myelin_accelerator::{FallbackReason, GpuAccelerator, GpuBuffer, GpuError};

fn unavailable(result: Result<(), GpuError>) {
    assert!(matches!(
        result,
        Err(GpuError::Unavailable {
            reason: FallbackReason::CudaFeatureNotBuilt,
            ..
        })
    ));
}

#[test]
fn lif_wrappers_fail_closed() {
    let acc = GpuAccelerator::new();

    let mut membrane = GpuBuffer::<f32>::alloc(2).unwrap();
    let input_current = GpuBuffer::<f32>::alloc(2).unwrap();
    let weights = GpuBuffer::<f32>::alloc(4).unwrap();
    let input_spikes = GpuBuffer::<f32>::alloc(2).unwrap();
    let mut refractory = GpuBuffer::<u32>::alloc(2).unwrap();
    let mut spikes_out = GpuBuffer::<u32>::alloc(2).unwrap();
    unavailable(acc.lif_step(
        LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes_out,
        },
        &input_current,
    ));
    unavailable(acc.lif_step_weighted(
        LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes_out,
        },
        WeightedInput {
            weights: &weights,
            input_spikes: &input_spikes,
        },
    ));
    unavailable(acc.spike_rate(&mut membrane, &input_spikes, 0.95));
    unavailable(acc.reset_membrane(&mut membrane, 0.0));
}

#[test]
fn cosine_wrappers_fail_closed() {
    let acc = GpuAccelerator::new();
    let queries = GpuBuffer::<f32>::alloc(4).unwrap();
    let keys = GpuBuffer::<f32>::alloc(4).unwrap();
    let mut scores_matrix = GpuBuffer::<f32>::alloc(4).unwrap();
    let mut indices = GpuBuffer::<i32>::alloc(2).unwrap();
    unavailable(acc.cosine_similarity_batched(
        CosineBatch {
            queries: &queries,
            keys: &keys,
            n_queries: 2,
            n_keys: 2,
            dim: 2,
        },
        &mut scores_matrix,
    ));
    unavailable(acc.cosine_similarity_top_k(
        CosineBatch {
            queries: &queries,
            keys: &keys,
            n_queries: 2,
            n_keys: 2,
            dim: 2,
        },
        &mut scores_matrix,
        TopKSelection {
            indices: &mut indices,
            count: 1,
        },
    ));
}

#[test]
fn walksat_wrappers_fail_closed() {
    let acc = GpuAccelerator::new();
    let mut assignment = GpuBuffer::<u8>::alloc(2).unwrap();
    let mut sat_scores = GpuBuffer::<i32>::alloc(1).unwrap();
    let clauses = GpuBuffer::<i32>::alloc(3).unwrap();
    let mut solved = GpuBuffer::<u8>::alloc(1).unwrap();
    unavailable(acc.satsolver_init(&mut assignment, &mut sat_scores, &clauses, 1, 2, 1, 3, 7));
    unavailable(acc.satsolver_step(&mut assignment, &mut sat_scores, &clauses, 1, 2, 1, 3, 8));
    unavailable(acc.satsolver_check_solution(&sat_scores, &mut solved, 1));
}

#[test]
fn lif_async_fails_without_writes() {
    let acc = GpuAccelerator::new();
    let input = GpuBuffer::from_slice(&[1.0f32]).unwrap();
    let mut state = GpuBuffer::from_slice(&[0.5f32]).unwrap();
    let mut refractory = GpuBuffer::from_slice(&[2u32]).unwrap();
    let mut spikes = GpuBuffer::from_slice(&[3u32]).unwrap();
    unavailable(acc.lif_step_async(
        LifState {
            membrane: &mut state,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        },
        &input,
    ));
    unavailable(acc.lif_step_weighted_async(
        LifState {
            membrane: &mut state,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        },
        WeightedInput {
            weights: &input,
            input_spikes: &input,
        },
    ));
    unavailable(acc.spike_rate_async(&mut state, &input, 0.9));
    unavailable(acc.reset_membrane_async(&mut state, 0.0));
    assert_eq!(state.to_vec().unwrap(), [0.5]);
    assert_eq!(refractory.to_vec().unwrap(), [2]);
    assert_eq!(spikes.to_vec().unwrap(), [3]);
}

#[test]
fn cosine_async_fails_without_writes() {
    let acc = GpuAccelerator::new();
    let input = GpuBuffer::from_slice(&[1.0f32]).unwrap();
    let mut cosine = GpuBuffer::from_slice(&[0.25f32]).unwrap();
    let mut indices = GpuBuffer::from_slice(&[-1i32]).unwrap();
    unavailable(acc.cosine_similarity_batched_async(
        CosineBatch {
            queries: &input,
            keys: &input,
            n_queries: 1,
            n_keys: 1,
            dim: 1,
        },
        &mut cosine,
    ));
    unavailable(acc.cosine_similarity_top_k_async(
        CosineBatch {
            queries: &input,
            keys: &input,
            n_queries: 1,
            n_keys: 1,
            dim: 1,
        },
        &mut cosine,
        TopKSelection {
            indices: &mut indices,
            count: 1,
        },
    ));
    assert_eq!(cosine.to_vec().unwrap(), [0.25]);
    assert_eq!(indices.to_vec().unwrap(), [-1]);
}

#[test]
fn walksat_async_fails_without_writes() {
    let acc = GpuAccelerator::new();
    let mut assignment = GpuBuffer::from_slice(&[1u8]).unwrap();
    let mut scores = GpuBuffer::from_slice(&[7i32]).unwrap();
    let clauses = GpuBuffer::from_slice(&[0i32]).unwrap();
    let mut solved = GpuBuffer::from_slice(&[2u8]).unwrap();
    unavailable(acc.satsolver_init_async(&mut assignment, &mut scores, &clauses, 1, 1, 1, 1, 7));
    unavailable(acc.satsolver_step_async(&mut assignment, &mut scores, &clauses, 1, 1, 1, 1, 8));
    unavailable(acc.satsolver_check_solution_async(&scores, &mut solved, 1));
    assert_eq!(assignment.to_vec().unwrap(), [1]);
    assert_eq!(scores.to_vec().unwrap(), [7]);
    assert_eq!(solved.to_vec().unwrap(), [2]);
}

#[test]
fn configurable_lif_reports_fallback_even_for_invalid_dynamics() {
    use myelin_accelerator::gif::TemporalDynamics;
    let acc = GpuAccelerator::new();
    let input = GpuBuffer::alloc(0).unwrap();
    let mut membrane = GpuBuffer::alloc(0).unwrap();
    let mut refractory = GpuBuffer::alloc(0).unwrap();
    let mut spikes_out = GpuBuffer::alloc(0).unwrap();
    let dynamics = TemporalDynamics {
        lif_decay: f32::NAN,
        ..TemporalDynamics::default()
    };
    for weighted in [false, true] {
        let state = LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes_out,
        };
        let result = if weighted {
            acc.lif_step_weighted_with_dynamics(
                state,
                WeightedInput {
                    weights: &input,
                    input_spikes: &input,
                },
                dynamics,
            )
        } else {
            acc.lif_step_with_dynamics(state, &input, dynamics)
        };
        unavailable(result);
    }
}

#[test]
fn per_neuron_weighted_lif_stub_validates_reset_and_leaves_state_unchanged() {
    let acc = GpuAccelerator::new();
    let weights = GpuBuffer::from_slice(&[0.25f32, -0.5]).unwrap();
    let input = GpuBuffer::from_slice(&[0.4f32]).unwrap();
    let decay = GpuBuffer::from_slice(&[0.7f32, 0.8]).unwrap();
    let threshold = GpuBuffer::from_slice(&[0.9f32, 1.0]).unwrap();
    let mut membrane = GpuBuffer::from_slice(&[0.1f32, 0.2]).unwrap();
    let mut refractory = GpuBuffer::from_slice(&[2u32, 1]).unwrap();
    let mut spikes = GpuBuffer::from_slice(&[1u32, 0]).unwrap();

    for step in [
        GpuAccelerator::lif_step_weighted_per_neuron,
        GpuAccelerator::lif_step_weighted_per_neuron_async,
    ] {
        for reset in [
            0.0f32,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let result = step(
                &acc,
                myelin_accelerator::LifState {
                    membrane: &mut membrane,
                    refractory: &mut refractory,
                    spikes_out: &mut spikes,
                },
                myelin_accelerator::WeightedInput {
                    weights: &weights,
                    input_spikes: &input,
                },
                myelin_accelerator::PerNeuronDynamics {
                    decay: &decay,
                    threshold: &threshold,
                    reset,
                    refractory_ticks: 2,
                },
            );
            if reset == 0.0 || reset.is_normal() {
                assert!(matches!(
                    result,
                    Err(GpuError::Unavailable {
                        reason: FallbackReason::CudaFeatureNotBuilt,
                        ..
                    })
                ));
            } else {
                assert!(matches!(
                    result,
                    Err(GpuError::InvalidInput(msg))
                        if msg == "lif_step_weighted_per_neuron: lif_reset must be zero or a normal finite value"
                ));
            }
            assert_eq!(membrane.to_vec().unwrap(), [0.1, 0.2]);
            assert_eq!(refractory.to_vec().unwrap(), [2, 1]);
            assert_eq!(spikes.to_vec().unwrap(), [1, 0]);
        }
    }
}
