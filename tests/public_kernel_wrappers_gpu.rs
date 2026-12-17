// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU evidence for the stable kernel wrappers added in GH #63.
#![cfg(feature = "cuda")]

use myelin_accelerator::{CosineBatch, LifState, TopKSelection, WeightedInput};
use myelin_accelerator::{GpuAccelerator, GpuBuffer, GpuError};

fn eval_clause(assignment: &[u8], clause: &[i32], n_vars: usize) -> bool {
    clause.iter().any(|&lit| {
        let var = (lit as usize) >> 1;
        var < n_vars && (assignment[var] ^ ((lit & 1) as u8)) != 0
    })
}

fn unsat_scores(assignment: &[u8], clauses: &[i32], vars: usize, width: usize) -> Vec<i32> {
    assignment
        .chunks_exact(vars)
        .map(|row| {
            clauses
                .chunks_exact(width)
                .filter(|clause| !eval_clause(row, clause, vars))
                .count() as i32
        })
        .collect()
}

// Exercise both public entry points against the same device-read oracle.
macro_rules! run_wrapper {
    ($acc:ident, $enqueue:ident, $sync:ident, $async:ident $(, $arg:expr)* $(,)?) => {
        if $enqueue {
            $acc.$async($($arg),*).and_then(|()| $acc.synchronize())
        } else {
            $acc.$sync($($arg),*)
        }
    };
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn empty_vectors_have_zero_scores_and_stable_ties() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let empty = GpuBuffer::<f32>::alloc(0).unwrap();
    let mut scores = GpuBuffer::from_slice(&[1.0f32; 4]).unwrap();
    let mut indices = GpuBuffer::from_slice(&[-1i32; 4]).unwrap();
    acc.cosine_similarity_batched(
        CosineBatch {
            queries: &empty,
            keys: &empty,
            n_queries: 2,
            n_keys: 2,
            dim: 0,
        },
        &mut scores,
    )
    .unwrap();
    assert_eq!(scores.to_vec().unwrap(), [0.0; 4]);
    scores.upload(&[1.0; 4]).unwrap();
    acc.cosine_similarity_top_k_async(
        CosineBatch {
            queries: &empty,
            keys: &empty,
            n_queries: 2,
            n_keys: 2,
            dim: 0,
        },
        &mut scores,
        TopKSelection {
            indices: &mut indices,
            count: 2,
        },
    )
    .unwrap();
    acc.synchronize().unwrap();
    assert_eq!(scores.to_vec().unwrap(), [0.0; 4]);
    assert_eq!(indices.to_vec().unwrap(), [0, 1, 0, 1]);
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn lif_rate_and_reset_public_wrappers_match_oracles() {
    for enqueue in [false, true] {
        check_lif_step(enqueue);
    }
}

fn check_lif_step(enqueue: bool) {
    use myelin_accelerator::oracle::lif_step_oracle;

    let acc = GpuAccelerator::require_gpu().unwrap();

    let mut expected_mem = vec![0.2f32, 0.9, 0.5];
    let current = vec![0.5f32, 0.2, 0.9];
    let mut expected_ref = vec![0u32, 0, 1];
    let expected_spikes = lif_step_oracle(&mut expected_mem, &current, &mut expected_ref);

    let mut membrane = GpuBuffer::from_slice(&[0.2f32, 0.9, 0.5]).unwrap();
    let current_gpu = GpuBuffer::from_slice(&current).unwrap();
    let mut refractory = GpuBuffer::from_slice(&[0u32, 0, 1]).unwrap();
    let mut spikes = GpuBuffer::<u32>::alloc(3).unwrap();
    run_wrapper!(
        acc,
        enqueue,
        lif_step,
        lif_step_async,
        LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        },
        &current_gpu,
    )
    .unwrap();
    assert_eq!(membrane.to_vec().unwrap(), expected_mem);
    assert_eq!(refractory.to_vec().unwrap(), expected_ref);
    assert_eq!(spikes.to_vec().unwrap(), expected_spikes);

    check_weighted_lif(&acc, enqueue);
}

fn check_weighted_lif(acc: &GpuAccelerator, enqueue: bool) {
    use myelin_accelerator::oracle::lif_step_weighted_oracle;

    let weights = vec![0.5f32, 0.25, -0.5, 0.75, 1.0, 0.5];
    let input = vec![1.0f32, 0.0, 1.0];
    let mut expected_mem = vec![0.1f32, 0.4];
    let mut expected_ref = vec![0u32, 0];
    let expected_spikes =
        lif_step_weighted_oracle(&mut expected_mem, &weights, &input, &mut expected_ref, 3);
    let mut membrane = GpuBuffer::from_slice(&[0.1f32, 0.4]).unwrap();
    let weights_gpu = GpuBuffer::from_slice(&weights).unwrap();
    let input_gpu = GpuBuffer::from_slice(&input).unwrap();
    let mut refractory = GpuBuffer::from_slice(&[0u32, 0]).unwrap();
    let mut spikes = GpuBuffer::<u32>::alloc(2).unwrap();
    run_wrapper!(
        acc,
        enqueue,
        lif_step_weighted,
        lif_step_weighted_async,
        LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        },
        WeightedInput {
            weights: &weights_gpu,
            input_spikes: &input_gpu,
        },
    )
    .unwrap();
    assert_eq!(membrane.to_vec().unwrap(), expected_mem);
    assert_eq!(refractory.to_vec().unwrap(), expected_ref);
    assert_eq!(spikes.to_vec().unwrap(), expected_spikes);

    run_wrapper!(
        acc,
        enqueue,
        spike_rate,
        spike_rate_async,
        &mut membrane,
        &input_gpu,
        0.5
    )
    .unwrap();
    let rates = membrane.to_vec().unwrap();
    for (&rate, (&v, &spike)) in rates
        .iter()
        .zip(expected_mem.iter().zip(input.iter().take(2)))
    {
        assert_eq!(rate.to_bits(), (0.5f32.mul_add(v, 0.5 * spike)).to_bits());
    }
    run_wrapper!(
        acc,
        enqueue,
        reset_membrane,
        reset_membrane_async,
        &mut membrane,
        -0.25
    )
    .unwrap();
    assert_eq!(membrane.to_vec().unwrap(), [-0.25, -0.25]);
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn cosine_public_wrappers_agree_on_scores_and_indices() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let queries = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0];
    let keys = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let queries_gpu = GpuBuffer::from_slice(&queries).unwrap();
    let keys_gpu = GpuBuffer::from_slice(&keys).unwrap();
    let mut batched = GpuBuffer::<f32>::alloc(6).unwrap();
    acc.cosine_similarity_batched(
        CosineBatch {
            queries: &queries_gpu,
            keys: &keys_gpu,
            n_queries: 2,
            n_keys: 3,
            dim: 3,
        },
        &mut batched,
    )
    .unwrap();

    let mut selected = GpuBuffer::<f32>::alloc(6).unwrap();
    let mut indices = GpuBuffer::<i32>::alloc(4).unwrap();
    acc.cosine_similarity_top_k(
        CosineBatch {
            queries: &queries_gpu,
            keys: &keys_gpu,
            n_queries: 2,
            n_keys: 3,
            dim: 3,
        },
        &mut selected,
        TopKSelection {
            indices: &mut indices,
            count: 2,
        },
    )
    .unwrap();
    let expected =
        myelin_accelerator::oracle::cosine_similarity_batched_oracle(&queries, &keys, 2, 3, 3);
    for result in [batched.to_vec().unwrap(), selected.to_vec().unwrap()] {
        for (i, (&got, want)) in result.iter().zip(expected.iter().copied()).enumerate() {
            assert!(
                (got - want).abs() < 1.0e-5,
                "score {i}: got {got}, expected {want}"
            );
        }
    }
    assert_eq!(indices.to_vec().unwrap(), [0, 2, 1, 2]);
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn cosine_top_k_zero_needs_no_outputs() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let queries = GpuBuffer::from_slice(&[1.0f32, 0.0]).unwrap();
    let keys = GpuBuffer::from_slice(&[1.0f32, 0.0, 0.0, 1.0]).unwrap();
    let mut similarities = GpuBuffer::<f32>::alloc(0).unwrap();
    let mut indices = GpuBuffer::<i32>::alloc(0).unwrap();

    acc.cosine_similarity_top_k(
        CosineBatch {
            queries: &queries,
            keys: &keys,
            n_queries: 1,
            n_keys: 2,
            dim: 2,
        },
        &mut similarities,
        TopKSelection {
            indices: &mut indices,
            count: 0,
        },
    )
    .unwrap();
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn cosine_batched_spans_cuda_grid_y_limit() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let n_queries = 65_536;
    let mut host_queries = [1.0f32, 0.0].repeat(n_queries);
    host_queries[(n_queries - 1) * 2..].copy_from_slice(&[0.0, -1.0]);
    let queries = GpuBuffer::from_slice(&host_queries).unwrap();
    let keys = GpuBuffer::from_slice(&[1.0f32, 0.0, 0.0, 1.0]).unwrap();
    let mut out = GpuBuffer::from_slice(&vec![3.0f32; n_queries * 2 + 1]).unwrap();
    acc.cosine_similarity_batched_async(
        CosineBatch {
            queries: &queries,
            keys: &keys,
            n_queries,
            n_keys: 2,
            dim: 2,
        },
        &mut out,
    )
    .unwrap();
    acc.synchronize().unwrap();

    let scores = out.to_vec().unwrap();
    let last = (n_queries - 1) * 2;
    assert!(
        scores[..last]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|s| s[0] > 0.99 && s[1] == 0.0)
    );
    assert_eq!(scores[last], 0.0);
    assert!(scores[last + 1] < -0.99);
    assert_eq!(scores[last + 2], 3.0);
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn walksat_public_wrappers_produce_valid_states() {
    for enqueue in [false, true] {
        check_walksat(enqueue);
    }
}

#[test]
#[ignore] // requires GPU
fn walksat_step_flips_a_forced_literal_across_streams() {
    let first = GpuAccelerator::require_gpu().unwrap();
    let second = GpuAccelerator::require_gpu().unwrap();
    let positive = GpuBuffer::from_slice(&[0i32]).unwrap();
    let negative = GpuBuffer::from_slice(&[1i32]).unwrap();
    for enqueue in [false, true] {
        let mut assignment = GpuBuffer::from_slice(&[0u8]).unwrap();
        let mut scores = GpuBuffer::from_slice(&[1i32]).unwrap();
        run_wrapper!(
            first,
            enqueue,
            satsolver_step,
            satsolver_step_async,
            &mut assignment,
            &mut scores,
            &positive,
            1,
            1,
            1,
            1,
            18
        )
        .unwrap();
        assert_eq!(assignment.to_vec().unwrap(), [1]);
        assert_eq!(scores.to_vec().unwrap(), [0]);

        // The second stream must see the first stream's flip back to zero.
        first
            .satsolver_step_async(&mut assignment, &mut scores, &negative, 1, 1, 1, 1, 19)
            .unwrap();
        second
            .satsolver_step(&mut assignment, &mut scores, &positive, 1, 1, 1, 1, 20)
            .unwrap();
        first.synchronize().unwrap();
        assert_eq!(assignment.to_vec().unwrap(), [1]);
        assert_eq!(scores.to_vec().unwrap(), [0]);
    }
}

fn check_walksat(enqueue: bool) {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let (walkers, vars, width) = (4usize, 3usize, 2usize);
    let clauses_host = [0i32, 2, 1, 4, 3, 5];
    let clause_count = clauses_host.len() / width;
    let mut assignment = GpuBuffer::<u8>::alloc(walkers * vars).unwrap();
    let mut scores = GpuBuffer::<i32>::alloc(walkers + 1).unwrap();
    let clauses = GpuBuffer::from_slice(&clauses_host).unwrap();

    run_wrapper!(
        acc,
        enqueue,
        satsolver_init,
        satsolver_init_async,
        &mut assignment,
        &mut scores,
        &clauses,
        walkers as i32,
        vars as i32,
        clause_count as i32,
        width as i32,
        17,
    )
    .unwrap();
    let mut assignment_host = assignment.to_vec().unwrap();
    assert!(assignment_host.iter().all(|v| *v <= 1));
    assert_eq!(
        &scores.to_vec().unwrap()[..walkers],
        unsat_scores(&assignment_host, &clauses_host, vars, width)
    );

    run_wrapper!(
        acc,
        enqueue,
        satsolver_step,
        satsolver_step_async,
        &mut assignment,
        &mut scores,
        &clauses,
        walkers as i32,
        vars as i32,
        clause_count as i32,
        width as i32,
        18,
    )
    .unwrap();
    assignment_host = assignment.to_vec().unwrap();
    assert!(assignment_host.iter().all(|v| *v <= 1));
    let scores_host = scores.to_vec().unwrap();
    assert_eq!(
        &scores_host[..walkers],
        unsat_scores(&assignment_host, &clauses_host, vars, width)
    );

    check_solution_flags(&acc, enqueue, &scores, walkers);
}

fn check_solution_flags(
    acc: &GpuAccelerator,
    enqueue: bool,
    scores: &GpuBuffer<i32>,
    walkers: usize,
) {
    let scores_host = scores.to_vec().unwrap();
    const SENTINEL: u8 = 2;
    let mut solved = GpuBuffer::from_slice(&vec![SENTINEL; walkers + 2]).unwrap();
    assert_eq!(scores_host[walkers], 0, "spare score is not a solution");
    run_wrapper!(
        acc,
        enqueue,
        satsolver_check_solution,
        satsolver_check_solution_async,
        scores,
        &mut solved,
        0
    )
    .unwrap();
    assert_eq!(solved.to_vec().unwrap(), vec![SENTINEL; walkers + 2]);
    run_wrapper!(
        acc,
        enqueue,
        satsolver_check_solution,
        satsolver_check_solution_async,
        scores,
        &mut solved,
        walkers as i32
    )
    .unwrap();
    let expected: Vec<u8> = scores_host[..walkers]
        .iter()
        .map(|s| u8::from(*s == 0))
        .collect();
    let solved_host = solved.to_vec().unwrap();
    assert_eq!(&solved_host[..walkers], expected);
    assert_eq!(&solved_host[walkers..], &[SENTINEL; 2]);
    assert!(matches!(
        acc.satsolver_check_solution_async(scores, &mut solved, (walkers + 2) as i32),
        Err(GpuError::InvalidInput(_))
    ));
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn custom_lif_sets_reset_and_refractory_count() {
    use myelin_accelerator::gif::TemporalDynamics;
    let acc = GpuAccelerator::require_gpu().unwrap();
    let custom = TemporalDynamics {
        lif_decay: 0.5,
        lif_threshold: 0.45,
        lif_reset: 0.1,
        lif_refractory_ticks: 3,
        ..TemporalDynamics::default()
    };
    let current = GpuBuffer::from_slice(&[0.3f32, 0.0]).unwrap();
    let input_spikes = GpuBuffer::from_slice(&[1.0f32]).unwrap();
    for weighted in [false, true] {
        let mut membrane = GpuBuffer::from_slice(&[0.4f32, 0.4]).unwrap();
        let mut refractory = GpuBuffer::<u32>::alloc(2).unwrap();
        let mut spikes = GpuBuffer::<u32>::alloc(2).unwrap();
        let state = LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        };
        if weighted {
            acc.lif_step_weighted_with_dynamics(
                state,
                WeightedInput {
                    weights: &current,
                    input_spikes: &input_spikes,
                },
                custom,
            )
            .unwrap();
        } else {
            acc.lif_step_with_dynamics(state, &current, custom).unwrap();
        }
        assert_eq!(membrane.to_vec().unwrap(), [0.1, 0.2]);
        assert_eq!(refractory.to_vec().unwrap(), [3, 0]);
        assert_eq!(spikes.to_vec().unwrap(), [1, 0]);
    }
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn default_sync_lif_wrappers_report_invalid_inputs_without_writes() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let input = GpuBuffer::from_slice(&[0.7f32]).unwrap();
    let mut membrane = GpuBuffer::from_slice(&[0.3f32, 0.4]).unwrap();
    let mut refractory = GpuBuffer::from_slice(&[1u32, 3]).unwrap();
    let mut spikes = GpuBuffer::from_slice(&[0u32, 1]).unwrap();

    assert!(matches!(
        acc.lif_step(LifState { membrane: &mut membrane, refractory: &mut refractory, spikes_out: &mut spikes }, &input),
        Err(GpuError::InvalidInput(message)) if message.starts_with("input_current too small:")
    ));
    assert!(matches!(
        acc.lif_step_weighted(LifState { membrane: &mut membrane, refractory: &mut refractory, spikes_out: &mut spikes }, WeightedInput { weights: &input, input_spikes: &input }),
        Err(GpuError::InvalidInput(message)) if message.starts_with("weights too small:")
    ));
    assert_eq!(membrane.to_vec().unwrap(), [0.3, 0.4]);
    assert_eq!(refractory.to_vec().unwrap(), [1, 3]);
    assert_eq!(spikes.to_vec().unwrap(), [0, 1]);
}

#[test]
#[ignore] // requires GPU
fn empty_assignment_survives_accelerator_recreation() {
    let mut assignment = GpuBuffer::<u8>::alloc(0).unwrap();
    for seed in [1, 2] {
        let acc = GpuAccelerator::require_gpu().unwrap();
        let mut scores = GpuBuffer::from_slice(&[99i32]).unwrap();
        let clauses = GpuBuffer::from_slice(&[0i32]).unwrap();
        acc.satsolver_init(&mut assignment, &mut scores, &clauses, 1, 0, 1, 1, seed)
            .unwrap();
        acc.satsolver_step(&mut assignment, &mut scores, &clauses, 1, 0, 1, 1, seed)
            .unwrap();
        assert_eq!(scores.to_vec().unwrap(), [1]);
    }
}
