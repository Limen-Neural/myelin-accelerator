// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

//! #46 / LIM-1464: run under scripts/sanitize_lifecycle.sh. Rust assertions
//! alone cannot detect CUDA errors silently discarded by cust destructors.
#![cfg(feature = "cuda")]

use cust::context::ContextHandle;
use cust::context::legacy::{Context, ContextFlags, ContextStack, CurrentContext};
use cust::device::Device;
use myelin_accelerator::{GpuAccelerator, GpuBuffer};

fn current() -> cust::sys::CUcontext {
    CurrentContext::get_current().unwrap().get_inner()
}

fn clear_current() {
    // SAFETY: CUDA is initialized; null unbinds the top context. Tests call
    // this only with a single binding, so the resulting stack is empty.
    unsafe {
        assert_eq!(
            cust::sys::cuCtxSetCurrent(std::ptr::null_mut()),
            cust::sys::CUresult::CUDA_SUCCESS
        );
    }
    assert!(current().is_null());
}

fn caller_context() -> Context {
    Context::create_and_push(ContextFlags::SCHED_AUTO, Device::get_device(0).unwrap()).unwrap()
}

#[test]
#[ignore] // requires GPU
fn legacy_allocation_preserves_current_context() {
    cust::init(cust::CudaFlags::empty()).unwrap();
    let owner = caller_context();
    let buffer = GpuBuffer::from_slice(&[1u8]).unwrap();
    assert_eq!(current(), owner.get_inner());
    assert_eq!(buffer.to_vec().unwrap(), [1u8]);
    drop(buffer);
    ContextStack::pop().unwrap();
    drop(owner);
}

#[test]
#[ignore] // requires GPU
fn public_reset_rejects_a_foreign_allocation_with_accelerator_current() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    let primary = CurrentContext::get_current().unwrap();
    let other = caller_context();
    let mut foreign = GpuBuffer::from_slice(&[1.0f32]).unwrap();
    CurrentContext::set_current(&primary).unwrap();
    let mut empty = GpuBuffer::alloc(0).unwrap();
    let mut refractory = GpuBuffer::alloc(0).unwrap();
    let mut spikes_out = GpuBuffer::alloc(0).unwrap();
    gpu.lif_step_async(
        myelin_accelerator::LifState {
            membrane: &mut empty,
            refractory: &mut refractory,
            spikes_out: &mut spikes_out,
        },
        &foreign,
    )
    .unwrap();
    // No routes: the kernel writes padding without reading the pooled
    // foreign score row. The index output still belongs to this context.
    let mut indices = GpuBuffer::from_slice(&[7i32]).unwrap();
    gpu.routing_top_k(myelin_accelerator::routing::RoutingTopKRequest {
        scores: &foreign,
        top_k_indices: &mut indices,
        n_nodes: 1,
        n_routes: 0,
        top_k: 1,
        score_kind: myelin_accelerator::routing::RoutingScoreKind::Logits,
    })
    .unwrap();
    assert_eq!(indices.to_vec().unwrap(), [-1]);
    let result = gpu.reset_membrane(&mut foreign, 0.0);
    CurrentContext::set_current(&other).unwrap();
    drop(foreign);
    drop(other);
    CurrentContext::set_current(&primary).unwrap();
    assert!(matches!(
        result,
        Err(myelin_accelerator::GpuError::InvalidInput(_))
    ));
}

#[test]
#[ignore] // requires GPU
fn empty_entropy_preserves_sum_when_max_is_foreign() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    let primary = CurrentContext::get_current().unwrap();
    let mut sum = GpuBuffer::from_slice(&[7.0f32]).unwrap();
    let probabilities = GpuBuffer::alloc(0).unwrap();
    let other = caller_context();
    let mut max = GpuBuffer::from_slice(&[2.0f32]).unwrap();
    CurrentContext::set_current(&primary).unwrap();
    let result = gpu.routing_entropy_reduce(myelin_accelerator::routing::RoutingEntropyRequest {
        probabilities: &probabilities,
        entropy_sum: &mut sum,
        entropy_max: &mut max,
        n_nodes: 0,
        n_routes: 1,
    });
    CurrentContext::set_current(&other).unwrap();
    drop(max);
    drop(other);
    CurrentContext::set_current(&primary).unwrap();
    assert!(matches!(
        result,
        Err(myelin_accelerator::GpuError::InvalidInput(_))
    ));
    assert_eq!(sum.to_vec().unwrap(), [7.0]);
}

#[test]
#[ignore] // requires GPU
fn walksat_checks_only_accessed_foreign_buffers() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    let primary = CurrentContext::get_current().unwrap();
    let mut scores = GpuBuffer::from_slice(&[99i32]).unwrap();
    let mut flags = GpuBuffer::from_slice(&[2u8]).unwrap();
    let mut best = GpuBuffer::alloc(1).unwrap();
    let mut walker = GpuBuffer::alloc(1).unwrap();
    let other = caller_context();
    let clauses = GpuBuffer::from_slice(&[0i32]).unwrap();
    let mut assignment = GpuBuffer::from_slice(&[1u8]).unwrap();
    CurrentContext::set_current(&primary).unwrap();

    gpu.satsolver_init(&mut assignment, &mut scores, &clauses, 1, 0, 1, 1, 1)
        .unwrap();
    gpu.satsolver_aux_reduce_best(
        &assignment,
        &mut flags,
        &scores,
        &mut best,
        &mut walker,
        &clauses,
        1,
        0,
        1,
        1,
    )
    .unwrap();
    assert_eq!(best.to_vec().unwrap(), [1]);
    assert_eq!(flags.to_vec().unwrap(), [0]);
    gpu.satsolver_step(&mut assignment, &mut scores, &clauses, 1, 1, 0, 1, 2)
        .unwrap();
    assert_eq!(scores.to_vec().unwrap(), [0]);
    let init = gpu.satsolver_init(&mut assignment, &mut scores, &clauses, 1, 1, 0, 1, 3);
    let step = gpu.satsolver_step(&mut assignment, &mut scores, &clauses, 1, 0, 1, 1, 4);
    CurrentContext::set_current(&other).unwrap();
    drop((assignment, clauses));
    drop(other);
    CurrentContext::set_current(&primary).unwrap();
    for result in [init, step] {
        assert!(matches!(
            result,
            Err(myelin_accelerator::GpuError::InvalidInput(_))
        ));
    }
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn construct_and_immediate_drop() {
    drop(GpuAccelerator::require_gpu().unwrap());
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn repeated_construct_drop() {
    for _ in 0..16 {
        drop(GpuAccelerator::require_gpu().unwrap());
    }
}

// Buffers are scoped below the accelerator so caller-owned allocations are
// released before its final context reference. No extra GpuContext is retained.
fn exercise_scratch(gpu: &GpuAccelerator, reject_foreign_context: bool) {
    let assignment = GpuBuffer::from_slice(&vec![1u8; 513]).unwrap();
    let mut flags = GpuBuffer::<u8>::alloc(513).unwrap();
    let scores = GpuBuffer::from_slice(&vec![7i32; 513]).unwrap();
    let mut best_score = GpuBuffer::<i32>::alloc(1).unwrap();
    let mut best_walker = GpuBuffer::<i32>::alloc(1).unwrap();
    let clauses = GpuBuffer::from_slice(&[1i32]).unwrap();
    for walkers in [1, 257, 513] {
        if reject_foreign_context {
            let accelerator_context = CurrentContext::get_current().unwrap();
            let caller = caller_context();
            let before = current();
            let result = gpu.satsolver_aux_reduce_best_async(
                &assignment,
                &mut flags,
                &scores,
                &mut best_score,
                &mut best_walker,
                &clauses,
                walkers,
                1,
                1,
                1,
            );
            assert!(
                result.is_err(),
                "scratch work must reject a foreign context"
            );
            assert_eq!(current(), before);
            drop(caller);
            CurrentContext::set_current(&accelerator_context).unwrap();
        }
        gpu.satsolver_aux_reduce_best(
            &assignment,
            &mut flags,
            &scores,
            &mut best_score,
            &mut best_walker,
            &clauses,
            walkers,
            1,
            1,
            1,
        )
        .unwrap();
        assert_eq!(best_score.to_vec().unwrap(), [7]);
        assert_eq!(best_walker.to_vec().unwrap(), [0]);
    }
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn drop_after_scratch_allocation_and_growth() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    exercise_scratch(&gpu, false);
    drop(gpu);
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn drop_after_routing_scratch_allocation_and_growth() {
    use myelin_accelerator::routing::{FusedRoutingOutputs, RoutingParams, RoutingScoreKind};

    let gpu = GpuAccelerator::require_gpu().unwrap();
    for n_nodes in [256usize, 2048] {
        let params = RoutingParams {
            n_nodes,
            n_routes: 4,
            top_k: 2,
            score_kind: RoutingScoreKind::Logits,
            adaptation_scale: 0.5,
        };
        let scores = GpuBuffer::<f32>::alloc(n_nodes * 4).unwrap();
        let state = GpuBuffer::<f32>::alloc(n_nodes).unwrap();
        let adaptation = GpuBuffer::<f32>::alloc(n_nodes).unwrap();
        let mut outputs = FusedRoutingOutputs::alloc(&params, false).unwrap();
        gpu.fused_routing_select(myelin_accelerator::routing::FusedRoutingRequest {
            scores: &scores,
            state: &state,
            adaptation: &adaptation,
            outputs: &mut outputs,
            params: &params,
        })
        .unwrap();
    }
    drop(gpu);
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn scratch_replacement_rejects_foreign_context() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    exercise_scratch(&gpu, true);
    drop(gpu);
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn drop_restores_different_caller_context() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    exercise_scratch(&gpu, false);
    let caller = caller_context();
    let before = current();
    drop(gpu);
    assert_eq!(current(), before);
    drop(caller);
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn drop_preserves_nested_caller_context_stack() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    clear_current();
    let outer = caller_context();
    let outer_raw = current();
    let inner = caller_context();
    let inner_raw = current();
    drop(gpu);
    assert_eq!(current(), inner_raw);
    ContextStack::pop().unwrap();
    assert_eq!(current(), outer_raw);
    drop(inner);
    drop(outer);
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn drop_restores_no_current_context() {
    let gpu = GpuAccelerator::require_gpu().unwrap();
    exercise_scratch(&gpu, false);
    clear_current();
    drop(gpu);
    assert!(current().is_null());
}

#[test]
#[ignore] // requires GPU
fn primary_buffer_outlives_its_creating_accelerator() {
    let mut membrane = {
        let _first = GpuAccelerator::require_gpu().unwrap();
        GpuBuffer::from_slice(&[1.0f32]).unwrap()
    };
    let second = GpuAccelerator::require_gpu().unwrap();
    assert_eq!(membrane.to_vec().unwrap(), [1.0]);
    second.reset_membrane(&mut membrane, 0.25).unwrap();
    assert_eq!(membrane.to_vec().unwrap(), [0.25]);
    drop(second);
    assert_eq!(membrane.to_vec().unwrap(), [0.25]);
}

#[test]
#[ignore] // requires GPU
fn unbound_worker_releases_primary_buffer() {
    use cust::sys;
    fn buffer_id(address: sys::CUdeviceptr) -> u64 {
        let mut id = 0u64;
        let mut output = std::ptr::from_mut(&mut id).cast();
        let mut attribute = sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_BUFFER_ID;
        // SAFETY: one attribute with a matching writable u64 output. The
        // plural query returns a default for an address no longer allocated.
        let status =
            unsafe { sys::cuPointerGetAttributes(1, &mut attribute, &mut output, address) };
        assert_eq!(status, sys::CUresult::CUDA_SUCCESS);
        id
    }

    let gpu = GpuAccelerator::require_gpu().unwrap();
    let mut buffer = GpuBuffer::from_slice(&[1.0f32]).unwrap();
    gpu.reset_membrane(&mut buffer, 0.25).unwrap();
    let address = buffer.as_device_ptr().as_raw();
    let original = buffer_id(address);
    assert_ne!(original, 0);
    std::thread::spawn(move || {
        assert!(current().is_null());
        drop(buffer);
        assert!(current().is_null());
    })
    .join()
    .unwrap();
    assert_ne!(buffer_id(address), original);
    drop(gpu);
}
