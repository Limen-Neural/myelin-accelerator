// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public-API GPU goldens for GIF temporal stepping (requires CUDA + sm_120 driver).

#![cfg(feature = "cuda")]

use myelin_accelerator::GpuAccelerator;
use myelin_accelerator::gif::{
    GifNeuronState, GifStepInputs, TemporalDynamics, gif_step_weighted,
    gif_step_weighted_with_dynamics,
};

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn gif_step_weighted_tick_matches_host_ref() {
    let mut acc = GpuAccelerator::new();
    assert!(acc.is_ready(), "GPU not ready for GIF golden");

    let n_neurons = 32usize;
    let n_inputs = 16usize;
    acc.ensure_temporal_state(n_neurons, n_inputs)
        .expect("temporal state");

    let mut weights = vec![0.0f32; n_neurons * n_inputs];
    let mut input = vec![0.0f32; n_inputs];
    for (i, value) in input.iter_mut().enumerate() {
        *value = if i % 3 == 0 { 1.0 } else { 0.0 };
    }
    for i in 0..n_neurons {
        weights[i * n_inputs + (i % n_inputs)] = 1.0;
    }

    let mut membrane = vec![0.0f32; n_neurons];
    let mut adaptation = vec![0.0f32; n_neurons];
    let mut refractory = vec![0u32; n_neurons];
    let mut spikes = vec![0u32; n_neurons];
    let input_current: Vec<f32> = (0..n_neurons).map(|i| (i % 7) as f32 * 0.01).collect();
    let mut neurons = GifNeuronState {
        membrane: &mut membrane,
        adaptation: &mut adaptation,
        refractory: &mut refractory,
        spikes_out: &mut spikes,
    };
    let inputs = GifStepInputs {
        weights: &weights,
        input_spikes: &input,
        input_current: &input_current,
    };
    gif_step_weighted(&mut neurons, &inputs);

    acc.load_synapse_weights_named("gif-parity", &weights)
        .expect("weights");
    acc.upload_temporal_input_spikes(&input).expect("inputs");
    acc.upload_temporal_input_current(&input_current)
        .expect("input current");
    acc.gif_step_weighted_tick(n_neurons).expect("gif tick");

    let got_mem = acc.temporal_membrane_to_vec(n_neurons).expect("membrane");
    let got_adp = acc
        .temporal_adaptation_to_vec(n_neurons)
        .expect("adaptation");
    let got_spk = acc.temporal_spikes_to_vec(n_neurons).expect("spikes");
    for i in 0..n_neurons {
        assert!(
            (got_mem[i] - membrane[i]).abs() < 1e-4,
            "membrane[{i}] gpu={} host={}",
            got_mem[i],
            membrane[i]
        );
        assert!(
            (got_adp[i] - adaptation[i]).abs() < 1e-4,
            "adaptation[{i}] gpu={} host={}",
            got_adp[i],
            adaptation[i]
        );
        assert_eq!(got_spk[i], spikes[i], "spikes[{i}]");
    }
}

#[test]
#[ignore] // requires GPU + driver ≥ 570
fn gif_step_weighted_tick_matches_custom_host_dynamics() {
    for f16_weights in [false, true] {
        check_custom_dynamics(f16_weights);
    }
}

fn check_custom_dynamics(f16_weights: bool) {
    let mut acc = GpuAccelerator::new();
    assert!(
        acc.is_ready(),
        "GPU not ready for GIF custom-dynamics golden"
    );

    let dynamics = TemporalDynamics {
        lif_reset: 0.05,
        lif_refractory_ticks: 1,
        gif_leak: 0.5,
        gif_drive_scale: 0.9,
        gif_threshold_base: 0.4,
        gif_adaptation_scale: 0.1,
        gif_adaptation_decay: 0.8,
        gif_reset_ratio: 0.2,
        gif_adaptation_term: 0.03,
        ..TemporalDynamics::default()
    };
    let n_neurons = 16usize;
    let n_inputs = 8usize;
    acc.ensure_temporal_state_with_dynamics(n_neurons, n_inputs, dynamics)
        .expect("configured temporal state");
    assert_eq!(acc.temporal_dynamics(), dynamics);

    let weights: Vec<f32> = (0..n_neurons * n_inputs)
        .map(|i| if i % 9 == 0 { 0.75 } else { 0.0625 })
        .collect();
    let input: Vec<f32> = (0..n_inputs)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect();
    let input_current: Vec<f32> = (0..n_neurons).map(|i| i as f32 * 0.005).collect();
    let mut zero_membrane = vec![0.0f32; n_neurons];
    let mut zero_adaptation = vec![0.0f32; n_neurons];
    let mut zero_refractory = vec![0u32; n_neurons];
    let mut zero_spikes = vec![0u32; n_neurons];
    if f16_weights {
        // Exact binary16 encodings of the two weights in this fixture.
        let bits: Vec<_> = weights
            .iter()
            .map(|&w| if w == 0.75 { 0x3a00 } else { 0x2c00 })
            .collect();
        acc.load_synapse_weights_f16_registered("gif-custom-parity", &bits)
            .unwrap();
    } else {
        acc.load_synapse_weights_named("gif-custom-parity", &weights)
            .unwrap();
    }
    acc.upload_temporal_input_spikes(&input).expect("inputs");
    acc.upload_temporal_input_current(&input_current)
        .expect("input current");
    for _ in 0..3 {
        gif_step_weighted_with_dynamics(
            &mut GifNeuronState {
                membrane: &mut zero_membrane,
                adaptation: &mut zero_adaptation,
                refractory: &mut zero_refractory,
                spikes_out: &mut zero_spikes,
            },
            &GifStepInputs {
                weights: &weights,
                input_spikes: &input,
                input_current: &input_current,
            },
            &dynamics,
        )
        .unwrap();

        acc.gif_step_weighted_tick(n_neurons).expect("gif tick");

        assert_eq!(
            acc.temporal_spikes_to_vec(n_neurons).expect("spikes"),
            zero_spikes
        );
        let got_mem = acc.temporal_membrane_to_vec(n_neurons).expect("membrane");
        let got_adp = acc
            .temporal_adaptation_to_vec(n_neurons)
            .expect("adaptation");
        for i in 0..n_neurons {
            assert!((got_mem[i] - zero_membrane[i]).abs() < 1e-4);
            assert!((got_adp[i] - zero_adaptation[i]).abs() < 1e-4);
        }
    }
}

fn configure_custom_state(
    acc: &mut GpuAccelerator,
    n_neurons: usize,
    n_inputs: usize,
) -> TemporalDynamics {
    let dynamics = TemporalDynamics {
        lif_reset: 0.05,
        lif_refractory_ticks: 1,
        gif_leak: 0.5,
        gif_drive_scale: 0.9,
        gif_threshold_base: 0.4,
        gif_adaptation_scale: 0.1,
        gif_adaptation_decay: 0.8,
        gif_reset_ratio: 0.2,
        gif_adaptation_term: 0.03,
        ..TemporalDynamics::default()
    };
    acc.ensure_temporal_state_with_dynamics(n_neurons, n_inputs, dynamics)
        .expect("configured temporal state");
    assert_eq!(acc.temporal_dynamics(), dynamics);
    let alternate = TemporalDynamics {
        gif_threshold_base: 0.7,
        ..dynamics
    };
    assert!(
        acc.ensure_temporal_state_with_dynamics(0, n_inputs, alternate)
            .is_err()
    );
    assert_eq!(acc.temporal_dynamics(), dynamics);

    let invalid = TemporalDynamics {
        gif_leak: 1.5,
        ..dynamics
    };
    let error = acc
        .ensure_temporal_state_with_dynamics(n_neurons, n_inputs, invalid)
        .unwrap_err();
    assert!(
        matches!(error, myelin_accelerator::GpuError::InvalidInput(message) if message.contains("gif_leak"))
    );
    assert_eq!(acc.temporal_dynamics(), dynamics);
    dynamics
}

#[test]
#[ignore] // requires GPU
fn fused_threshold_keeps_zero_membrane_below_the_boundary() {
    let dynamics = TemporalDynamics {
        gif_threshold_base: 7.0,
        gif_adaptation_scale: -10.0,
        gif_adaptation_decay: 0.7,
        gif_adaptation_term: 0.0,
        gif_leak: 0.0,
        lif_refractory_ticks: 0,
        ..TemporalDynamics::default()
    };
    // After one spike the fused threshold is 2^-23 instead of zero.
    check_boundary_trace(dynamics, &[(7.0, 1), (0.0, 0)]);
}

#[test]
#[ignore] // requires GPU
fn fused_reset_preserves_negative_residual_on_next_tick() {
    let dynamics = TemporalDynamics {
        gif_threshold_base: -10.0,
        gif_adaptation_scale: 10.0,
        gif_adaptation_decay: 1.0,
        gif_adaptation_term: 0.0,
        gif_reset_ratio: 0.7,
        gif_leak: 1.0,
        lif_refractory_ticks: 0,
        ..TemporalDynamics::default()
    };
    check_boundary_trace(dynamics, &[(-7.0, 1), (0.0, 0)]);
}

#[test]
#[ignore] // requires GPU
fn decaying_membrane_fires_at_the_flush_to_zero_boundary() {
    let dynamics = TemporalDynamics {
        gif_threshold_base: 0.0,
        gif_leak: 0.5,
        ..TemporalDynamics::default()
    };
    let mut trace = [(0.0, 0); 128];
    trace[0] = (-1.0, 0);
    trace[127] = (0.0, 1);
    check_boundary_trace(dynamics, &trace);
}

fn check_boundary_trace(dynamics: TemporalDynamics, trace: &[(f32, u32)]) {
    for half in [false, true] {
        let mut acc = GpuAccelerator::require_gpu().unwrap();
        acc.ensure_temporal_state_with_dynamics(1, 1, dynamics)
            .unwrap();
        if half {
            acc.load_synapse_weights_f16_registered("boundary", &[0])
                .unwrap();
        } else {
            acc.load_synapse_weights_named("boundary", &[0.0]).unwrap();
        }
        acc.upload_temporal_input_spikes(&[0.0]).unwrap();
        let mut host = GifNeuronState {
            membrane: &mut [0.0],
            adaptation: &mut [0.0],
            refractory: &mut [0],
            spikes_out: &mut [0],
        };
        for &(current, expected) in trace {
            gif_step_weighted_with_dynamics(
                &mut host,
                &GifStepInputs {
                    weights: &[0.0],
                    input_spikes: &[0.0],
                    input_current: &[current],
                },
                &dynamics,
            )
            .unwrap();
            assert_eq!(host.spikes_out, &[expected]);
            acc.upload_temporal_input_current(&[current]).unwrap();
            acc.gif_step_weighted_tick(1).unwrap();
            assert_eq!(acc.temporal_spikes_to_vec(1).unwrap(), [expected]);
        }
    }
}
