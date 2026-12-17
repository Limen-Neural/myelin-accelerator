// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact external-model semantics through the public CUDA API (GH #43).

#![cfg(feature = "cuda")]
#![allow(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]

use myelin_accelerator::gif::TemporalDynamics;
use myelin_accelerator::{GpuAccelerator, GpuBuffer};
use myelin_accelerator::{LifState, PerNeuronDynamics, WeightedInput};

const SYNFIRE_CSV: &str = include_str!("fixtures/snn/synfire_lifneuron/lif_norse.csv");
const HIDDEN_Q88: &str = include_str!("fixtures/snn/spikenaut/parameters_weights.mem");
const THRESHOLDS_Q88: &str = include_str!("fixtures/snn/spikenaut/parameters.mem");
const DECAYS_Q88: &str = include_str!("fixtures/snn/spikenaut/parameters_decay.mem");
const OUTPUT_Q88: &str = include_str!("fixtures/snn/spikenaut/parameters_output_weights.mem");

fn decode_q88_file(text: &str) -> Vec<f32> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            let raw = u16::from_str_radix(line.trim(), 16).expect("Q8.8 hex word");
            f32::from(raw as i16) / 256.0
        })
        .collect()
}

fn synfire_rows() -> Vec<(f32, f32, f32)> {
    SYNFIRE_CSV
        .lines()
        .enumerate()
        .map(|(row, line)| {
            let mut fields = line.split(',');
            let mut read = |field| {
                fields
                    .next()
                    .unwrap_or_else(|| panic!("lif_norse.csv row {}: missing {field}", row + 1))
                    .parse::<f32>()
                    .unwrap_or_else(|err| {
                        panic!("lif_norse.csv row {}: invalid {field}: {err}", row + 1)
                    })
            };
            let values = (read("input"), read("membrane"), read("spike"));
            assert!(
                fields.next().is_none(),
                "lif_norse.csv row {}: extra field",
                row + 1
            );
            values
        })
        .collect()
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn synfire_nir_lif_exact_semantics_public_api_matches_pinned_norse_trace() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let rows = synfire_rows();
    assert_eq!(rows.len(), 1000);
    let dynamics = norse_dynamics();
    let mut membrane = GpuBuffer::from_slice(&[0.0f32]).unwrap();
    let mut refractory = GpuBuffer::from_slice(&[0u32]).unwrap();
    let mut spikes = GpuBuffer::<u32>::alloc(1).unwrap();

    for (t, &(input, expected_v, expected_z)) in rows.iter().enumerate() {
        // Host affine projection is w=1,b=0; the LIF input gain is dt/tau=0.04.
        let current = GpuBuffer::from_slice(&[input * 0.04]).unwrap();
        acc.lif_step_with_dynamics(
            LifState {
                membrane: &mut membrane,
                refractory: &mut refractory,
                spikes_out: &mut spikes,
            },
            &current,
            dynamics,
        )
        .unwrap();
        let got_v = membrane.to_vec().unwrap()[0];
        let got_z = spikes.to_vec().unwrap()[0] as f32;
        assert_eq!(got_z, expected_z, "spike mismatch at upsampled tick {t}");
        assert!(
            (got_v - expected_v).abs() <= 1.0e-6,
            "voltage mismatch at upsampled tick {t}: gpu={got_v} norse={expected_v}"
        );
    }
}

fn norse_dynamics() -> TemporalDynamics {
    TemporalDynamics {
        lif_decay: 0.96,
        lif_threshold: 0.1_f32.next_up(), // strict Norse threshold with a >= kernel
        lif_reset: 0.0,
        lif_refractory_ticks: 0,
        ..TemporalDynamics::default()
    }
}

#[test]
#[ignore] // requires GPU
fn norse_threshold_equality_preserves_voltage() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let mut membrane = GpuBuffer::alloc(2).unwrap();
    let mut refractory = GpuBuffer::alloc(2).unwrap();
    let mut spikes = GpuBuffer::alloc(2).unwrap();
    let input = GpuBuffer::from_slice(&[0.1, 0.1_f32.next_up()]).unwrap();
    acc.lif_step_with_dynamics(
        LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        },
        &input,
        norse_dynamics(),
    )
    .unwrap();
    assert_eq!(spikes.to_vec().unwrap(), [0, 1]);
    assert_eq!(membrane.to_vec().unwrap(), [0.1, 0.0]);
}

const TRACE: &str = include_str!("fixtures/snn/spikenaut/trace.csv");

fn spikenaut_stimulus(t: usize) -> [f32; 16] {
    let base = [0.8f32, 0.5, 0.3, 0.6, 0.45];
    let mut out = [0.0f32; 16];
    for (j, value) in base.into_iter().enumerate() {
        out[j] = if (t + j).is_multiple_of(4) {
            value * 0.5
        } else {
            value
        };
    }
    out
}

fn check_hidden_membrane(got_membrane: &[f32], expected: &[f32], t: usize) {
    for n in 0..16 {
        assert!(
            (got_membrane[n] - expected[n]).abs() <= 2.0e-5,
            "membrane differs at tick {t} neuron {n}: gpu={} reference={}",
            got_membrane[n],
            expected[n]
        );
    }
}

fn transpose_readout(output_neuron_major: &[f32]) -> Vec<f32> {
    let mut output_rows = vec![0.0f32; 3 * 16];
    for n in 0..16 {
        for o in 0..3 {
            output_rows[o * 16 + n] = output_neuron_major[n * 3 + o];
        }
    }
    output_rows
}

fn spikenaut_matrices() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let hidden = decode_q88_file(HIDDEN_Q88);
    let decay = decode_q88_file(DECAYS_Q88);
    let threshold = decode_q88_file(THRESHOLDS_Q88);
    let output_neuron_major = decode_q88_file(OUTPUT_Q88);
    assert_eq!(hidden.len(), 256);
    assert_eq!(decay.len(), 16);
    assert_eq!(threshold.len(), 16);
    assert_eq!(output_neuron_major.len(), 48);

    // Add a constant channel 16 carrying the pinned 0.05 inhibitory drive.
    let mut weights17 = Vec::with_capacity(16 * 17);
    for n in 0..16 {
        weights17.extend_from_slice(&hidden[n * 16..(n + 1) * 16]);
        weights17.push(if n >= 12 { 0.05 } else { 0.0 });
    }
    let output_rows = transpose_readout(&output_neuron_major);
    (weights17, decay, threshold, output_rows)
}

struct DeviceBank {
    membrane: GpuBuffer<f32>,
    refractory: GpuBuffer<u32>,
    spikes: GpuBuffer<u32>,
    weights: GpuBuffer<f32>,
    decay: GpuBuffer<f32>,
    threshold: GpuBuffer<f32>,
    reset: f32,
    refractory_ticks: u32,
}

impl DeviceBank {
    fn new(weights: &[f32], decay: &[f32], threshold: &[f32]) -> Self {
        let count = decay.len();
        Self {
            membrane: GpuBuffer::alloc(count).unwrap(),
            refractory: GpuBuffer::alloc(count).unwrap(),
            spikes: GpuBuffer::alloc(count).unwrap(),
            weights: GpuBuffer::from_slice(weights).unwrap(),
            decay: GpuBuffer::from_slice(decay).unwrap(),
            threshold: GpuBuffer::from_slice(threshold).unwrap(),
            reset: 0.0,
            refractory_ticks: 0,
        }
    }

    fn step(&mut self, acc: &GpuAccelerator, stimulus: &[f32]) {
        self.try_step(acc, stimulus).unwrap();
    }

    fn try_step(
        &mut self,
        acc: &GpuAccelerator,
        stimulus: &[f32],
    ) -> Result<(), myelin_accelerator::GpuError> {
        let input = GpuBuffer::from_slice(stimulus)?;
        acc.lif_step_weighted_per_neuron(
            LifState {
                membrane: &mut self.membrane,
                refractory: &mut self.refractory,
                spikes_out: &mut self.spikes,
            },
            WeightedInput {
                weights: &self.weights,
                input_spikes: &input,
            },
            PerNeuronDynamics {
                decay: &self.decay,
                threshold: &self.threshold,
                reset: self.reset,
                refractory_ticks: self.refractory_ticks,
            },
        )
    }
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn spikenaut_bank_exact_hidden_and_readout_semantics_public_api() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let (weights17, decay, threshold, output_rows) = spikenaut_matrices();
    let mut hidden = DeviceBank::new(&weights17, &decay, &threshold);
    // Project only the current tick, as in the training sidecar.
    let mut readout = DeviceBank::new(&output_rows, &[0.0; 3], &[f32::MAX; 3]);
    assert_eq!(TRACE.lines().count(), 96);
    for (t, row) in TRACE.lines().enumerate() {
        let values: Vec<f32> = row.split(',').map(|v| v.parse().unwrap()).collect();
        assert_eq!(values.len(), 36);
        assert_eq!(values[0], t as f32);
        let stim16 = spikenaut_stimulus(t);
        let mut stim17 = stim16.to_vec();
        stim17.push(1.0);
        hidden.step(&acc, &stim17);
        let expected_spikes: Vec<u32> = values[1..17].iter().map(|&v| v as u32).collect();
        let got_spikes = hidden.spikes.to_vec().unwrap();
        assert_eq!(
            got_spikes, expected_spikes,
            "hidden spikes differ at tick {t}"
        );
        check_hidden_membrane(&hidden.membrane.to_vec().unwrap(), &values[17..33], t);
        let spike_current: Vec<f32> = got_spikes.iter().map(|&x| x as f32).collect();
        readout.step(&acc, &spike_current);
        let got_output = readout.membrane.to_vec().unwrap();
        for (got, expected) in got_output.iter().zip(&values[33..]) {
            assert!(
                (got - expected).abs() <= 1.0e-5,
                "tick {t}: {got} != {expected}"
            );
        }
    }
}

#[test]
#[ignore] // requires GPU
fn readout_projects_each_neuron_to_its_exported_triple() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let exported = decode_q88_file(OUTPUT_Q88);
    let mut bank = DeviceBank::new(&transpose_readout(&exported), &[0.0; 3], &[f32::MAX; 3]);
    for (n, expected) in exported.chunks_exact(3).enumerate() {
        let mut spikes = [0.0f32; 16];
        spikes[n] = 1.0;
        bank.step(&acc, &spikes);
        assert_eq!(bank.membrane.to_vec().unwrap(), expected, "neuron {n}");
    }
}

#[test]
#[ignore] // requires GPU
fn subnormal_reset_is_rejected_before_dispatch() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let mut bank = DeviceBank::new(&[1.0], &[1.0], &[0.0]);
    bank.reset = -f32::from_bits(1);
    bank.membrane.upload(&[0.25]).unwrap();
    let result = bank.try_step(&acc, &[1.0]);
    assert!(matches!(
        result,
        Err(myelin_accelerator::GpuError::InvalidInput(_))
    ));
    assert_eq!(bank.membrane.to_vec().unwrap(), [0.25]);
    assert_eq!(bank.refractory.to_vec().unwrap(), [0]);
    assert_eq!(bank.spikes.to_vec().unwrap(), [0]);
}

#[test]
#[ignore] // requires GPU
fn refractory_ticks_hold_nonzero_reset_under_continuous_drive() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let mut bank = DeviceBank::new(&[1.0], &[0.5], &[0.5]);
    bank.reset = -0.25;
    bank.refractory_ticks = 2;
    for (counter, spike) in [(2, 1), (1, 0), (0, 0), (2, 1)] {
        bank.step(&acc, &[1.0]);
        assert_eq!(bank.membrane.to_vec().unwrap(), [-0.25]);
        assert_eq!(bank.refractory.to_vec().unwrap(), [counter]);
        assert_eq!(bank.spikes.to_vec().unwrap(), [spike]);
    }
}

#[test]
#[ignore] // requires GPU
fn distinct_thresholds_separate_equal_voltages() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let mut bank = DeviceBank::new(&[0.5, 0.5], &[0.0; 2], &[0.25, 0.75]);
    bank.step(&acc, &[1.0]);
    assert_eq!(bank.spikes.to_vec().unwrap(), [1, 0]);
    assert_eq!(bank.membrane.to_vec().unwrap(), [0.0, 0.5]);
}

#[test]
#[ignore] // requires GPU
fn short_coefficients_leave_state_unchanged() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let short = &[0.5f32][..];
    let full = &[0.5f32, 0.5][..];
    for (decay, threshold) in [(short, full), (full, short)] {
        let mut bank = DeviceBank::new(&[1.0; 2], full, full);
        bank.membrane.upload(&[0.25, 0.75]).unwrap();
        bank.refractory.upload(&[1, 2]).unwrap();
        bank.spikes.upload(&[1, 0]).unwrap();
        bank.decay = GpuBuffer::from_slice(decay).unwrap();
        bank.threshold = GpuBuffer::from_slice(threshold).unwrap();
        let result = bank.try_step(&acc, &[1.0]);
        assert!(matches!(
            result,
            Err(myelin_accelerator::GpuError::InvalidInput(_))
        ));
        assert_eq!(bank.membrane.to_vec().unwrap(), [0.25, 0.75]);
        assert_eq!(bank.refractory.to_vec().unwrap(), [1, 2]);
        assert_eq!(bank.spikes.to_vec().unwrap(), [1, 0]);
    }
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn weighted_per_neuron_lif_uses_distinct_decay_values() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let mut membrane = GpuBuffer::from_slice(&[0.5f32, 0.5]).unwrap();
    let weights = GpuBuffer::<f32>::alloc(2).unwrap();
    let input = GpuBuffer::<f32>::alloc(1).unwrap();
    let decay = GpuBuffer::from_slice(&[0.25f32, 0.75]).unwrap();
    let threshold = GpuBuffer::from_slice(&[1.0f32, 1.0]).unwrap();
    let mut refractory = GpuBuffer::<u32>::alloc(2).unwrap();
    let mut spikes = GpuBuffer::<u32>::alloc(2).unwrap();
    acc.lif_step_weighted_per_neuron(
        LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        },
        WeightedInput {
            weights: &weights,
            input_spikes: &input,
        },
        PerNeuronDynamics {
            decay: &decay,
            threshold: &threshold,
            reset: 0.0,
            refractory_ticks: 0,
        },
    )
    .unwrap();
    assert_eq!(membrane.to_vec().unwrap(), [0.125, 0.375]);
    assert_eq!(spikes.to_vec().unwrap(), [0, 0]);
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn empty_per_neuron_lif_leaves_output_tails_intact() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let mut membrane = GpuBuffer::alloc(0).unwrap();
    let empty = GpuBuffer::alloc(0).unwrap();
    let mut refractory = GpuBuffer::from_slice(&[2u32]).unwrap();
    let mut spikes = GpuBuffer::from_slice(&[3u32]).unwrap();
    acc.lif_step_weighted_per_neuron(
        LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes,
        },
        WeightedInput {
            weights: &empty,
            input_spikes: &empty,
        },
        PerNeuronDynamics {
            decay: &empty,
            threshold: &empty,
            reset: 0.0,
            refractory_ticks: 0,
        },
    )
    .unwrap();
    assert_eq!(refractory.to_vec().unwrap(), [2]);
    assert_eq!(spikes.to_vec().unwrap(), [3]);
}
