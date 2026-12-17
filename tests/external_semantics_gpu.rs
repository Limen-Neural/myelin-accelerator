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
    let dynamics = TemporalDynamics {
        lif_decay: 0.96, // 1 - dt/tau = 1 - 1e-4/0.0025
        lif_threshold: 0.1,
        lif_reset: 0.0,
        lif_refractory_ticks: 0,
        ..TemporalDynamics::default()
    };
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

struct SpikenautReference {
    weights: Vec<Vec<f32>>,
    decay: Vec<f32>,
    threshold: Vec<f32>,
    v: Vec<f32>,
    output_weights: Vec<f32>,
    output: [f32; 3],
}

impl SpikenautReference {
    fn new() -> Self {
        let hidden = decode_q88_file(HIDDEN_Q88);
        Self {
            weights: hidden.chunks_exact(16).map(<[_]>::to_vec).collect(),
            decay: decode_q88_file(DECAYS_Q88),
            threshold: decode_q88_file(THRESHOLDS_Q88),
            v: vec![0.0; 16],
            output_weights: decode_q88_file(OUTPUT_Q88),
            output: [0.0; 3],
        }
    }

    fn step(&mut self, stim: &[f32; 16]) -> Vec<u32> {
        let mut spikes = vec![0u32; 16];
        for n in 0..16 {
            // Port of tools/hamming_lif.py:_weighted_input at the pinned commit:
            // rounded multiply and rounded addition in input-index order.
            let mut input = 0.0f32;
            for c in 0..16 {
                let product = self.weights[n][c] * stim[c];
                input += product;
            }
            if n >= 12 {
                input += 0.05; // pinned exp-024 Dale inhibitory drive
            }
            let decayed = self.decay[n] * self.v[n];
            self.v[n] = decayed + input;
            if self.v[n] >= self.threshold[n] {
                spikes[n] = 1;
                self.v[n] = 0.0;
            }
        }
        self.update_readout(&spikes);
        spikes
    }
    fn update_readout(&mut self, spikes: &[u32]) {
        for (weights, _) in self
            .output_weights
            .chunks_exact(3)
            .zip(spikes)
            .filter(|(_, spike)| **spike != 0)
        {
            for (out, weight) in self.output.iter_mut().zip(weights) {
                *out += weight;
            }
        }
    }
}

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
        }
    }

    fn step(&mut self, acc: &GpuAccelerator, stimulus: &[f32]) {
        let input = GpuBuffer::from_slice(stimulus).unwrap();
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
                reset: 0.0,
                refractory_ticks: 0,
            },
        )
        .unwrap();
    }
}

#[test]
#[ignore] // requires GPU + driver >= 570
fn spikenaut_bank_exact_hidden_and_readout_semantics_public_api() {
    let acc = GpuAccelerator::require_gpu().unwrap();
    let (weights17, decay, threshold, output_rows) = spikenaut_matrices();
    let mut hidden = DeviceBank::new(&weights17, &decay, &threshold);
    // Unit decay and an unreachable threshold turn this bank into a readout accumulator.
    let mut readout = DeviceBank::new(&output_rows, &[1.0; 3], &[f32::MAX; 3]);
    let mut reference = SpikenautReference::new();
    for t in 0..96 {
        let stim16 = spikenaut_stimulus(t);
        let mut stim17 = stim16.to_vec();
        stim17.push(1.0);
        hidden.step(&acc, &stim17);
        let expected_spikes = reference.step(&stim16);
        let got_spikes = hidden.spikes.to_vec().unwrap();
        assert_eq!(
            got_spikes, expected_spikes,
            "hidden spikes differ at tick {t}"
        );
        check_hidden_membrane(&hidden.membrane.to_vec().unwrap(), &reference.v, t);
        let spike_current: Vec<f32> = got_spikes.iter().map(|&x| x as f32).collect();
        readout.step(&acc, &spike_current);
    }

    let got_output = readout.membrane.to_vec().unwrap();
    for o in 0..3 {
        assert!(
            (got_output[o] - reference.output[o]).abs() <= 1.0e-5,
            "readout output {o}: gpu={} reference={}",
            got_output[o],
            reference.output[o]
        );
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
