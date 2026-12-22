// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GIF host reference matching `cu/spiking_network.cu`.
//!
//! [`TemporalDynamics::default()`] uses the constants below as defaults for
//! caller-configurable kernel parameters. The CPU kernels provide the numerical
//! reference for GPU temporal-state parity tests.

/// Default membrane leak per GIF tick.
pub const GIF_LEAK: f32 = 0.92;
/// Default synaptic-drive scale.
pub const GIF_DRIVE_SCALE: f32 = 0.75;
/// Default base firing threshold.
pub const GIF_THRESHOLD_BASE: f32 = 0.65;
/// Default adaptation contribution to threshold.
pub const GIF_ADAPTATION_SCALE: f32 = 0.22;
/// Default adaptation decay per tick.
pub const GIF_ADAPTATION_DECAY: f32 = 0.94;
/// Default soft-reset fraction of threshold.
pub const GIF_RESET_RATIO: f32 = 0.35;
/// Default adaptation subtracted from membrane.
pub const GIF_ADAPTATION_TERM: f32 = 0.05;
/// Default reset potential after a spike or during refractory.
pub const LIF_RESET: f32 = 0.0;
/// Default absolute refractory ticks.
pub const LIF_REFRACT_TICK: u32 = 2;
/// Threads per GIF block (matches the CUDA launch).
pub const GIF_BLOCK_SIZE: u32 = 256;

/// Validated neuron dynamics shared by LIF and GIF GPU kernels.
///
/// The defaults are the historical fixed constants. Leak/decay/reset-ratio
/// fields must lie in `[0, 1]`; all floating-point fields must be zero or normal finite values.
/// CUDA fast math flushes subnormal coefficients to zero. Thresholds,
/// reset voltage, synaptic-drive scale, and adaptation couplings may otherwise
/// be negative or positive so callers can model inhibitory or unconventional
/// dynamics deliberately.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalDynamics {
    pub lif_decay: f32,
    pub lif_threshold: f32,
    pub lif_reset: f32,
    pub lif_refractory_ticks: u32,
    pub gif_leak: f32,
    pub gif_drive_scale: f32,
    pub gif_threshold_base: f32,
    pub gif_adaptation_scale: f32,
    pub gif_adaptation_decay: f32,
    pub gif_reset_ratio: f32,
    pub gif_adaptation_term: f32,
}

impl Default for TemporalDynamics {
    fn default() -> Self {
        Self {
            lif_decay: 0.85,
            lif_threshold: 1.0,
            lif_reset: LIF_RESET,
            lif_refractory_ticks: LIF_REFRACT_TICK,
            gif_leak: GIF_LEAK,
            gif_drive_scale: GIF_DRIVE_SCALE,
            gif_threshold_base: GIF_THRESHOLD_BASE,
            gif_adaptation_scale: GIF_ADAPTATION_SCALE,
            gif_adaptation_decay: GIF_ADAPTATION_DECAY,
            gif_reset_ratio: GIF_RESET_RATIO,
            gif_adaptation_term: GIF_ADAPTATION_TERM,
        }
    }
}

impl TemporalDynamics {
    /// Validate values before they cross the Rust/CUDA boundary.
    pub fn validate(self) -> Result<(), String> {
        let finite = [
            ("lif_decay", self.lif_decay),
            ("lif_threshold", self.lif_threshold),
            ("lif_reset", self.lif_reset),
            ("gif_leak", self.gif_leak),
            ("gif_drive_scale", self.gif_drive_scale),
            ("gif_threshold_base", self.gif_threshold_base),
            ("gif_adaptation_scale", self.gif_adaptation_scale),
            ("gif_adaptation_decay", self.gif_adaptation_decay),
            ("gif_reset_ratio", self.gif_reset_ratio),
            ("gif_adaptation_term", self.gif_adaptation_term),
        ];
        if let Some((name, value)) = finite
            .into_iter()
            .find(|(_, v)| !v.is_finite() || v.is_subnormal())
        {
            return Err(format!(
                "temporal dynamics field {name} must be finite and non-subnormal, got {value}"
            ));
        }
        if let Some((name, value)) = [
            ("lif_decay", self.lif_decay),
            ("gif_leak", self.gif_leak),
            ("gif_adaptation_decay", self.gif_adaptation_decay),
            ("gif_reset_ratio", self.gif_reset_ratio),
        ]
        .into_iter()
        .find(|(_, v)| !(0.0..=1.0).contains(v))
        {
            return Err(format!(
                "temporal dynamics field {name} must be in [0, 1], got {value}"
            ));
        }
        Ok(())
    }
}

/// Grid.x for GIF launches. Rejects empty counts and counts that would wrap
/// `u32` when divided into blocks.
pub fn gif_grid(neuron_count: usize) -> Result<u32, String> {
    if neuron_count == 0 {
        return Err("temporal state requires neuron_count > 0".into());
    }
    let blocks = (neuron_count as u128).div_ceil(GIF_BLOCK_SIZE as u128);
    if blocks > u32::MAX as u128 {
        return Err(format!(
            "temporal grid exceeds u32 block limit (requested {neuron_count} neurons)"
        ));
    }
    Ok(blocks.max(1) as u32)
}

/// Per-neuron mutable GIF state.
pub struct GifNeuronState<'a> {
    pub membrane: &'a mut [f32],
    pub adaptation: &'a mut [f32],
    pub refractory: &'a mut [u32],
    pub spikes_out: &'a mut [u32],
}

/// Read-only GIF inputs for one step.
pub struct GifStepInputs<'a> {
    /// Row-major `n_neurons × n_inputs` synapse matrix.
    pub weights: &'a [f32],
    pub input_spikes: &'a [f32],
    pub input_current: &'a [f32],
}

/// Host GIF step matching `gif_step_weighted`.
///
/// `n_neurons` and `n_inputs` are derived from the buffer lengths. All buffers
/// are length-checked; panics only on programmer error in tests.
pub fn gif_step_weighted(neurons: &mut GifNeuronState<'_>, inputs: &GifStepInputs<'_>) {
    gif_step_weighted_with_dynamics(neurons, inputs, &TemporalDynamics::default())
        .expect("default temporal dynamics are valid");
}

// CUDA fast math flushes both operands and results at each f32 operation.
pub(crate) fn flush_subnormal(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

/// Host GIF step with caller-selected dynamics, matching the CUDA contract.
/// Uses fused multiply-add and flushes subnormal intermediates like the
/// fast-math kernels, including during decay and soft reset.
pub fn gif_step_weighted_with_dynamics(
    neurons: &mut GifNeuronState<'_>,
    inputs: &GifStepInputs<'_>,
    dynamics: &TemporalDynamics,
) -> Result<(), String> {
    dynamics.validate()?;
    let n_neurons = neurons.membrane.len();
    let n_inputs = inputs.input_spikes.len();
    assert_eq!(neurons.adaptation.len(), n_neurons);
    assert_eq!(neurons.refractory.len(), n_neurons);
    assert_eq!(neurons.spikes_out.len(), n_neurons);
    assert_eq!(inputs.input_current.len(), n_neurons);
    assert_eq!(inputs.weights.len(), n_neurons.saturating_mul(n_inputs));

    for tid in 0..n_neurons {
        let mut v = flush_subnormal(neurons.membrane[tid]);
        let mut a = flush_subnormal(
            flush_subnormal(neurons.adaptation[tid]) * dynamics.gif_adaptation_decay,
        );
        let mut spike = 0u32;
        let r = neurons.refractory[tid];

        if r > 0 {
            v = dynamics.lif_reset;
            neurons.refractory[tid] = r - 1;
        } else {
            let row = &inputs.weights[tid * n_inputs..tid * n_inputs + n_inputs];
            let mut drive = 0.0f32;
            for (weight, spike) in row.iter().zip(inputs.input_spikes.iter()) {
                drive = flush_subnormal(
                    flush_subnormal(*weight).mul_add(flush_subnormal(*spike), drive),
                );
            }
            let scaled = flush_subnormal(drive * dynamics.gif_drive_scale);
            v = flush_subnormal(v.mul_add(dynamics.gif_leak, scaled));
            v = flush_subnormal((-a).mul_add(dynamics.gif_adaptation_term, v));
            v = flush_subnormal(v + flush_subnormal(inputs.input_current[tid]));
            let threshold = flush_subnormal(
                a.mul_add(dynamics.gif_adaptation_scale, dynamics.gif_threshold_base),
            );
            if v >= threshold {
                spike = 1;
                v = flush_subnormal((-threshold).mul_add(dynamics.gif_reset_ratio, v));
                a += 1.0;
                neurons.refractory[tid] = dynamics.lif_refractory_ticks;
            }
        }
        neurons.adaptation[tid] = a;
        neurons.membrane[tid] = v;
        neurons.spikes_out[tid] = spike;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gif_flushes_subnormal_state_before_integration() {
        let tiny = f32::from_bits(0x007f_ffff);
        let mut state = GifNeuronState {
            membrane: &mut [tiny],
            adaptation: &mut [tiny],
            refractory: &mut [0],
            spikes_out: &mut [0],
        };
        gif_step_weighted(
            &mut state,
            &GifStepInputs {
                weights: &[0.0],
                input_spikes: &[0.0],
                input_current: &[0.0],
            },
        );
        assert_eq!(state.membrane, &[0.0]);
        assert_eq!(state.adaptation, &[0.0]);
    }

    #[test]
    fn subnormal_thresholds_are_rejected_before_cuda_can_flush_them() {
        for threshold in [f32::from_bits(1), -f32::from_bits(1)] {
            let dynamics = TemporalDynamics {
                gif_threshold_base: threshold,
                ..TemporalDynamics::default()
            };
            assert!(
                dynamics
                    .validate()
                    .unwrap_err()
                    .contains("gif_threshold_base")
            );
        }
    }

    #[test]
    fn gif_step_fires_and_adapts() {
        let mut membrane = vec![0.8f32];
        let mut adaptation = vec![0.0f32];
        let weights = vec![1.0f32];
        let input = vec![1.0f32];
        let mut refract = vec![0u32];
        let mut spikes = vec![0u32];
        let mut neurons = GifNeuronState {
            membrane: &mut membrane,
            adaptation: &mut adaptation,
            refractory: &mut refract,
            spikes_out: &mut spikes,
        };
        let inputs = GifStepInputs {
            weights: &weights,
            input_spikes: &input,
            input_current: &[0.0],
        };
        gif_step_weighted(&mut neurons, &inputs);
        // drive = 1, v = 0.8*0.92 + 0.75 - 0 = 1.486; threshold = 0.65 → spike
        assert_eq!(spikes[0], 1);
        assert!(adaptation[0] > 0.9);
        assert_eq!(refract[0], LIF_REFRACT_TICK);
        let threshold = GIF_THRESHOLD_BASE; // a was 0 after decay from 0
        let v_pre = 0.8 * GIF_LEAK + GIF_DRIVE_SCALE;
        let expected_v = v_pre - threshold * GIF_RESET_RATIO;
        assert!((membrane[0] - expected_v).abs() < 1e-5);
    }

    #[test]
    fn gif_step_respects_refractory() {
        let mut neuron = GifNeuronState {
            membrane: &mut [9.0],
            adaptation: &mut [2.0],
            refractory: &mut [1],
            spikes_out: &mut [99],
        };
        gif_step_weighted(
            &mut neuron,
            &GifStepInputs {
                weights: &[1.0],
                input_spikes: &[1.0],
                input_current: &[0.0],
            },
        );
        assert_eq!(neuron.spikes_out[0], 0);
        assert_eq!(neuron.membrane[0], LIF_RESET);
        assert_eq!(neuron.refractory[0], 0);
        assert!((neuron.adaptation[0] - 2.0 * GIF_ADAPTATION_DECAY).abs() < 1e-6);
    }

    #[test]
    fn gif_step_adds_input_current() {
        let mut membrane = [0.0; 2];
        let mut spikes = [0; 2];
        gif_step_weighted(
            &mut GifNeuronState {
                membrane: &mut membrane,
                adaptation: &mut [0.0; 2],
                refractory: &mut [0; 2],
                spikes_out: &mut spikes,
            },
            &GifStepInputs {
                weights: &[0.0; 2],
                input_spikes: &[0.0],
                input_current: &[0.5, -0.25],
            },
        );
        assert_eq!(membrane, [0.5, -0.25]);
        assert_eq!(spikes, [0, 0]);
    }

    #[test]
    fn temporal_dynamics_validation_rejects_nonfinite_and_out_of_range() {
        let valid = TemporalDynamics::default();
        assert!(valid.validate().is_ok());
        for (field, bad) in [
            (
                "lif_decay",
                TemporalDynamics {
                    lif_decay: f32::NAN,
                    ..valid
                },
            ),
            (
                "lif_decay",
                TemporalDynamics {
                    lif_decay: -0.01,
                    ..valid
                },
            ),
            (
                "lif_threshold",
                TemporalDynamics {
                    lif_threshold: f32::INFINITY,
                    ..valid
                },
            ),
            (
                "gif_leak",
                TemporalDynamics {
                    gif_leak: 1.01,
                    ..valid
                },
            ),
        ] {
            assert!(bad.validate().unwrap_err().contains(field));
        }
        let mut bad = valid;
        bad.gif_adaptation_decay = 1.01;
        assert!(bad.validate().unwrap_err().contains("gif_adaptation_decay"));
        let mut bad = valid;
        bad.gif_reset_ratio = -0.01;
        assert!(bad.validate().unwrap_err().contains("gif_reset_ratio"));
    }

    #[test]
    fn gif_custom_dynamics_change_result() {
        let custom = TemporalDynamics {
            gif_leak: 0.5,
            gif_drive_scale: 0.5,
            gif_threshold_base: 0.9,
            ..TemporalDynamics::default()
        };
        let run = |dynamics: &TemporalDynamics| {
            let mut membrane = vec![0.8f32];
            let mut adaptation = vec![0.0f32];
            let weights = vec![1.0f32];
            let input = vec![1.0f32];
            let mut refract = vec![0u32];
            let mut spikes = vec![0u32];
            gif_step_weighted_with_dynamics(
                &mut GifNeuronState {
                    membrane: &mut membrane,
                    adaptation: &mut adaptation,
                    refractory: &mut refract,
                    spikes_out: &mut spikes,
                },
                &GifStepInputs {
                    weights: &weights,
                    input_spikes: &input,
                    input_current: &[0.0],
                },
                dynamics,
            )
            .unwrap();
            (membrane[0], spikes[0])
        };
        assert_ne!(
            run(&TemporalDynamics::default()),
            run(&custom),
            "caller-selected dynamics must affect the host reference"
        );
    }

    #[test]
    fn gif_grid_rejects_zero_and_u32_wrap() {
        assert!(gif_grid(0).is_err());
        assert_eq!(gif_grid(1).unwrap(), 1);
        assert_eq!(gif_grid(GIF_BLOCK_SIZE as usize).unwrap(), 1);
        assert_eq!(gif_grid(GIF_BLOCK_SIZE as usize + 1).unwrap(), 2);
        let max = (u32::MAX as usize) * (GIF_BLOCK_SIZE as usize);
        assert_eq!(gif_grid(max).unwrap(), u32::MAX);
        assert!(gif_grid(max + 1).is_err());
        assert!(gif_grid(usize::MAX).is_err());
    }
}
