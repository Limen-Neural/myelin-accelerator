// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::capability::{
    Backend, CapabilityFacts, CapabilityReport, ComputeCapability, ExecutionPolicy, FallbackReason,
    FallbackRecord, KernelAvailability, apply_failure_to_facts, evaluate_capabilities,
    sanitize_diagnostic,
};
use crate::gif::TemporalDynamics;
use crate::gpu::context::{CurrentContextGuard, GpuContext};
use crate::gpu::error::{GpuError, GpuResult};
use crate::gpu::kernel::KernelModule;
use crate::gpu::memory::{BufferUse, GpuBuffer, LaunchAccess};
use crate::gpu::routing_ops::RoutingScratch;
use crate::gpu::temporal::TemporalState;
use crate::launch_hook::{LaunchFailure, LaunchType, report_launch_failure};
use cust::stream::{Stream, StreamFlags};
use std::cell::RefCell;
use tracing::warn;

pub(crate) mod cosine;
pub(crate) mod lif;
pub(crate) mod poisson;
pub(crate) mod routing;
pub(crate) mod satsolver;
pub(crate) mod satsolver_walksat;
pub(crate) mod stdp;
pub(crate) mod ternary;

/// Owns CUDA resources whose explicit teardown is implemented in `Drop`.
///
/// Kernel modules rely on the accelerator context. Every CUDA-owning
/// field added here must be handled in `Drop`, while our context is current,
/// before restoring the caller binding and releasing `_ctx`. Keep `_ctx` last
/// as a defensive lifetime backstop; field order alone is not the teardown.
/// If teardown cannot capture or activate the context, the process aborts:
/// unwinding or returning would destroy resources under an unknown context.
pub struct GpuAccelerator {
    modules: Option<KernelModule>,
    stream: Option<Stream>,
    pub(crate) temporal_state: Option<TemporalState>,
    pub(crate) temporal_dynamics: TemporalDynamics,
    aux_partial_scores: RefCell<Option<GpuBuffer<i32>>>,
    aux_partial_walkers: RefCell<Option<GpuBuffer<i32>>>,
    pub(super) routing_scratch: RefCell<Option<RoutingScratch>>,
    capabilities: CapabilityReport,
    _ctx: Option<GpuContext>,
}

struct InitFailure {
    facts: CapabilityFacts,
    reason: FallbackReason,
    detail: String,
}

#[derive(Clone, Copy)]
pub(crate) struct LaunchShape {
    pub(crate) grid: u32,
    pub(crate) grid_y: u32,
    pub(crate) block: u32,
    pub(crate) shared_mem: u32,
}

impl GpuAccelerator {
    /// Construct with [`ExecutionPolicy::PreferGpu`] (caller-approved CPU fallback).
    pub fn new() -> Self {
        match Self::with_policy(ExecutionPolicy::PreferGpu) {
            Ok(acc) => acc,
            Err(_) => unreachable!("PreferGpu construction is infallible"),
        }
    }

    /// Fail closed: never return a CPU-backend accelerator.
    pub fn require_gpu() -> GpuResult<Self> {
        Self::with_policy(ExecutionPolicy::RequireGpu)
    }

    /// Construct under an explicit execution policy.
    pub fn with_policy(policy: ExecutionPolicy) -> GpuResult<Self> {
        match Self::try_init_gpu(policy) {
            Ok(acc) => Ok(acc),
            Err(failure) => {
                let detail = sanitize_diagnostic(&failure.detail);
                let capabilities =
                    capability_report_for_failure(failure.facts, failure.reason, detail.as_str());
                match policy {
                    ExecutionPolicy::PreferGpu => {
                        warn!(
                            reason = failure.reason.code(),
                            backend = Backend::Cpu.code(),
                            detail = detail.as_str(),
                            "GPU unavailable; using CPU fallback"
                        );
                        Ok(Self::cpu_fallback(capabilities))
                    }
                    ExecutionPolicy::RequireGpu => {
                        Err(GpuError::unavailable(failure.reason, detail))
                    }
                }
            }
        }
    }

    fn try_init_gpu(policy: ExecutionPolicy) -> Result<Self, InitFailure> {
        let current_context = CurrentContextGuard::capture();
        let mut facts = crate::host_facts();

        let ctx = Self::init_cuda_context(&mut facts)?;
        let modules = Self::load_kernel_modules(&mut facts, policy)?;
        let stream = Self::create_default_stream(&facts)?;

        Ok(Self::finish_gpu_init(
            ctx,
            modules,
            stream,
            facts,
            current_context,
        ))
    }

    fn init_cuda_context(facts: &mut CapabilityFacts) -> Result<GpuContext, InitFailure> {
        let ctx = match GpuContext::init() {
            Ok(ctx) => ctx,
            Err(e) => {
                let reason = classify_context_failure(facts, &e);
                return Err(InitFailure {
                    facts: facts.clone(),
                    reason,
                    detail: e.to_string(),
                });
            }
        };

        if facts.compute_capability.is_none() {
            facts.compute_capability = ctx.compute_capability;
        }
        match facts.compute_capability {
            Some(cc) if cc.meets_minimum() => Ok(ctx),
            Some(cc) => Err(InitFailure {
                facts: facts.clone(),
                reason: FallbackReason::UnsupportedHardware,
                detail: format!(
                    "compute capability {cc} is below required {}",
                    ComputeCapability::REQUIRED
                ),
            }),
            None => Err(InitFailure {
                facts: facts.clone(),
                reason: FallbackReason::DriverRuntimeFailure,
                detail: "compute capability query failed".to_string(),
            }),
        }
    }

    fn load_kernel_modules(
        facts: &mut CapabilityFacts,
        policy: ExecutionPolicy,
    ) -> Result<Option<KernelModule>, InitFailure> {
        match KernelModule::load_with_availability() {
            Ok(modules) => {
                facts.kernels = KernelAvailability::all_available();
                Ok(Some(modules))
            }
            Err(failure) => {
                facts.kernels = failure.availability;
                let reason = failure
                    .error
                    .fallback_reason()
                    .unwrap_or(FallbackReason::DriverRuntimeFailure);
                if policy == ExecutionPolicy::RequireGpu {
                    return Err(InitFailure {
                        facts: facts.clone(),
                        reason,
                        detail: failure.error.to_string(),
                    });
                }
                warn!(
                    reason = reason.code(),
                    detail = sanitize_diagnostic(&failure.error.to_string()),
                    "fatbin/PTX load failed; continuing with shim-only temporal path when possible"
                );
                Ok(None)
            }
        }
    }

    fn create_default_stream(facts: &CapabilityFacts) -> Result<Stream, InitFailure> {
        Stream::new(StreamFlags::DEFAULT, None).map_err(|e| InitFailure {
            facts: facts.clone(),
            reason: FallbackReason::DriverRuntimeFailure,
            detail: format!("{e:?}"),
        })
    }

    fn finish_gpu_init(
        ctx: GpuContext,
        modules: Option<KernelModule>,
        stream: Stream,
        facts: CapabilityFacts,
        current_context: CurrentContextGuard,
    ) -> Self {
        let capabilities = capability_report_for_success(facts, modules.is_some());
        let accelerator = Self {
            _ctx: Some(ctx),
            modules,
            stream: Some(stream),
            temporal_state: None,
            temporal_dynamics: TemporalDynamics::default(),
            aux_partial_scores: RefCell::new(None),
            aux_partial_walkers: RefCell::new(None),
            routing_scratch: RefCell::new(None),
            capabilities,
        };
        current_context.disarm();
        accelerator
    }

    fn cpu_fallback(capabilities: CapabilityReport) -> Self {
        Self {
            _ctx: None,
            modules: None,
            stream: None,
            temporal_state: None,
            temporal_dynamics: TemporalDynamics::default(),
            aux_partial_scores: RefCell::new(None),
            aux_partial_walkers: RefCell::new(None),
            routing_scratch: RefCell::new(None),
            capabilities,
        }
    }

    /// `true` when a CUDA context, stream, and kernel modules are ready for GPU use.
    pub fn is_ready(&self) -> bool {
        self._ctx.is_some()
            && self.stream.is_some()
            && self.modules.is_some()
            && self.capabilities.gpu_usable()
    }

    /// `true` when [`Self::is_ready`] and fatbin/PTX modules loaded successfully.
    pub fn kernels_ready(&self) -> bool {
        self.is_ready()
    }

    pub(crate) fn require_ready(&self) -> GpuResult<()> {
        if self.is_ready() {
            Ok(())
        } else {
            Err(self.unavailable_error())
        }
    }

    pub(crate) fn has_context(&self) -> bool {
        self._ctx.is_some()
    }

    pub(crate) fn require_context_current(&self) -> GpuResult<()> {
        if !self.has_context() {
            return Err(self.unavailable_error());
        }
        self._ctx
            .as_ref()
            .expect("has_context checked above")
            .require_current()
    }

    pub(super) fn prepare_launch<'a, const N: usize>(
        &'a self,
        count: usize,
        buffers: [Option<BufferUse<'a>>; N],
    ) -> GpuResult<LaunchAccess<'a>> {
        if count == 0 {
            self.require_ready()?;
            return Ok(LaunchAccess::empty());
        }
        self.validate_buffer_owners(&buffers)?;
        LaunchAccess::prepare(
            self.ready_stream()?,
            buffers.into_iter().flatten().collect(),
        )
    }

    pub(super) fn validate_buffer_owners(
        &self,
        buffers: &[Option<BufferUse<'_>>],
    ) -> GpuResult<()> {
        self.require_ready()?;
        self.require_context_current()?;
        let owner = self._ctx.as_ref().expect("current context")._ctx.as_raw() as usize;
        if buffers
            .iter()
            .flatten()
            .any(|buffer| buffer.context != Some(owner))
        {
            return Err(GpuError::invalid_input(
                "buffer belongs to a different CUDA context",
            ));
        }
        Ok(())
    }

    pub(crate) fn ptx_launch_error(
        kernel_name: &str,
        shape: LaunchShape,
        neuron_count: Option<usize>,
        error: impl std::fmt::Debug,
    ) -> GpuError {
        Self::reported_launch_error(
            kernel_name,
            LaunchType::PtxFatbin,
            shape,
            neuron_count,
            error,
        )
    }

    fn reported_launch_error(
        kernel_name: &str,
        launch_type: LaunchType,
        shape: LaunchShape,
        neuron_count: Option<usize>,
        error: impl std::fmt::Debug,
    ) -> GpuError {
        let gpu_error = GpuError::LaunchFailed(format!("{kernel_name} launch: {error:?}"));
        report_launch_failure(LaunchFailure {
            kernel_name: kernel_name.to_string(),
            launch_type,
            grid: (shape.grid, shape.grid_y, 1),
            block: (shape.block, 1, 1),
            shared_mem: shape.shared_mem,
            neuron_count,
            error: gpu_error.to_string(),
            jit_error_log: None,
            jit_info_log: None,
        });
        gpu_error
    }

    /// Snapshot of the capability probe used to select this backend.
    pub fn capabilities(&self) -> &CapabilityReport {
        &self.capabilities
    }

    /// Implementation selected for this instance.
    pub fn selected_backend(&self) -> Backend {
        self.capabilities.selected_backend
    }

    /// Fallback record when this instance is not running on CUDA.
    pub fn fallback(&self) -> Option<&FallbackRecord> {
        self.capabilities.fallback.as_ref()
    }

    pub fn kernels(&self) -> GpuResult<&KernelModule> {
        self.modules
            .as_ref()
            .ok_or_else(|| self.unavailable_error())
    }

    pub(crate) fn has_modules(&self) -> bool {
        self.modules.is_some()
    }

    pub(crate) fn cuda_stream(&self) -> Option<&Stream> {
        self.stream.as_ref()
    }

    pub fn synchronize(&self) -> GpuResult<()> {
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| self.unavailable_error())?;
        stream.synchronize().map_err(|e| {
            GpuError::LaunchFailed(sanitize_diagnostic(&format!("stream sync: {e:?}")))
        })
    }

    pub(crate) fn unavailable_error(&self) -> GpuError {
        match &self.capabilities.fallback {
            Some(fb) => GpuError::unavailable(fb.reason, fb.detail.clone()),
            None => GpuError::NoGpu,
        }
    }

    /// Return the current stream, or the unavailable error on CPU-only builds.
    pub(crate) fn ready_stream(&self) -> GpuResult<&Stream> {
        self.stream.as_ref().ok_or_else(|| self.unavailable_error())
    }

    pub(crate) fn launch_error(kernel: &str, error: impl std::fmt::Debug) -> GpuError {
        GpuError::LaunchFailed(sanitize_diagnostic(&format!("{kernel} launch: {error:?}")))
    }

    pub(crate) fn zero_output_prefix(
        &self,
        output: &mut GpuBuffer<f32>,
        count: usize,
    ) -> GpuResult<()> {
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| self.unavailable_error())?;
        self.validate_buffer_owners(&[output.usage()])?;
        // SAFETY: output and stream remain alive until the synchronization
        // below completes; all accelerator work uses this same stream.
        unsafe { output.zero_prefix_on(count, stream) }?;
        self.synchronize()
    }

    pub(crate) fn shared_memory_opt_in_limit() -> GpuResult<u32> {
        let device = cust::device::Device::get_device(0)
            .map_err(|e| GpuError::CudaError(format!("device query: {e:?}")))?;
        let mut value = 0i32;
        // SAFETY: the driver writes one integer to a live, aligned local.
        // The device handle comes from the successful lookup above.
        let result = unsafe {
            cust::sys::cuDeviceGetAttribute(
                &mut value as *mut i32,
                cust::sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                device.as_raw(),
            )
        };
        if result as i32 != 0 {
            return Err(GpuError::CudaError(format!(
                "cuDeviceGetAttribute shared-memory opt-in limit: {result:?}"
            )));
        }
        u32::try_from(value)
            .map_err(|_| GpuError::CudaError("shared-memory opt-in limit is negative".into()))
    }

    pub(crate) fn opt_in_dynamic_shared_mem(
        function: &cust::function::Function<'_>,
        shared_bytes: u32,
        kernel_name: &str,
    ) -> GpuResult<()> {
        let value = i32::try_from(shared_bytes).map_err(|_| {
            GpuError::LaunchFailed(format!(
                "{kernel_name}: shared-memory size exceeds i32 opt-in limit"
            ))
        })?;
        let result = unsafe {
            cust::sys::cuFuncSetAttribute(
                function.to_raw(),
                cust::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                value,
            )
        };
        if result as i32 != 0 {
            return Err(GpuError::CudaError(format!(
                "cuFuncSetAttribute {kernel_name} shared-memory opt-in: {result:?}"
            )));
        }
        Ok(())
    }

    fn expect_len(name: &str, actual: usize, minimum: usize) -> GpuResult<()> {
        if actual < minimum {
            return Err(GpuError::invalid_input(format!(
                "{name} too small: need at least {minimum} elements, got {actual}"
            )));
        }
        Ok(())
    }

    fn ceil_div_u32(value: u32, divisor: u32) -> u32 {
        value.div_ceil(divisor)
    }
}

impl Drop for GpuAccelerator {
    fn drop(&mut self) {
        let Some(ctx) = self._ctx.as_ref() else {
            // CPU fallback owns no CUDA resources and makes no CUDA calls.
            return;
        };
        let current_context = match CurrentContextGuard::enter(ctx) {
            Ok(guard) => guard,
            Err(error) => {
                // Returning OR panicking would run field destructors under
                // an unknown context. There is no fallible Drop API and no
                // safe recovery here without leaking resources. Fail-stop;
                // even a failed diagnostic write must not cause unwinding.
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "fatal: cannot establish accelerator context for teardown: {error:?}"
                );
                std::process::abort();
            }
        };
        // Move every resource out before any fallible work or user-provided
        // tracing callback. Reverse local declaration order also preserves
        // teardown during unwinding: these locals drop before the guard.
        let modules = self.modules.take();
        let stream = self.stream.take();
        let temporal_state = self.temporal_state.take();
        let partial_walkers = self.aux_partial_walkers.get_mut().take();
        let partial_scores = self.aux_partial_scores.get_mut().take();
        let routing_scratch = self.routing_scratch.get_mut().take();
        if let Some(stream) = &stream
            && let Err(error) = stream.synchronize()
        {
            warn!(
                ?error,
                "accelerator stream synchronization failed during drop"
            );
        }
        // Explicit ownership invariant: synchronize -> scratch -> stream ->
        // modules -> caller context restoration -> final context release.
        drop(routing_scratch);
        drop(partial_scores);
        drop(partial_walkers);
        drop(temporal_state);
        drop(stream);
        drop(modules);
        drop(current_context);
        drop(self._ctx.take());
    }
}

impl Default for GpuAccelerator {
    fn default() -> Self {
        Self::new()
    }
}

fn classify_init_failure(facts: &CapabilityFacts) -> FallbackReason {
    if !facts.runtime_available {
        FallbackReason::DriverRuntimeFailure
    } else if !facts.device_available {
        FallbackReason::DeviceUnavailable
    } else if facts
        .compute_capability
        .is_some_and(|cc| !cc.meets_minimum())
    {
        FallbackReason::UnsupportedHardware
    } else {
        FallbackReason::DriverRuntimeFailure
    }
}

fn classify_context_failure(facts: &CapabilityFacts, error: &GpuError) -> FallbackReason {
    error
        .fallback_reason()
        .unwrap_or_else(|| classify_init_failure(facts))
}

fn capability_report_for_success(
    mut facts: CapabilityFacts,
    kernels_loaded: bool,
) -> CapabilityReport {
    facts.runtime_available = true;
    facts.device_available = true;
    if kernels_loaded {
        facts.kernels = KernelAvailability::all_available();
    }
    evaluate_capabilities(&facts)
}

fn capability_report_for_failure(
    mut facts: CapabilityFacts,
    reason: FallbackReason,
    detail: &str,
) -> CapabilityReport {
    apply_failure_to_facts(&mut facts, reason);
    let mut report = evaluate_capabilities(&facts);
    report.selected_backend = Backend::Cpu;
    report.fallback = Some(FallbackRecord::cpu(reason, detail));
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LifState, WeightedInput};

    #[test]
    #[ignore] // requires a CUDA device
    fn rejected_lif_wrappers_drain_previously_queued_work() {
        use std::sync::mpsc;
        use std::time::Duration;
        let acc = GpuAccelerator::require_gpu().unwrap();
        let empty = GpuBuffer::alloc(0).unwrap();
        let input = GpuBuffer::from_slice(&[1.0f32]).unwrap();
        let mut membrane = GpuBuffer::<f32>::alloc(1).unwrap();
        let mut refractory = GpuBuffer::alloc(1).unwrap();
        let mut spikes_out = GpuBuffer::alloc(1).unwrap();
        for weighted in [false, true] {
            let (done, completion) = mpsc::channel();
            acc.ready_stream()
                .unwrap()
                .add_callback(Box::new(move || {
                    std::thread::sleep(Duration::from_millis(25));
                    let _ = done.send(());
                }))
                .unwrap();
            let state = LifState {
                membrane: &mut membrane,
                refractory: &mut refractory,
                spikes_out: &mut spikes_out,
            };
            let result = if weighted {
                acc.lif_step_weighted(
                    state,
                    WeightedInput {
                        weights: &empty,
                        input_spikes: &input,
                    },
                )
            } else {
                acc.lif_step(state, &empty)
            };
            assert!(matches!(result, Err(GpuError::InvalidInput(_))));
            completion
                .try_recv()
                .expect("queued callback must finish before return");
        }
    }

    #[test]
    fn fallback_report_preserves_sanitized_initialization_detail() {
        let facts = CapabilityFacts {
            cuda_built: true,
            runtime_available: true,
            device_available: true,
            compute_capability: Some(ComputeCapability::REQUIRED),
            kernels: KernelAvailability::compiled_unverified(),
        };

        let report = capability_report_for_failure(
            facts,
            FallbackReason::KernelSpecializationUnavailable,
            "PTX load failed module=/home/alice/private.ptx InvalidPtx",
        );
        let fallback = report.fallback.expect("failed initialization falls back");

        assert_eq!(
            fallback.reason,
            FallbackReason::KernelSpecializationUnavailable
        );
        assert_eq!(fallback.detail, "PTX load failed module=<path> InvalidPtx");
    }

    #[test]
    fn typed_context_failure_reason_takes_precedence_over_stale_facts() {
        let facts = CapabilityFacts {
            cuda_built: true,
            runtime_available: true,
            device_available: true,
            compute_capability: Some(ComputeCapability::REQUIRED),
            kernels: KernelAvailability::compiled_unverified(),
        };
        let error =
            GpuError::unavailable(FallbackReason::DeviceUnavailable, "get_device(0): NoDevice");

        assert_eq!(
            classify_context_failure(&facts, &error),
            FallbackReason::DeviceUnavailable
        );
    }

    #[test]
    fn successful_initialization_overrides_stale_negative_facts() {
        let facts = CapabilityFacts {
            cuda_built: true,
            runtime_available: false,
            device_available: false,
            compute_capability: Some(ComputeCapability::REQUIRED),
            kernels: KernelAvailability::compiled_unverified(),
        };

        let report = capability_report_for_success(facts, true);

        assert!(report.runtime_available);
        assert!(report.device_available);
        assert!(report.gpu_usable());
        assert_eq!(report.selected_backend, Backend::Cuda);
    }

    fn gate_stream(reader: &GpuAccelerator) -> std::sync::mpsc::Sender<()> {
        use std::sync::mpsc;
        use std::time::Duration;
        let (release, gate) = mpsc::channel();
        reader
            .ready_stream()
            .unwrap()
            .add_callback(Box::new(move || {
                // Never panic or call CUDA from a stream callback.
                let _ = gate.recv_timeout(Duration::from_secs(10));
            }))
            .unwrap();
        release
    }

    fn forced_blocking() -> bool {
        std::env::var("CUDA_LAUNCH_BLOCKING").is_ok_and(|value| value == "1")
    }

    #[test]
    #[ignore] // requires GPU
    fn routing_observes_cosine_on_another_stream() {
        use crate::routing::{RoutingScoreKind, RoutingTopKRequest};
        if forced_blocking() {
            return;
        }
        let writer = GpuAccelerator::require_gpu().unwrap();
        let reader = GpuAccelerator::require_gpu().unwrap();
        let queries = GpuBuffer::from_slice(&[0.0, 1.0]).unwrap();
        let keys = GpuBuffer::from_slice(&[1.0, 0.0, 0.0, 1.0]).unwrap();
        let mut scores = GpuBuffer::from_slice(&[1.0, 0.0]).unwrap();
        let mut indices = GpuBuffer::alloc(1).unwrap();
        let release = gate_stream(&writer);
        writer
            .cosine_similarity_batched_async(
                crate::CosineBatch {
                    queries: &queries,
                    keys: &keys,
                    n_queries: 1,
                    n_keys: 2,
                    dim: 2,
                },
                &mut scores,
            )
            .unwrap();
        reader
            .routing_top_k_async(RoutingTopKRequest {
                scores: &scores,
                top_k_indices: &mut indices,
                n_nodes: 1,
                n_routes: 2,
                top_k: 1,
                score_kind: RoutingScoreKind::Logits,
            })
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        release.send(()).unwrap();
        reader.synchronize().unwrap();
        writer.synchronize().unwrap();
        assert_eq!(indices.to_vec().unwrap(), [1]);
    }

    #[test]
    #[ignore] // requires GPU
    fn poisson_observes_reset_on_another_stream() {
        if forced_blocking() {
            return;
        }
        let writer = GpuAccelerator::require_gpu().unwrap();
        let reader = GpuAccelerator::require_gpu().unwrap();
        let mut stimuli = GpuBuffer::from_slice(&[1.0f32; 32]).unwrap();
        let mut spikes = GpuBuffer::alloc(32).unwrap();
        let release = gate_stream(&writer);
        writer.reset_membrane_async(&mut stimuli, 0.0).unwrap();
        reader
            .poisson_encode_async(&stimuli, &mut spikes, 42)
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        release.send(()).unwrap();
        reader.synchronize().unwrap();
        writer.synchronize().unwrap();
        assert_eq!(spikes.to_vec().unwrap(), [0; 32]);
    }

    #[test]
    #[ignore] // requires GPU
    fn score_read_precedes_cross_stream_flip() {
        use cust::event::{Event, EventFlags, EventStatus};
        if forced_blocking() {
            return;
        }
        use std::time::Duration;

        let reader = GpuAccelerator::require_gpu().unwrap();
        let writer = GpuAccelerator::require_gpu().unwrap();
        let mut scores = GpuBuffer::from_slice(&[1i32]).unwrap();
        let mut solved = GpuBuffer::from_slice(&[2u8]).unwrap();
        let mut assignment = GpuBuffer::from_slice(&[0u8]).unwrap();
        let clauses = GpuBuffer::from_slice(&[0i32]).unwrap();
        let done = Event::new(EventFlags::DISABLE_TIMING).unwrap();
        let release = gate_stream(&reader);
        reader
            .satsolver_check_solution_async(&scores, &mut solved, 1)
            .unwrap();
        writer
            .satsolver_step_async(&mut assignment, &mut scores, &clauses, 1, 1, 1, 1, 42)
            .unwrap();
        done.record(writer.ready_stream().unwrap()).unwrap();
        // Give an incorrectly independent writer time to finish.
        std::thread::sleep(Duration::from_millis(50));
        let status = done.query().unwrap();
        release.send(()).unwrap();
        writer.synchronize().unwrap();
        reader.synchronize().unwrap();
        assert_eq!(status, EventStatus::NotReady);
        assert_eq!(solved.to_vec().unwrap(), [0]);
        assert_eq!(scores.to_vec().unwrap(), [0]);
        assert_eq!(assignment.to_vec().unwrap(), [1]);
    }

    #[test]
    #[ignore] // requires GPU
    fn extraction_observes_a_forced_flip_on_another_stream() {
        if forced_blocking() {
            return;
        }
        let writer = GpuAccelerator::require_gpu().unwrap();
        let reader = GpuAccelerator::require_gpu().unwrap();
        let mut scores = GpuBuffer::from_slice(&[1i32]).unwrap();
        let mut assignment = GpuBuffer::from_slice(&[0u8]).unwrap();
        let clauses = GpuBuffer::from_slice(&[0i32]).unwrap();
        let walker = GpuBuffer::from_slice(&[0i32]).unwrap();
        let mut extracted = GpuBuffer::alloc(1).unwrap();
        let release = gate_stream(&writer);
        writer
            .satsolver_step_async(&mut assignment, &mut scores, &clauses, 1, 1, 1, 1, 7)
            .unwrap();
        reader
            .satsolver_extract_async(&assignment, &walker, &mut extracted, 1, 1)
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        release.send(()).unwrap();
        reader.synchronize().unwrap();
        writer.synchronize().unwrap();
        assert_eq!(extracted.to_vec().unwrap(), [1]);
    }

    #[test]
    #[ignore] // requires GPU
    fn reduction_observes_a_forced_flip_on_another_stream() {
        if forced_blocking() {
            return;
        }
        let writer = GpuAccelerator::require_gpu().unwrap();
        let reader = GpuAccelerator::require_gpu().unwrap();
        let mut scores = GpuBuffer::from_slice(&[1i32]).unwrap();
        let mut assignment = GpuBuffer::from_slice(&[0u8]).unwrap();
        let clauses = GpuBuffer::from_slice(&[0i32]).unwrap();
        let mut walker = GpuBuffer::from_slice(&[0i32]).unwrap();
        let mut flags = GpuBuffer::alloc(1).unwrap();
        let mut best = GpuBuffer::alloc(1).unwrap();
        // Allocate reduction scratch before gating a stream. The first
        // allocation synchronizes the reader and would wait on the gate.
        reader
            .satsolver_aux_reduce_best(
                &assignment,
                &mut flags,
                &scores,
                &mut best,
                &mut walker,
                &clauses,
                1,
                1,
                1,
                1,
            )
            .unwrap();
        assert_eq!(best.to_vec().unwrap(), [1]);
        let release = gate_stream(&writer);
        writer
            .satsolver_step_async(&mut assignment, &mut scores, &clauses, 1, 1, 1, 1, 7)
            .unwrap();
        reader
            .satsolver_aux_reduce_best_async(
                &assignment,
                &mut flags,
                &scores,
                &mut best,
                &mut walker,
                &clauses,
                1,
                1,
                1,
                1,
            )
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        release.send(()).unwrap();
        reader.synchronize().unwrap();
        writer.synchronize().unwrap();
        assert_eq!(flags.to_vec().unwrap(), [1]);
        assert_eq!(best.to_vec().unwrap(), [0]);
    }

    #[test]
    #[ignore] // requires GPU
    fn lif_updates_observe_prior_ticks_across_streams() {
        if forced_blocking() {
            return;
        }
        let first = GpuAccelerator::require_gpu().unwrap();
        let second = GpuAccelerator::require_gpu().unwrap();
        let mut membrane = GpuBuffer::from_slice(&[0.0f32]).unwrap();
        let mut refractory = GpuBuffer::from_slice(&[0u32]).unwrap();
        let mut spikes_out = GpuBuffer::alloc(1).unwrap();
        let high = GpuBuffer::from_slice(&[2.0f32]).unwrap();
        let low = GpuBuffer::from_slice(&[0.0f32]).unwrap();
        let release = gate_stream(&first);
        for (acc, input) in [(&first, &high), (&second, &low)] {
            acc.lif_step_async(
                LifState {
                    membrane: &mut membrane,
                    refractory: &mut refractory,
                    spikes_out: &mut spikes_out,
                },
                input,
            )
            .unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        release.send(()).unwrap();
        second.synchronize().unwrap();
        first.synchronize().unwrap();
        assert_eq!(refractory.to_vec().unwrap(), [1]);
        assert_eq!(spikes_out.to_vec().unwrap(), [0]);
    }

    #[test]
    #[ignore] // requires GPU
    fn empty_launches_reject_retained_context_without_modules() {
        let mut acc = GpuAccelerator::require_gpu().unwrap();
        drop(acc.modules.take());
        let reason = FallbackReason::KernelSpecializationUnavailable;
        acc.capabilities.fallback = Some(FallbackRecord::cpu(reason, "missing modules"));
        let mut output = GpuBuffer::from_slice(&[7.0f32]).unwrap();
        let error = acc.zero_output_prefix(&mut output, 1).unwrap_err();
        assert_eq!(error.fallback_reason(), Some(reason));
        assert_eq!(output.to_vec().unwrap(), [7.0]);
        let input = GpuBuffer::from_slice(&[]).unwrap();
        let mut membrane = GpuBuffer::alloc(0).unwrap();
        let mut refractory = GpuBuffer::alloc(0).unwrap();
        let mut spikes_out = GpuBuffer::alloc(0).unwrap();
        let state = LifState {
            membrane: &mut membrane,
            refractory: &mut refractory,
            spikes_out: &mut spikes_out,
        };
        let error = acc.lif_step_async(state, &input).unwrap_err();
        assert_eq!(error.fallback_reason(), Some(reason));
        let error = acc
            .lif_step_weighted(
                LifState {
                    membrane: &mut membrane,
                    refractory: &mut refractory,
                    spikes_out: &mut spikes_out,
                },
                WeightedInput {
                    weights: &input,
                    input_spikes: &input,
                },
            )
            .unwrap_err();
        assert_eq!(error.fallback_reason(), Some(reason));
        let scores = GpuBuffer::alloc(0).unwrap();
        let mut solved = GpuBuffer::alloc(0).unwrap();
        let error = acc
            .satsolver_check_solution(&scores, &mut solved, 0)
            .unwrap_err();
        assert_eq!(error.fallback_reason(), Some(reason));
    }

    fn fallback_accelerator(reason: FallbackReason, detail: &str) -> GpuAccelerator {
        let report = capability_report_for_failure(
            CapabilityFacts {
                cuda_built: true,
                runtime_available: false,
                device_available: false,
                compute_capability: None,
                kernels: KernelAvailability::compiled_unverified(),
            },
            reason,
            detail,
        );
        GpuAccelerator::cpu_fallback(report)
    }

    #[test]
    #[ignore] // requires GPU buffers on a separate ready accelerator
    fn short_per_neuron_inputs_preserves_cpu_fallback() {
        let reason = FallbackReason::DriverRuntimeFailure;
        let acc = fallback_accelerator(reason, "no device");
        let _owner = GpuAccelerator::require_gpu().unwrap();
        let short = GpuBuffer::from_slice(&[0.5f32]).unwrap();
        let full = GpuBuffer::from_slice(&[1.0f32; 2]).unwrap();
        let mut membrane = GpuBuffer::alloc(2).unwrap();
        let mut refractory = GpuBuffer::alloc(2).unwrap();
        let mut spikes_out = GpuBuffer::alloc(2).unwrap();
        let result = acc.lif_step_weighted_per_neuron_async(
            LifState {
                membrane: &mut membrane,
                refractory: &mut refractory,
                spikes_out: &mut spikes_out,
            },
            WeightedInput {
                weights: &full,
                input_spikes: &short,
            },
            crate::PerNeuronDynamics {
                decay: &short,
                threshold: &full,
                reset: 0.0,
                refractory_ticks: 0,
            },
        );
        assert_eq!(result.unwrap_err().fallback_reason(), Some(reason));
    }

    #[test]
    fn invalid_walksat_shapes_preserve_cpu_fallback() {
        let reason = FallbackReason::DriverRuntimeFailure;
        let acc = fallback_accelerator(reason, "no device");
        let mut assignment = GpuBuffer::alloc(0).unwrap();
        let mut scores = GpuBuffer::alloc(0).unwrap();
        let clauses = GpuBuffer::alloc(0).unwrap();
        for result in [
            acc.satsolver_init_async(&mut assignment, &mut scores, &clauses, 1, 1, 1, 1, 7),
            acc.satsolver_step_async(&mut assignment, &mut scores, &clauses, 1, 1, 1, 1, 8),
            acc.satsolver_check_solution_async(&scores, &mut assignment, 1),
        ] {
            assert_eq!(result.unwrap_err().fallback_reason(), Some(reason));
        }
    }

    #[test]
    fn invalid_cosine_shapes_preserve_cpu_fallback() {
        let reason = FallbackReason::DriverRuntimeFailure;
        let detail = "no device for fallback probe";
        let acc = fallback_accelerator(reason, detail);
        let empty = GpuBuffer::alloc(0).unwrap();
        let mut scores = GpuBuffer::alloc(0).unwrap();
        let mut indices = GpuBuffer::alloc(0).unwrap();
        let batch = crate::CosineBatch {
            queries: &empty,
            keys: &empty,
            n_queries: 1,
            n_keys: 1,
            dim: 1,
        };
        let selection = crate::TopKSelection {
            indices: &mut indices,
            count: 1,
        };
        for result in [
            acc.cosine_similarity_batched_async(batch, &mut scores),
            acc.cosine_similarity_top_k_async(batch, &mut scores, selection),
        ] {
            assert_eq!(result.unwrap_err().fallback_reason(), Some(reason));
        }
    }

    #[test]
    fn empty_weighted_lif_preserves_cpu_fallback_error() {
        let reason = FallbackReason::DriverRuntimeFailure;
        let detail = "no device for fallback probe";
        let acc = fallback_accelerator(reason, detail);
        // Empty allocations in cust do not require a CUDA context.
        let no_weights = GpuBuffer::<f32>::alloc(0).unwrap();
        let no_inputs = GpuBuffer::<f32>::alloc(0).unwrap();
        let mut membrane = GpuBuffer::<f32>::alloc(0).unwrap();
        let mut refractory = GpuBuffer::<u32>::alloc(0).unwrap();
        let mut spikes_out = GpuBuffer::<u32>::alloc(0).unwrap();
        let error = acc
            .lif_step_weighted_async(
                LifState {
                    membrane: &mut membrane,
                    refractory: &mut refractory,
                    spikes_out: &mut spikes_out,
                },
                WeightedInput {
                    weights: &no_weights,
                    input_spikes: &no_inputs,
                },
            )
            .unwrap_err();
        let sync_error = acc
            .lif_step_weighted(
                LifState {
                    membrane: &mut membrane,
                    refractory: &mut refractory,
                    spikes_out: &mut spikes_out,
                },
                WeightedInput {
                    weights: &no_weights,
                    input_spikes: &no_inputs,
                },
            )
            .unwrap_err();
        // Both public entry points must return the recorded fallback, even
        // when the synchronous wrapper also attempts to synchronize.
        for error in [error, sync_error] {
            match error {
                GpuError::Unavailable {
                    reason: actual,
                    detail: actual_detail,
                } => {
                    assert_eq!(actual, reason);
                    assert_eq!(actual_detail, detail);
                }
                other => panic!("expected the recorded fallback, got {other:?}"),
            }
        }
    }

    #[test]
    #[ignore] // requires an sm_120 GPU and compatible driver
    fn weighted_lif_public_wrapper_checks_dynamic_shared_memory_boundary() {
        let acc = GpuAccelerator::require_gpu().unwrap();
        let limit = GpuAccelerator::shared_memory_opt_in_limit().unwrap() as usize;
        let f32_bytes = std::mem::size_of::<f32>();
        let opt_in_inputs = (48 * 1024) / f32_bytes + 1;
        assert!(opt_in_inputs * f32_bytes <= limit);

        let mut membrane = GpuBuffer::from_slice(&[0.0f32]).unwrap();
        let mut weights_host = vec![0.0f32; opt_in_inputs];
        weights_host[opt_in_inputs - 1] = 0.25;
        let weights = GpuBuffer::from_slice(&weights_host).unwrap();
        let input = GpuBuffer::from_slice(&vec![1.0f32; opt_in_inputs]).unwrap();
        let mut refractory = GpuBuffer::<u32>::alloc(1).unwrap();
        let mut spikes = GpuBuffer::<u32>::alloc(1).unwrap();
        acc.lif_step_weighted(
            LifState {
                membrane: &mut membrane,
                refractory: &mut refractory,
                spikes_out: &mut spikes,
            },
            WeightedInput {
                weights: &weights,
                input_spikes: &input,
            },
        )
        .unwrap();
        assert_eq!(membrane.to_vec().unwrap(), [0.25]);

        let oversized = GpuBuffer::<f32>::alloc(limit / f32_bytes + 1).unwrap();
        let error = acc
            .lif_step_weighted_async(
                LifState {
                    membrane: &mut membrane,
                    refractory: &mut refractory,
                    spikes_out: &mut spikes,
                },
                WeightedInput {
                    weights: &oversized,
                    input_spikes: &oversized,
                },
            )
            .unwrap_err();
        assert!(
            matches!(error, GpuError::InvalidInput(message) if message.contains("exceeds device opt-in limit"))
        );
        assert_eq!(membrane.to_vec().unwrap(), [0.25]);
    }

    /// An empty Poisson request on a CPU-fallback accelerator stays
    /// fail-closed on both entry points (GH #48): the async no-op requires
    /// readiness, and the sync wrapper propagates the same `Unavailable`
    /// instead of succeeding-then-failing at `synchronize`.
    #[test]
    #[ignore] // requires GPU + driver ≥ 570
    fn empty_poisson_on_cpu_fallback_fails_closed_on_both_paths() {
        let _gpu = GpuAccelerator::require_gpu().expect("GPU required for buffer setup");
        let facts = CapabilityFacts {
            cuda_built: true,
            runtime_available: false,
            device_available: false,
            compute_capability: None,
            kernels: KernelAvailability::compiled_unverified(),
        };
        let report = capability_report_for_failure(
            facts,
            FallbackReason::DriverRuntimeFailure,
            "no device for fallback probe",
        );
        let acc = GpuAccelerator::cpu_fallback(report);
        assert!(!acc.is_ready());

        let stim = GpuBuffer::<f32>::alloc(0).unwrap();
        let mut spikes = GpuBuffer::<u32>::alloc(0).unwrap();
        match acc.poisson_encode_async(&stim, &mut spikes, 7).unwrap_err() {
            GpuError::Unavailable { .. } => {}
            other => panic!("expected Unavailable, got {other}"),
        }
        match acc.poisson_encode(&stim, &mut spikes, 7).unwrap_err() {
            GpuError::Unavailable { .. } => {}
            other => panic!("expected Unavailable, got {other}"),
        }
    }
}
