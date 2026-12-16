// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::GpuAccelerator;
use crate::gpu::error::{GpuError, GpuResult};
use crate::gpu::memory::GpuBuffer;
use cust::launch;

const SATSOLVER_BLOCK_SIZE: u32 = 256;
const SATSOLVER_SHARED_MEM_BYTES: u32 = 0;

// The two kernels share the same launch ABI and validation.
macro_rules! walksat_operation {
    ($(#[$sync_doc:meta])* $sync:ident; $(#[$async_doc:meta])* $enqueue:ident) => {
        $(#[$sync_doc])*
        #[allow(clippy::too_many_arguments)]
        pub fn $sync(
            &self,
            assignment: &mut GpuBuffer<u8>,
            scores: &mut GpuBuffer<i32>,
            clauses: &GpuBuffer<i32>,
            n_walkers: i32,
            n_vars: i32,
            n_clauses: i32,
            clause_len: i32,
            seed: u32,
        ) -> GpuResult<()> {
            self.$enqueue(assignment, scores, clauses, n_walkers, n_vars, n_clauses, clause_len, seed)
                .and(self.synchronize())
        }

        $(#[$async_doc])*
        #[allow(clippy::too_many_arguments)]
        pub fn $enqueue(
            &self,
            assignment: &mut GpuBuffer<u8>,
            scores: &mut GpuBuffer<i32>,
            clauses: &GpuBuffer<i32>,
            n_walkers: i32,
            n_vars: i32,
            n_clauses: i32,
            clause_len: i32,
            seed: u32,
        ) -> GpuResult<()> {
            let kernel = stringify!($sync);
            validate_walksat_args(
                kernel, [assignment.len(), scores.len(), clauses.len()],
                [n_walkers, n_vars, n_clauses, clause_len],
            )?;
            self.require_buffer_contexts(&[
                assignment.allocation_context(), scores.allocation_context(), clauses.allocation_context(),
            ])?;
            let func = self.kernels()?.get_function(kernel)?;
            let stream = self.ready_stream()?;
            // A zero-width assignment has no device storage and can outlive
            // this CUDA context. Never attach an event for an unused row.
            let assignment_access = (n_vars != 0)
                .then(|| assignment.prepare_access(stream)).transpose()?;
            let score_access = scores.prepare_access(stream)?;
            let grid = Self::ceil_div_u32(n_walkers as u32, SATSOLVER_BLOCK_SIZE);

            // SAFETY: both entries use the pointer and scalar types below in
            // this order. The validated buffers cover the requested matrices.
            // The grid covers every walker, and each kernel guards its tail.
            // The caller keeps the buffers alive until synchronization.
            unsafe {
                launch!(func<<<grid, SATSOLVER_BLOCK_SIZE, SATSOLVER_SHARED_MEM_BYTES, stream>>>(
                    assignment.as_device_ptr(), scores.as_device_ptr(), clauses.as_device_ptr(),
                    n_walkers, n_vars, n_clauses, clause_len, seed,
                ))
                .map_err(|e| Self::launch_error(kernel, e))?;
            }
            let score_write = score_access.record();
            if let Some(access) = assignment_access {
                access.record()?;
            }
            score_write
        }
    };
}

impl GpuAccelerator {
    walksat_operation!(
        /// Initialise WalkSAT walker assignments and their initial unsatisfied-clause counts.
        ///
        /// `assignment` is row-major `n_walkers × n_vars`, `scores` has one element
        /// per walker, and `clauses` is row-major `n_clauses × clause_len`.
        /// Encode each literal as `(zero_based_var_index << 1) | negated`, with
        /// `negated` set to 1 for a negated literal (not a signed DIMACS literal).
        /// Synchronizes before returning.
        satsolver_init;

        /// Enqueue [`Self::satsolver_init`]; synchronize before reading or reusing buffers.
        satsolver_init_async
    );

    walksat_operation!(
        /// Run one WalkSAT iteration for every walker.
        ///
        /// Dimensions and buffer layout match [`Self::satsolver_init`]. `seed` is
        /// the per-step seed; callers that need independent steps should combine it
        /// with their step counter. Synchronizes before returning.
        satsolver_step;

        /// Enqueue [`Self::satsolver_step`]; synchronize before reading or reusing buffers.
        satsolver_step_async
    );

    /// Mark walkers whose score is zero as solved.
    ///
    /// Pass the same active `n_walkers` used for init/step, independently of
    /// buffer capacity. Both buffers must have at least `n_walkers` elements.
    /// The output tail is untouched, including when `n_walkers` is zero.
    /// Synchronizes before returning.
    pub fn satsolver_check_solution(
        &self,
        scores: &GpuBuffer<i32>,
        solved: &mut GpuBuffer<u8>,
        n_walkers: i32,
    ) -> GpuResult<()> {
        self.satsolver_check_solution_async(scores, solved, n_walkers)
            .and(self.synchronize())
    }

    /// Enqueue [`Self::satsolver_check_solution`]; synchronize before reading
    /// or reusing the buffers.
    pub fn satsolver_check_solution_async(
        &self,
        scores: &GpuBuffer<i32>,
        solved: &mut GpuBuffer<u8>,
        n_walkers: i32,
    ) -> GpuResult<()> {
        self.validate_solution_buffers(scores, solved, n_walkers)?;
        if n_walkers == 0 {
            return Ok(());
        }

        let func = self.kernels()?.get_function("satsolver_check_solution")?;
        let stream = self.ready_stream()?;
        let score_access = scores.prepare_access(stream)?;
        let solved_access = solved.prepare_access(stream)?;
        let grid = Self::ceil_div_u32(n_walkers as u32, SATSOLVER_BLOCK_SIZE);

        // SAFETY: the CUDA entry is `(const i32* scores, u8* solved,
        // int n_walkers)`. Both arrays contain at least `n_walkers` elements,
        // the grid covers every walker, and the kernel guards
        // `walker >= n_walkers`. Buffers remain alive until synchronization.
        unsafe {
            launch!(func<<<grid, SATSOLVER_BLOCK_SIZE, SATSOLVER_SHARED_MEM_BYTES, stream>>>(
                scores.as_device_ptr(),
                solved.as_device_ptr(),
                n_walkers,
            ))
            .map_err(|e| Self::launch_error("satsolver_check_solution", e))?;
        }
        score_access.record().and(solved_access.record())
    }

    fn validate_solution_buffers(
        &self,
        scores: &GpuBuffer<i32>,
        solved: &GpuBuffer<u8>,
        n_walkers: i32,
    ) -> GpuResult<()> {
        if n_walkers < 0 {
            return Err(GpuError::invalid_input(format!(
                "satsolver_check_solution: n_walkers must be >= 0, got {n_walkers}"
            )));
        }
        Self::expect_len("scores", scores.len(), n_walkers as usize)?;
        Self::expect_len("solved", solved.len(), n_walkers as usize)?;
        self.require_launch_contexts(
            n_walkers as usize,
            &[scores.allocation_context(), solved.allocation_context()],
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_walksat_args(
    operation: &str,
    [assignment_len, scores_len, clauses_len]: [usize; 3],
    [n_walkers, n_vars, n_clauses, clause_len]: [i32; 4],
) -> GpuResult<()> {
    if n_walkers <= 0 {
        return Err(GpuError::invalid_input(format!(
            "{operation}: n_walkers must be > 0, got {n_walkers}"
        )));
    }
    for (name, value) in [
        ("n_vars", n_vars),
        ("n_clauses", n_clauses),
        ("clause_len", clause_len),
    ] {
        if value < 0 {
            return Err(GpuError::invalid_input(format!(
                "{operation}: {name} must be >= 0, got {value}"
            )));
        }
    }

    let walkers = n_walkers as usize;
    let vars = n_vars as usize;
    let clauses = n_clauses as usize;
    let clause_width = clause_len as usize;
    let assignment_elements = walkers.checked_mul(vars).ok_or_else(|| {
        GpuError::invalid_input(format!("{operation}: assignment dimensions overflow"))
    })?;
    let clause_elements = clauses.checked_mul(clause_width).ok_or_else(|| {
        GpuError::invalid_input(format!("{operation}: clause dimensions overflow"))
    })?;
    GpuAccelerator::expect_len("assignment", assignment_len, assignment_elements)?;
    GpuAccelerator::expect_len("scores", scores_len, walkers)?;
    GpuAccelerator::expect_len("clauses", clauses_len, clause_elements)?;
    Ok(())
}
