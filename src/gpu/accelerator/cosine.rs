// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{GpuAccelerator, LaunchShape};
use crate::gpu::error::{GpuError, GpuResult};
use crate::gpu::memory::GpuBuffer;
use crate::{CosineBatch, TopKSelection};
use cust::launch;

const COSINE_BATCHED_BLOCK_SIZE: u32 = 32;
// CUDA grid Y is capped at 65,535 blocks on supported devices.
const COSINE_BATCHED_QUERY_CHUNK: usize = 65_535;
const COSINE_TOP_K_BLOCK_SIZE: u32 = 256;

impl GpuAccelerator {
    /// Compute the full row-major `n_queries × n_keys` cosine-score matrix.
    ///
    /// Inputs are row-major `n_queries × dim` and `n_keys × dim` matrices.
    /// Buffers may be oversized; only the prefix described by the dimensions is
    /// used. Synchronizes before returning.
    pub fn cosine_similarity_batched(
        &self,
        batch: CosineBatch<'_>,
        out: &mut GpuBuffer<f32>,
    ) -> GpuResult<()> {
        self.cosine_similarity_batched_async(batch, out)
            .and(self.synchronize())
    }

    /// Enqueue [`Self::cosine_similarity_batched`]; synchronize before reading
    /// or reusing the buffers. If enqueueing a chunk fails, this method
    /// attempts to synchronize previously queued chunks before returning the
    /// launch error. Discard the output on error: it may be partially written.
    pub fn cosine_similarity_batched_async(
        &self,
        batch: CosineBatch<'_>,
        out: &mut GpuBuffer<f32>,
    ) -> GpuResult<()> {
        let CosineBatch {
            queries,
            keys,
            n_queries,
            n_keys,
            dim,
        } = batch;
        let Some(dims) = validate_batched_cosine(
            [queries.len(), keys.len()],
            [n_queries, n_keys, dim],
            out.len(),
        )?
        else {
            self.require_ready()?;
            return Ok(());
        };

        let access = self.prepare_launch(
            n_queries,
            [
                queries.usage_if(dim != 0),
                keys.usage_if(dim != 0),
                out.usage(),
            ],
        )?;
        let func = self.kernels()?.get_function("cosine_similarity_batched")?;
        let stream = self.ready_stream()?;

        for query_start in (0..n_queries).step_by(COSINE_BATCHED_QUERY_CHUNK) {
            let chunk_len = (n_queries - query_start).min(COSINE_BATCHED_QUERY_CHUNK);
            // SAFETY: the validated row-major matrices cover each chunk.
            // Offsets are within the query/output allocations and each chunk
            // writes a disjoint output range. The key matrix is unchanged.
            // Launch uses one 32-thread block per pair and a legal grid Y.
            // Buffers remain alive until synchronization.
            let launch_result = unsafe {
                let chunk_queries = queries.as_device_ptr().wrapping_add(query_start * dim);
                let chunk_out = out.as_device_ptr().add(query_start * n_keys);
                launch!(func<<<(dims.n_keys_u32, chunk_len as u32, 1), COSINE_BATCHED_BLOCK_SIZE, 0, stream>>>(
                    chunk_queries,
                    keys.as_device_ptr(),
                    chunk_out,
                    chunk_len as i32,
                    dims.n_keys_i32,
                    dims.dim_i32,
                ))
            };
            if let Err(error) = launch_result {
                // A later launch can fail after an earlier one was queued.
                // Drain that work before returning when the stream is usable,
                // and preserve the original launch diagnostic.
                let _ = stream.synchronize();
                return access.finish(Err(error), |e| {
                    Self::ptx_launch_error(
                        "cosine_similarity_batched",
                        LaunchShape {
                            grid: dims.n_keys_u32,
                            grid_y: chunk_len as u32,
                            block: COSINE_BATCHED_BLOCK_SIZE,
                            shared_mem: 0,
                        },
                        None,
                        e,
                    )
                });
            }
        }
        access.record()
    }

    /// Compute cosine scores and the per-query top-k key indices.
    ///
    /// `similarities` is the full row-major `n_queries × n_keys` matrix and
    /// `top_k_indices` is row-major `n_queries × top_k`. Selection is descending
    /// score with lower-key tie breaks; at most 32 keys are selected and unused
    /// slots are `-1`. A `top_k` of zero is a no-op that requires no output
    /// storage. Synchronizes before returning.
    pub fn cosine_similarity_top_k(
        &self,
        batch: CosineBatch<'_>,
        similarities: &mut GpuBuffer<f32>,
        selection: TopKSelection<'_>,
    ) -> GpuResult<()> {
        self.cosine_similarity_top_k_async(batch, similarities, selection)
            .and(self.synchronize())
    }

    /// Enqueue [`Self::cosine_similarity_top_k`]; synchronize before reading
    /// or reusing the buffers.
    pub fn cosine_similarity_top_k_async(
        &self,
        batch: CosineBatch<'_>,
        similarities: &mut GpuBuffer<f32>,
        selection: TopKSelection<'_>,
    ) -> GpuResult<()> {
        let CosineBatch {
            queries,
            keys,
            n_queries,
            n_keys,
            dim,
        } = batch;
        let TopKSelection {
            indices: top_k_indices,
            count: top_k,
        } = selection;
        let Some((dims, top_k_i32)) = validate_top_k_cosine(
            [queries.len(), keys.len()],
            [n_queries, n_keys, dim],
            [similarities.len(), top_k_indices.len()],
            top_k,
        )?
        else {
            self.require_ready()?;
            return Ok(());
        };

        let reads_vectors = dim != 0 && n_keys != 0;
        let access = self.prepare_launch(
            n_queries,
            [
                queries.usage_if(reads_vectors),
                keys.usage_if(reads_vectors),
                similarities.usage_if(n_keys != 0),
                top_k_indices.usage(),
            ],
        )?;
        let func = self.kernels()?.get_function("cosine_similarity_top_k")?;
        let stream = self.ready_stream()?;

        // SAFETY: the CUDA entry is `(const float* queries, const float* keys,
        // float* similarities, int* top_k_indices, int n_queries, int n_keys,
        // int dim, int top_k)`. Types and ordering match. Matrix and index
        // buffer lengths cover the validated row-major outputs. Grid.x is
        // `n_queries` and the 256-thread block is within the kernel's documented
        // 32–1024 full-warp requirement. Dynamic shared memory is zero because
        // the kernel uses static shared memory only. Buffers remain alive until
        // synchronization.
        let result = unsafe {
            launch!(func<<<dims.n_queries_u32, COSINE_TOP_K_BLOCK_SIZE, 0, stream>>>(
                queries.as_device_ptr(),
                keys.as_device_ptr(),
                similarities.as_device_ptr(),
                top_k_indices.as_device_ptr(),
                dims.n_queries_i32,
                dims.n_keys_i32,
                dims.dim_i32,
                top_k_i32,
            ))
        };
        access.finish(result, |e| {
            Self::ptx_launch_error(
                "cosine_similarity_top_k",
                LaunchShape {
                    grid: dims.n_queries_u32,
                    grid_y: 1,
                    block: COSINE_TOP_K_BLOCK_SIZE,
                    shared_mem: 0,
                },
                None,
                e,
            )
        })
    }
}

struct CosineDims {
    n_queries_i32: i32,
    n_keys_i32: i32,
    dim_i32: i32,
    n_queries_u32: u32,
    n_keys_u32: u32,
}

fn validate_batched_cosine(
    inputs: [usize; 2],
    shape @ [queries, keys, _]: [usize; 3],
    output: usize,
) -> GpuResult<Option<CosineDims>> {
    let dims = validate_cosine_inputs("cosine_similarity_batched", inputs, shape)?;
    validate_similarity_output(output, queries, keys)?;
    Ok((queries != 0 && keys != 0).then_some(dims))
}

fn validate_top_k_cosine(
    inputs: [usize; 2],
    shape @ [queries, keys, _]: [usize; 3],
    [similarities, indices]: [usize; 2],
    top_k: usize,
) -> GpuResult<Option<(CosineDims, i32)>> {
    let dims = validate_cosine_inputs("cosine_similarity_top_k", inputs, shape)?;
    let count = kernel_dimension("cosine_similarity_top_k", "top_k", top_k)?;
    if queries == 0 || top_k == 0 {
        return Ok(None);
    }
    validate_similarity_output(similarities, queries, keys)?;
    let elements = matrix_elements("top_k_indices", queries, top_k)?;
    GpuAccelerator::expect_len("top_k_indices", indices, elements)?;
    Ok(Some((dims, count)))
}

fn validate_similarity_output(output: usize, queries: usize, keys: usize) -> GpuResult<()> {
    let elements = matrix_elements("similarity output", queries, keys)?;
    GpuAccelerator::expect_len("similarity output", output, elements)
}

fn validate_cosine_inputs(
    operation: &str,
    [queries_len, keys_len]: [usize; 2],
    [n_queries, n_keys, dim]: [usize; 3],
) -> GpuResult<CosineDims> {
    let n_queries_i32 = kernel_dimension(operation, "n_queries", n_queries)?;
    let n_keys_i32 = kernel_dimension(operation, "n_keys", n_keys)?;
    let dim_i32 = kernel_dimension(operation, "dim", dim)?;
    GpuAccelerator::expect_len(
        "queries",
        queries_len,
        matrix_elements("queries", n_queries, dim)?,
    )?;
    GpuAccelerator::expect_len("keys", keys_len, matrix_elements("keys", n_keys, dim)?)?;
    Ok(CosineDims {
        n_queries_i32,
        n_keys_i32,
        dim_i32,
        n_queries_u32: n_queries as u32,
        n_keys_u32: n_keys as u32,
    })
}

fn kernel_dimension(operation: &str, name: &str, value: usize) -> GpuResult<i32> {
    i32::try_from(value).map_err(|_| {
        GpuError::invalid_input(format!(
            "{operation}: {name} {value} exceeds i32::MAX kernel limit"
        ))
    })
}

fn matrix_elements(label: &str, rows: usize, columns: usize) -> GpuResult<usize> {
    rows.checked_mul(columns).ok_or_else(|| {
        GpuError::invalid_input(format!("{label}: dimensions overflow host element count"))
    })
}
