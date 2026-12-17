use crate::gpu::accelerator::GpuAccelerator;
use crate::gpu::error::GpuResult;
use crate::routing::{
    ROUTING_BLOCK_SIZE, RoutingShape, RoutingSoftmaxRequest, validate_softmax_buffers,
};
use cust::launch;

impl GpuAccelerator {
    /// For logits, row-normalize scores into `probabilities`; for probabilities,
    /// sanitize non-finite and negative values without renormalizing.
    pub fn routing_softmax(&self, request: RoutingSoftmaxRequest<'_>) -> GpuResult<()> {
        self.finish_launch(self.routing_softmax_async(request))
    }

    /// Enqueue [`Self::routing_softmax`]; synchronize before using the buffers.
    pub fn routing_softmax_async(&self, request: RoutingSoftmaxRequest<'_>) -> GpuResult<()> {
        let RoutingSoftmaxRequest {
            scores,
            probabilities,
            n_nodes,
            n_routes,
            score_kind,
        } = request;
        let shape = RoutingShape::new(n_nodes, n_routes)?;
        let (nodes, routes, elements) = validate_softmax_buffers(scores, probabilities, shape)?;
        let (func, stream) = self.routing_launch_parts("routing_softmax")?;
        if elements == 0 {
            return Ok(());
        }
        let grid = Self::routing_grid(n_nodes);
        let access = self.prepare_launch(1, [scores.usage(), probabilities.usage()])?;
        // SAFETY: the entry is `(const float*, float*, int, int, int)`. Both
        // buffers hold at least n_nodes * n_routes elements, the kernel guards
        // tid >= n_nodes, and the buffers outlive the stream work per the
        // synchronize contract.
        let result = unsafe {
            launch!(func<<<grid, ROUTING_BLOCK_SIZE as u32, 0, stream>>>(
                scores.as_device_ptr(),
                probabilities.as_device_ptr(),
                nodes,
                routes,
                score_kind.as_kernel_arg(),
            ))
        }
        .map_err(|e| Self::launch_error("routing_softmax", e));
        result.and(access.record())
    }
}
