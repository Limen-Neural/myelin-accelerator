// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

// ════════════════════════════════════════════════════════════════════
//  gpu/memory.rs — GPU device buffer wrapper
// ════════════════════════════════════════════════════════════════════

use crate::gpu::error::{GpuError, GpuResult};
use cust::context::ContextHandle;
use cust::context::legacy::CurrentContext;
use cust::memory::{CopyDestination, DeviceBuffer};
use cust::stream::Stream;
use cust::sys;
use std::sync::{Mutex, MutexGuard};

fn driver_result(result: sys::CUresult, operation: &str) -> GpuResult<()> {
    if result == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(GpuError::CudaError(format!("{operation}: {result:?}")))
    }
}

// cust's wait_event consumes its event even on failure. Keep ownership until
// the replacement is recorded so a failed handoff can be retried.
struct Event(usize);

impl Event {
    fn new() -> GpuResult<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the output is a live local. This owner destroys the handle once.
        let result = unsafe {
            sys::cuEventCreate(
                &mut raw,
                sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
            )
        };
        driver_result(result, "create access event")?;
        Ok(Self(raw as usize))
    }

    fn record(&self, stream: &Stream) -> GpuResult<()> {
        // SAFETY: the stream and event are live and the buffer lock serializes recording.
        driver_result(
            unsafe { sys::cuEventRecord(self.0 as sys::CUevent, stream.as_inner()) },
            "record access",
        )
    }

    fn wait(&self, stream: &Stream) -> GpuResult<()> {
        // SAFETY: both handles are live. CUDA snapshots the record at enqueue.
        driver_result(
            unsafe { sys::cuStreamWaitEvent(stream.as_inner(), self.0 as sys::CUevent, 0) },
            "enqueue wait",
        )
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: unique owner. CUDA defers reclamation until pending work completes.
        unsafe {
            sys::cuEventDestroy_v2(self.0 as sys::CUevent);
        }
    }
}

#[derive(Default)]
enum Access {
    #[default]
    Idle,
    Recorded(usize, Event),
    Failed,
}

// Hold the lock until the launch has recorded its completion, including
// shared score reads. This also orders concurrent readers on separate streams.
pub(crate) struct StreamAccess<'a> {
    state: MutexGuard<'a, Access>,
    stream: &'a Stream,
}

impl StreamAccess<'_> {
    pub(crate) fn record(mut self) -> GpuResult<()> {
        let Access::Recorded(_, event) = &*self.state else {
            unreachable!("access must have an event")
        };
        if let Err(error) = event.record(self.stream) {
            *self.state = Access::Failed;
            self.stream
                .synchronize()
                .map_err(|e| GpuError::CudaError(format!("drain stream: {e:?}")))?;
            *self.state = Access::Idle;
            return Err(GpuError::CudaError(format!("record access: {error:?}")));
        }
        Ok(())
    }
}

pub(crate) struct BufferUse<'a> {
    pub(crate) context: Option<usize>,
    access: &'a Mutex<Access>,
}

fn host_access(access: &Mutex<Access>) -> GpuResult<MutexGuard<'_, Access>> {
    let guard = access
        .lock()
        .map_err(|_| GpuError::CudaError("buffer access lock poisoned".into()))?;
    match &*guard {
        Access::Idle => {}
        Access::Failed => return Err(GpuError::CudaError("buffer dependency unavailable".into())),
        Access::Recorded(_, event) => {
            // SAFETY: the lock keeps the event live and stable until the copy finishes.
            driver_result(
                unsafe { sys::cuEventSynchronize(event.0 as sys::CUevent) },
                "wait for host access",
            )?;
        }
    }
    Ok(guard)
}

impl Access {
    fn prepare<'a>(access: &'a Mutex<Access>, stream: &'a Stream) -> GpuResult<StreamAccess<'a>> {
        let mut state = access
            .lock()
            .map_err(|_| GpuError::CudaError("buffer access lock poisoned".into()))?;
        let id = stream.as_inner() as usize;
        if !matches!(&*state, Access::Recorded(previous, _) if *previous == id) {
            let event = Event::new()?;
            match &*state {
                Access::Idle => {}
                Access::Failed => {
                    return Err(GpuError::CudaError("buffer dependency unavailable".into()));
                }
                Access::Recorded(_, previous) => {
                    previous.wait(stream)?;
                    event.record(stream)?;
                }
            }
            *state = Access::Recorded(id, event);
        }
        Ok(StreamAccess { state, stream })
    }
}

pub(crate) struct LaunchAccess<'a>(Vec<StreamAccess<'a>>);

impl<'a> LaunchAccess<'a> {
    pub(crate) fn empty() -> Self {
        Self(Vec::new())
    }

    pub(crate) fn prepare(stream: &'a Stream, mut buffers: Vec<BufferUse<'a>>) -> GpuResult<Self> {
        // Two shared inputs can alias or appear in reverse order on another thread.
        buffers.sort_unstable_by_key(|buffer| std::ptr::from_ref(buffer.access));
        buffers.dedup_by_key(|buffer| std::ptr::from_ref(buffer.access));
        buffers
            .into_iter()
            .map(|buffer| Access::prepare(buffer.access, stream))
            .collect::<GpuResult<_>>()
            .map(Self)
    }

    pub(crate) fn record(self) -> GpuResult<()> {
        // Try every event even after an error. Never leave a write untracked.
        let mut result = Ok(());
        for access in self.0 {
            result = result.and(access.record());
        }
        result
    }

    pub(crate) fn finish(
        self,
        launch: cust::error::CudaResult<()>,
        report: impl FnOnce(cust::error::CudaError) -> GpuError,
    ) -> GpuResult<()> {
        let completion = self.record();
        // Consumer callbacks run only after all buffer locks have been released.
        launch.map_err(report).and(completion)
    }
}

struct PrimaryOwner {
    device: sys::CUdevice,
    handle: usize,
}

impl Drop for PrimaryOwner {
    fn drop(&mut self) {
        // SAFETY: exactly one release for the successful retain below.
        unsafe {
            sys::cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}

enum AllocationContext {
    Primary(PrimaryOwner),
    Foreign(usize),
}

impl AllocationContext {
    fn retain_current() -> GpuResult<Self> {
        let error = |e| GpuError::CudaError(format!("allocation context: {e:?}"));
        let current = CurrentContext::get_current().map_err(error)?;
        let device = cust::context::CurrentContext::get_device().map_err(error)?;
        // A live context with an inactive primary must be legacy. Do not
        // activate a second context (forbidden in exclusive-process mode).
        let mut flags = 0;
        let mut active = 0;
        // SAFETY: device belongs to the current context. Both output pointers
        // refer to distinct live locals of the driver-specified types.
        let result = unsafe {
            cust::sys::cuDevicePrimaryCtxGetState(device.as_raw(), &mut flags, &mut active)
        };
        if result != cust::sys::CUresult::CUDA_SUCCESS {
            return Err(GpuError::CudaError(format!(
                "primary context state: {result:?}"
            )));
        }
        if active == 0 {
            // A reset primary can still be bound. Query a resource that
            // requires a live context before treating the binding as legacy.
            use cust::context::legacy::ResourceLimit;
            match CurrentContext::get_resource_limit(ResourceLimit::StackSize) {
                Ok(_) => return Ok(Self::Foreign(current.get_inner() as usize)),
                Err(cust::error::CudaError::ContextIsDestroyed) => {}
                Err(e) => return Err(error(e)),
            }
        }
        // Retain without rebinding the calling thread, including on errors.
        let mut handle = std::ptr::null_mut();
        // SAFETY: device was queried above and handle is writable for the call.
        let result = unsafe { sys::cuDevicePrimaryCtxRetain(&mut handle, device.as_raw()) };
        driver_result(result, "retain primary context")?;
        let primary = PrimaryOwner {
            device: device.as_raw(),
            handle: handle as usize,
        };
        if handle == current.get_inner() {
            Ok(Self::Primary(primary))
        } else {
            Ok(Self::Foreign(current.get_inner() as usize))
        }
    }
}

/// Owned device buffer of type `T`. Nonempty primary-context allocations
/// retain their context until the allocation and dependency events are freed.
/// Legacy contexts remain caller-owned and are rejected by tracked launches.
pub struct GpuBuffer<T: cust::memory::DeviceCopy> {
    inner: DeviceBuffer<T>,
    access: Mutex<Access>,
    len: usize,
    // Drop after both the device allocation and any recorded event.
    allocation_context: Option<AllocationContext>,
}

impl<T: cust::memory::DeviceCopy + Default + Clone> GpuBuffer<T> {
    /// Allocate a device buffer of `len` elements, initialised to `T::default()`.
    ///
    /// The buffer is readable immediately: [`Self::to_vec`] after `alloc`
    /// returns `len` copies of `T::default()` without requiring a prior
    /// [`Self::upload`], kernel launch, or memset. This matches the CPU-stub
    /// contract (`vec![T::default(); len]`).
    ///
    /// `alloc(0)` succeeds and yields an empty, readable buffer.
    ///
    /// # Initialisation cost
    ///
    /// Initialisation is performed by staging a `Vec<T>` of `len` default
    /// elements on the host and uploading it via [`DeviceBuffer::from_slice`]
    /// (host-to-device copy). This costs `len * size_of::<T>()` bytes of
    /// transient host memory plus one H2D transfer per `alloc`. The staging
    /// `Vec` is reserved fallibly so that an oversized request surfaces as
    /// [`GpuError::MemoryError`] instead of aborting the process, and the
    /// element-count arithmetic is checked against `isize::MAX` bytes (the
    /// allocation ceiling) before reserving.
    pub fn alloc(len: usize) -> GpuResult<Self> {
        // Check size arithmetic before any staging allocation, using the same
        // helper as the CPU stub so the overflow contract cannot drift
        // (GH #48). `DeviceCopy` implies `Sized`, so `size_of::<T>()` is the
        // exact per-element byte cost; the Rust allocator rejects any single
        // allocation exceeding `isize::MAX` bytes, so reject earlier with a
        // categorised error.
        crate::error::checked_alloc_bytes::<T>(len)?;

        // Fallible host reservation: an OOM here becomes a categorised error
        // rather than an allocation abort.
        let mut host: Vec<T> = Vec::new();
        host.try_reserve_exact(len).map_err(|e| {
            GpuError::MemoryError(format!("alloc({len}): host staging reserve failed: {e:?}"))
        })?;
        host.resize(len, T::default());

        Self::from_slice(&host)
    }

    /// Allocate a device buffer and upload `data` into it.
    ///
    /// The resulting buffer has `data.len()` elements holding exactly the
    /// uploaded values. `from_slice(&[])` succeeds and yields an empty buffer.
    pub fn from_slice(data: &[T]) -> GpuResult<Self> {
        let allocation_context = if std::mem::size_of_val(data) == 0 {
            None
        } else {
            Some(AllocationContext::retain_current()?)
        };
        let inner = DeviceBuffer::from_slice(data)
            .map_err(|e| GpuError::MemoryError(format!("from_slice: {e:?}")))?;
        Ok(Self {
            inner,
            allocation_context,
            access: Mutex::default(),
            len: data.len(),
        })
    }

    pub(crate) fn usage_if(&self, used: bool) -> Option<BufferUse<'_>> {
        if used { self.usage() } else { None }
    }

    pub(crate) fn usage(&self) -> Option<BufferUse<'_>> {
        self.allocation_context.as_ref().map(|context| BufferUse {
            context: match context {
                AllocationContext::Primary(owner) => Some(owner.handle),
                AllocationContext::Foreign(_) => None,
            },
            access: &self.access,
        })
    }

    /// Download device data into a freshly-allocated `Vec<T>`.
    pub fn to_vec(&self) -> GpuResult<Vec<T>> {
        let mut host = vec![T::default(); self.len];
        let _guard = host_access(&self.access)?;
        self.inner
            .copy_to(&mut host)
            .map_err(|e| GpuError::MemoryError(format!("copy_to: {e:?}")))?;
        Ok(host)
    }

    /// Upload from a host slice, replacing the buffer's contents.
    ///
    /// `data.len()` must equal [`Self::len`]. On a length mismatch this returns
    /// [`GpuError::MemoryError`] *before* touching device memory, leaving the
    /// existing contents unchanged; the check is performed here rather than
    /// relying on the underlying `cust` copy, which panics on a length mismatch.
    /// The error payload matches the CPU stub exactly.
    ///
    /// On equal lengths the buffer contents are completely replaced. Uploading
    /// an empty slice into an empty buffer succeeds and is a no-op. Genuine
    /// device copy failures are surfaced as [`GpuError::MemoryError`].
    pub fn upload(&mut self, data: &[T]) -> GpuResult<()> {
        if data.len() != self.len {
            return Err(GpuError::MemoryError(format!(
                "upload: length mismatch, buffer has {} elements but input has {}",
                self.len,
                data.len()
            )));
        }
        let _guard = host_access(&self.access)?;
        self.inner
            .copy_from(data)
            .map_err(|e| GpuError::MemoryError(format!("upload: {e:?}")))
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw device pointer (for kernel launches via `cust`).
    pub fn as_device_ptr(&self) -> cust::memory::DevicePointer<T> {
        self.inner.as_device_ptr()
    }
}

macro_rules! impl_zero_prefix {
    ($ty:ty) => {
        impl GpuBuffer<$ty> {
            /// Zero the first `count` elements on device; leaves any tail untouched.
            ///
            /// Uses a device memset (no host-sized staging buffer), so empty-K GEMM/GEMV
            /// zero-fills stay bounded in host memory for large `M*N`.
            /// This is a synchronous default-stream operation. Do not mix it with
            /// pending `GpuAccelerator::*_async` launches on the same buffer; synchronize
            /// the accelerator first.
            pub fn zero_prefix(&mut self, count: usize) -> GpuResult<()> {
                if count > self.len {
                    return Err(GpuError::MemoryError(format!(
                        "zero_prefix: count {count} > device len {}",
                        self.len
                    )));
                }
                if count == 0 {
                    return Ok(());
                }
                let _guard = host_access(&self.access)?;
                let mut prefix = self.inner.index(0..count);
                prefix
                    .set_zero()
                    .map_err(|e| GpuError::MemoryError(format!("zero_prefix: {e:?}")))
            }
        }
    };
}

impl_zero_prefix!(f32);
impl_zero_prefix!(u32);

fn ensure_not_capturing(stream: &Stream) -> GpuResult<()> {
    use sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let mut status = CU_STREAM_CAPTURE_STATUS_NONE;
    // SAFETY: the stream is live and the driver fills the local status.
    driver_result(
        unsafe { sys::cuStreamIsCapturing(stream.as_inner(), &mut status) },
        "stream capture status",
    )?;
    if status != CU_STREAM_CAPTURE_STATUS_NONE {
        return Err(GpuError::invalid_input(
            "zero_prefix_on: stream capture is unsupported",
        ));
    }
    Ok(())
}

impl GpuBuffer<f32> {
    /// Enqueue a prefix zero-fill on `stream`, leaving any tail untouched.
    /// A nonempty fill requires the stream and allocation to belong to the
    /// current context. Context mismatches and active graph capture are
    /// rejected before submitting dependencies or writes.
    ///
    /// # Safety
    ///
    /// The caller must keep this buffer and `stream` alive until the memset
    /// completes. Later work on the same stream is ordered after the memset;
    /// host access and work on other streams require synchronization or an
    /// explicit cross-stream dependency first.
    pub unsafe fn zero_prefix_on(&mut self, count: usize, stream: &Stream) -> GpuResult<()> {
        if count > self.len {
            return Err(GpuError::MemoryError(format!(
                "zero_prefix_on: count {count} > device len {}",
                self.len
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let mut owner = std::ptr::null_mut();
        // SAFETY: the stream is live and owner is a writable local handle.
        driver_result(
            unsafe { sys::cuStreamGetCtx(stream.as_inner(), &mut owner) },
            "get stream context",
        )?;
        let current = CurrentContext::get_current()
            .map_err(|e| GpuError::CudaError(format!("current context: {e:?}")))?;
        if current.get_inner() != owner {
            return Err(GpuError::invalid_input(
                "zero_prefix_on: stream context is not current",
            ));
        }
        let allocation = match &self.allocation_context {
            Some(AllocationContext::Primary(primary)) => Some(primary.handle),
            Some(AllocationContext::Foreign(handle)) => Some(*handle),
            None => None,
        };
        if allocation != Some(owner as usize) {
            return Err(GpuError::invalid_input(
                "zero_prefix_on: allocation and stream contexts differ",
            ));
        }
        ensure_not_capturing(stream)?;
        let access = Access::prepare(&self.access, stream)?;
        let mut prefix = self.inner.index(0..count);
        // SAFETY: the caller guarantees that the buffer and stream remain live
        // and that no unordered access to the prefix occurs before completion.
        unsafe { prefix.set_zero_async(stream) }
            .map_err(|e| GpuError::MemoryError(format!("zero_prefix_on: {e:?}")))
            .and(access.record())
    }
}

#[test]
fn zero_byte_buffers_have_no_context_owner() {
    let buffer = GpuBuffer::from_slice(&[()]).unwrap();
    assert_eq!(buffer.len(), 1);
    assert!(buffer.usage().is_none());
}
