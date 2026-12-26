mod aligned_bytes;
mod attach;
#[cfg(any(test, feature = "bench-support"))]
mod bench;
mod builder;
mod convert_regs;
mod cpu;
pub(crate) mod module_tracking;
pub(crate) mod perf_event;
mod perf_group;
/// Launch a process suspended and attach recording before `execve`.
pub mod process;
pub use builder::{
    AttachPolicy, FinishError, PreparedRecording, ProcessScope, RecorderBuilder, RecordingMetadata,
    SamplingEvent,
};
mod jit;
mod ring_buffer;
mod sorter;
mod types;
mod unwind;

#[cfg(any(test, feature = "bench-support"))]
pub(crate) use bench::{
    bench_parse_live_perf_samples, bench_perf_ring_record_lifecycle,
    bench_replay_live_perf_ring_records, live_perf_sample_bench_fixture,
    LivePerfSampleBenchFixture,
};

use std::io;
use std::num::NonZeroU32;
use std::os::fd::RawFd;
use std::os::unix::fs::MetadataExt;
use std::time::{Duration, Instant};

use crate::state::ProcessHandle;
use crate::stats::SampleErrorStats;
use crate::unwind_stats::UnwindFallbackStats;

use perf_event_open::sample::record::mmap::Mmap;
use perf_event_open::sample::record::sample::Abi as SampleRegsAbi;
use perf_event_open::sample::record::sample::{CallChain, Sample};
use perf_event_open::sample::record::{Priv, Record};
use rustc_hash::FxHashMap;

use crate::native_module::ElfSectionCache;
use crate::spool::{FrameMode, FrameRecord, ModuleTable, PerfSpoolWriter};
#[cfg(test)]
use crate::spool::{ModuleOwner, ModuleRecord};
pub(crate) use attach::{read_process_stat, ProcStat};
use convert_regs::ConvertRegs;
#[cfg(any(test, feature = "bench-support"))]
use module_tracking::record_module;
use module_tracking::{
    executable_modules_from_maps, mmap_is_executable, read_existing_maps, record_mmap,
    register_existing_maps_snapshot, register_existing_modules,
};
use perf_event::{
    CallChainEntry, CallChainIter, CallChainRef, EventRecord, EventRef, EventSource, RingSample,
    MAX_PERF_RECORD_BYTES,
};
pub use perf_group::AttachMode;
use perf_group::{EventConsumer, PerfGroupOptions, RecoveredProcessFork, ThreadFork};
use sorter::EventSorter;
use types::{StackFrame, StackMode};
use unwind::{build_sample_stack, ProcessUnwinder, StackInput};

#[cfg(target_arch = "x86_64")]
type ConvertRegsNative = convert_regs::ConvertRegsX86_64;

#[cfg(target_arch = "aarch64")]
type ConvertRegsNative = convert_regs::ConvertRegsAarch64;

#[derive(Debug, PartialEq, Eq)]
enum LifecycleAction {
    ProcessRetire {
        pid: u32,
    },
    ProcessFork {
        pid: u32,
        parent_tid: u32,
    },
    ThreadFork {
        tid: u32,
        pid: u32,
        parent_tid: u32,
    },
    ThreadExit {
        tid: u32,
        pid: u32,
        timestamp_ns: u64,
    },
}

#[derive(Clone, Copy)]
enum DrainMode {
    Consume,
    Flush,
    Final,
}

impl DrainMode {
    fn forces_bookkeeping(self) -> bool {
        matches!(self, Self::Flush | Self::Final)
    }

    fn defers_retirement(self) -> bool {
        !matches!(self, Self::Final)
    }

    fn opens_new_perf_events(self) -> bool {
        !matches!(self, Self::Final)
    }
}

pub(super) const DEFAULT_RING_BUFFER_STACKS: u32 = 32;
const LOST_RECORD_READ_INTERVAL: Duration = Duration::from_millis(100);
const RECOVERY_SWEEP_INTERVAL: Duration = Duration::from_millis(250);

pub(super) fn normalized_ring_stacks(ring_stacks: u32) -> u32 {
    if ring_stacks == 0 {
        DEFAULT_RING_BUFFER_STACKS
    } else {
        ring_stacks
    }
}

pub(super) fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(super) fn checked_loss_sum(total: u64, lost: u64) -> io::Result<u64> {
    total
        .checked_add(lost)
        .ok_or_else(|| invalid_data("perf lost-record overflow"))
}

fn interval_due(last: &mut Option<Instant>, interval: Duration, force: bool) -> bool {
    let now = Instant::now();
    let due = force || last.is_none_or(|previous| now.duration_since(previous) >= interval);
    if due {
        *last = Some(now);
    }
    due
}

#[derive(Default)]
struct CapturePacing {
    last_lost_read: Option<Instant>,
    last_recovery_sweep: Option<Instant>,
    recovery_sweep_pending: bool,
    lost_read_pending: bool,
}

impl CapturePacing {
    // Until a ring first loses a write, the kernel counts a loss only when a
    // write finds its ring full, and a full ring holds records that the next
    // drain consumes, so paced counter reads wait for a drain that consumed
    // records. After a loss, the pending PERF_RECORD_LOST enlarges every write
    // to that ring and can keep a near-maximum sample from fitting even in the
    // empty ring unless the ring holds two maximum-size records, so once any
    // loss is counted with a smaller ring every due poll reads. Forced drains
    // always read.
    fn observe_ring_records(&mut self) {
        self.lost_read_pending = true;
    }

    fn should_read_lost_records(&mut self, mode: DrainMode) -> bool {
        if !self.lost_read_pending && !mode.forces_bookkeeping() {
            return false;
        }
        interval_due(
            &mut self.last_lost_read,
            LOST_RECORD_READ_INTERVAL,
            mode.forces_bookkeeping(),
        )
    }

    fn observe_recovery_gap(&mut self, gap_observed: bool) {
        self.recovery_sweep_pending |= gap_observed;
    }

    fn should_run_recovery_sweep(&mut self, mode: DrainMode) -> bool {
        if !self.recovery_sweep_pending {
            return false;
        }
        interval_due(
            &mut self.last_recovery_sweep,
            RECOVERY_SWEEP_INTERVAL,
            mode.forces_bookkeeping(),
        )
    }

    fn complete_recovery_sweep(&mut self) {
        self.recovery_sweep_pending = false;
    }
}

/// Valid sampling frequency.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SampleRate {
    /// Fixed samples per second.
    Hertz(NonZeroU32),
    /// Current kernel maximum from `perf_event_max_sample_rate`.
    Maximum,
}

impl SampleRate {
    /// Construct a positive fixed rate.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) when
    /// `rate` is zero.
    pub fn hz(rate: u32) -> crate::Result<Self> {
        NonZeroU32::new(rate).map(Self::Hertz).ok_or_else(|| {
            crate::Error::message(
                crate::ErrorKind::InvalidInput,
                "sample rate must be positive",
            )
        })
    }

    fn resolve(self) -> io::Result<u32> {
        match self {
            Self::Hertz(rate) => Ok(rate.get()),
            Self::Maximum => {
                let rate = crate::record::max_sample_rate()?;
                u32::try_from(rate)
                    .ok()
                    .filter(|&rate| rate != 0)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "kernel maximum sample rate {rate} is outside 1..={}",
                                u32::MAX
                            ),
                        )
                    })
            }
        }
    }
}

/// Options used when attaching a [`Recorder`] to a process.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub(crate) struct RecorderOptions {
    sample_rate: SampleRate,
    sampling_event: SamplingEvent,
    stack_size: u32,
    ring_stacks: u32,
    include_kernel: bool,
    inherit_child_processes: bool,
}

impl RecorderOptions {
    /// Construct a usable recording configuration.
    #[must_use]
    pub fn new(sample_rate: SampleRate) -> Self {
        Self {
            sample_rate,
            sampling_event: SamplingEvent::CpuCycles,
            stack_size: 32 * 1024,
            ring_stacks: DEFAULT_RING_BUFFER_STACKS,
            include_kernel: false,
            inherit_child_processes: false,
        }
    }
}

impl Default for RecorderOptions {
    fn default() -> Self {
        let rate = NonZeroU32::new(1_000).unwrap_or(NonZeroU32::MIN);
        Self::new(SampleRate::Hertz(rate))
    }
}

/// Counters collected while recording.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct RecordingSummary {
    /// Raw sample events seen by the recorder.
    pub sample_events: u64,
    /// Samples written to the spool file.
    pub samples: u64,
    /// Events reported lost by the kernel.
    pub lost_events: u64,
    /// Kernel-mode samples discarded because kernel capture was disabled.
    /// These records can arrive despite perf's `exclude_kernel` setting.
    pub excluded_kernel_samples: u64,
    /// Nonzero loss batches that made lifecycle state potentially incomplete.
    pub lifecycle_gaps: u64,
    /// Whether kernel frame capture remained enabled after attach.
    pub kernel_enabled: bool,
    /// Smallest effective per-CPU perf data-ring capacity after mmap fallback.
    pub minimum_ring_buffer_bytes: u64,
    /// Largest effective per-CPU perf data-ring capacity after mmap fallback.
    pub maximum_ring_buffer_bytes: u64,
    /// Samples skipped because the process id was missing.
    pub missing_pid_samples: u64,
    /// Samples skipped because the thread id was missing.
    pub missing_tid_samples: u64,
    /// Samples skipped because they were attributed to an idle thread.
    pub idle_tid_samples: u64,
    /// Samples skipped because the timestamp was missing.
    pub missing_timestamp_samples: u64,
    /// Samples that did not contain frames.
    pub empty_stack_samples: u64,
    /// Markers written when a stack had to be truncated.
    pub truncated_frame_markers: u64,
    /// User callchain frames ignored because user stacks are unwound from DWARF.
    pub ignored_user_callchain_frames: u64,
    /// Per-kind sample error counts.
    pub error_stats: SampleErrorStats,
    /// Successful unwind steps that used frame pointers, grouped by reason.
    pub unwind_fallbacks: UnwindFallbackStats,
}

/// Work completed by one [`Recorder::poll`] call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PollSummary {
    samples: u64,
    lost_events: u64,
    root_active: bool,
    active_processes: usize,
    pending_events: bool,
}

impl PollSummary {
    /// Whether the most recent observation found the recording root alive.
    pub fn root_active(self) -> bool {
        self.root_active
    }
    /// Number of observed active processes after this poll.
    pub fn active_processes(self) -> usize {
        self.active_processes
    }
    /// Whether capture still has queued or readable events.
    pub fn pending_events(self) -> bool {
        self.pending_events
    }
    /// Return the number of samples written during this poll.
    #[must_use]
    pub const fn samples(self) -> u64 {
        self.samples
    }

    /// Return the number of kernel-reported lost events observed during this poll.
    #[must_use]
    pub const fn lost_events(self) -> u64 {
        self.lost_events
    }
}

/// Result of adding a process to an existing recording.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum AttachOutcome {
    /// The process was attached.
    Attached,
    /// The same live process was already attached.
    AlreadyAttached,
    /// The process exited before attachment completed.
    Exited,
}

/// Records stack samples for one or more Linux processes.
///
/// Call [`finish`](Self::finish) to drain perf rings, flush sorted events, and
/// report write errors. Dropping a recorder only disables sampling on a
/// best-effort basis; queued samples may be lost and flush errors cannot be
/// reported from `Drop`.
pub struct Recorder<W: std::io::Write = crate::spool::SpoolFile> {
    perf: perf_group::PerfGroup,
    event_sorter: EventSorter<RawFd, u64, PreparedEvent>,
    writer: PerfSpoolWriter<W>,
    modules: ModuleTable,
    processes: ProcessTable,
    exact_images: Option<crate::native_module::ExactImageStore>,
    stack_scratch: Vec<StackFrame>,
    callchain_scratch: Vec<StackFrame>,
    capture_pacing: CapturePacing,
    summary: RecordingSummary,
    disable_on_drop: bool,
    metadata: RecordingMetadata,
    publisher: crate::spool::Publisher,
    publish_interval: Duration,
    last_publish: Instant,
    last_reconcile: Instant,
    disposable: bool,
    root_pid: crate::Pid,
    last_poll: PollSummary,
    failure: Option<std::sync::Arc<crate::Error>>,
}

impl<W: std::io::Write> Drop for Recorder<W> {
    fn drop(&mut self) {
        self.publisher.abort(self.failure.clone());
        if self.disable_on_drop {
            let _ = self.perf.disable();
        }
    }
}

impl<W: std::io::Write> std::fmt::Debug for Recorder<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("active_processes", &self.processes.states.len())
            .field("summary", &self.summary)
            .finish_non_exhaustive()
    }
}

struct EventContext<'a, W: std::io::Write> {
    modules: &'a mut ModuleTable,
    processes: &'a mut ProcessTable,
    writer: &'a mut PerfSpoolWriter<W>,
    summary: &'a mut RecordingSummary,
    stack_scratch: &'a mut Vec<StackFrame>,
    callchain_scratch: &'a mut Vec<StackFrame>,
    lifecycle_actions: &'a mut Vec<LifecycleAction>,
    inherit_child_processes: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProcessImageIdentity {
    device: u64,
    inode: u64,
}

#[derive(Default)]
struct ProcessState {
    // `None` while the process is not tracked.
    process: Option<ProcessHandle>,
    unwinder: Option<ProcessUnwinder>,
    image: Option<ProcessImageIdentity>,
    // Per-exec probe result. `None` means it has not been probed; `Some(false)`
    // deliberately avoids re-reading /proc for every runtime-looking mmap.
    python_perf_support: Option<bool>,
    python_runtime: bool,
    unreadable_maps_reported: bool,
    // Set once the process is known to be gone. The next drain retires it,
    // after finishing the events it produced before exiting.
    pending_retirement: Option<PendingRetirement>,
}

impl ProcessState {
    fn is_running(&mut self) -> crate::Result<bool> {
        match &mut self.process {
            Some(process) => Ok(!process.has_exited()?),
            None => Ok(false),
        }
    }
}

#[derive(Clone, Copy)]
struct PendingRetirement {
    exit_timestamp_ns: Option<u64>,
}

#[derive(Default)]
struct ForkInheritance {
    image: Option<ProcessImageIdentity>,
    python_perf_support: Option<bool>,
    python_runtime: bool,
    unwinder: ProcessUnwinder,
}

#[derive(Default)]
struct ProcessTable {
    states: FxHashMap<i32, ProcessState>,
    elf_sections: ElfSectionCache,
    pidfd_pids: Vec<i32>,
    pidfd_poll: Vec<libc::pollfd>,
    dead_pid_scratch: Vec<i32>,
    // Descendants whose maps were unreadable when found, so each is warned
    // about once. Kept apart from `states` and pruned by every descendant
    // scan, since nothing would retire a state for an untracked process.
    unreadable_descendants: FxHashMap<i32, ProcessHandle>,
}

impl ProcessTable {
    fn state_mut(&mut self, pid: i32) -> &mut ProcessState {
        self.states.entry(pid).or_default()
    }

    fn apply_module_update(&mut self, pid: i32, update: &crate::spool::ModuleUpdate) {
        let Self {
            states,
            elf_sections,
            ..
        } = self;
        states
            .entry(pid)
            .or_default()
            .unwinder
            .get_or_insert_default()
            .apply_module_update(update, elf_sections);
    }

    fn apply_fork_module_update(&mut self, pid: i32, cloned: &crate::spool::ClonedProcessModules) {
        if !cloned.inherited_unwinder_layout {
            self.apply_module_update(pid, &cloned.update);
            return;
        }
        let Self {
            states,
            elf_sections,
            ..
        } = self;
        states
            .entry(pid)
            .or_default()
            .unwinder
            .get_or_insert_default()
            .reuse_inherited_modules(&cloned.update, elf_sections);
    }

    fn snapshot_for_fork(&self, parent_pid: i32) -> ForkInheritance {
        self.states
            .get(&parent_pid)
            .map_or_else(ForkInheritance::default, |state| ForkInheritance {
                image: state.image,
                python_perf_support: state.python_perf_support,
                python_runtime: state.python_runtime,
                unwinder: state
                    .unwinder
                    .as_ref()
                    .map_or_else(ProcessUnwinder::default, ProcessUnwinder::inherit_for_fork),
            })
    }

    fn install_fork_inheritance(&mut self, child_pid: i32, inheritance: ForkInheritance) {
        let child = self.state_mut(child_pid);
        if let Some(image) = inheritance.image {
            child.image = Some(image);
        }
        if let Some(supported) = inheritance.python_perf_support {
            child.python_perf_support = Some(supported);
        }
        child.python_runtime |= inheritance.python_runtime;
        child.unwinder = Some(inheritance.unwinder);
    }

    fn track(&mut self, process: ProcessHandle) {
        let pid = process.pid().get();
        self.state_mut(pid).process = Some(process);
        self.capture_image(pid);
    }

    fn ensure_tracked(&mut self, pid: i32) {
        let state = self.state_mut(pid);
        if state.process.is_none() {
            state.process = crate::Pid::new(pid).map(ProcessHandle::open);
        }
    }

    fn is_tracked(&self, pid: i32) -> bool {
        self.states
            .get(&pid)
            .is_some_and(|state| state.process.is_some())
    }

    fn process_mut(&mut self, pid: i32) -> Option<&mut ProcessHandle> {
        self.states.get_mut(&pid)?.process.as_mut()
    }

    /// Read through a tracked process's PID with [`ProcessHandle::read_checked`].
    fn read_tracked<T>(
        &mut self,
        pid: i32,
        read: impl FnOnce(u32) -> io::Result<T>,
    ) -> io::Result<T> {
        self.process_mut(pid)
            .ok_or_else(|| io::Error::from_raw_os_error(libc::ESRCH))?
            .read_checked(read)
    }

    /// Like [`Self::read_tracked`], but reads an untracked PID directly.
    fn read_process<T>(
        &mut self,
        pid: i32,
        read: impl FnOnce(u32) -> io::Result<T>,
    ) -> io::Result<T> {
        match self.process_mut(pid) {
            Some(process) => process.read_checked(read),
            None => read(pid.cast_unsigned()),
        }
    }

    // Excludes processes already known to be gone: their numeric PID may
    // belong to an unrelated process by now.
    fn tracked_pids(&self) -> Vec<i32> {
        self.states
            .iter()
            .filter_map(|(&pid, state)| {
                (state.process.is_some() && state.pending_retirement.is_none()).then_some(pid)
            })
            .collect()
    }

    fn dead_or_reused_pids(&mut self) -> crate::Result<Vec<i32>> {
        let Self {
            states,
            pidfd_pids,
            pidfd_poll,
            dead_pid_scratch,
            elf_sections: _,
            unreadable_descendants: _,
        } = self;
        pidfd_pids.clear();
        pidfd_poll.clear();
        dead_pid_scratch.clear();
        // Poll pending pidfds in one batch; exited or pidfd-less processes
        // answer has_exited without polling.
        for (&pid, state) in states.iter_mut() {
            if state.pending_retirement.is_some() {
                dead_pid_scratch.push(pid);
                continue;
            }
            let Some(process) = &mut state.process else {
                continue;
            };
            if let Some(fd) = process.poll_fd() {
                pidfd_pids.push(pid);
                pidfd_poll.push(libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                });
            } else if process.has_exited()? {
                dead_pid_scratch.push(pid);
            }
        }
        if !pidfd_poll.is_empty() {
            crate::state::poll_retry(pidfd_poll, 0)?;
            for (&pid, pollfd) in pidfd_pids.iter().zip(pidfd_poll.iter()) {
                let Some(process) = states
                    .get_mut(&pid)
                    .and_then(|state| state.process.as_mut())
                else {
                    continue;
                };
                if process.observe_revents(pollfd.revents)? {
                    dead_pid_scratch.push(pid);
                }
            }
        }
        Ok(std::mem::take(dead_pid_scratch))
    }

    fn recycle_dead_pid_scratch(&mut self, mut pids: Vec<i32>) {
        pids.clear();
        self.dead_pid_scratch = pids;
    }

    /// Forget unreadable descendants that a new scan no longer finds.
    fn retain_unreadable_descendants(&mut self, edges: &[(i32, i32)]) {
        self.unreadable_descendants
            .retain(|pid, _| edges.iter().any(|&(child, _)| child == *pid));
    }

    /// Keep a gone process for one more drain. Returns false when it already
    /// waited, meaning it should be retired now.
    fn defer_retirement(&mut self, pid: i32, exit_timestamp_ns: Option<u64>) -> bool {
        let Some(state) = self.states.get_mut(&pid) else {
            return false;
        };
        if state.pending_retirement.is_some() {
            return false;
        }
        state.pending_retirement = Some(PendingRetirement { exit_timestamp_ns });
        true
    }

    fn pending_exit_timestamp(&self, pid: i32) -> Option<u64> {
        self.states.get(&pid)?.pending_retirement?.exit_timestamp_ns
    }

    /// Whether a tracked process at `pid` has exited, making the PID free
    /// for reuse. `None` when `pid` is not tracked.
    fn tracked_process_is_stale(&mut self, pid: i32) -> crate::Result<Option<bool>> {
        let Some(state) = self.states.get_mut(&pid) else {
            return Ok(None);
        };
        // Already seen gone; only its retirement is deferred.
        if state.pending_retirement.is_some() {
            return Ok(Some(true));
        }
        let Some(process) = &mut state.process else {
            return Ok(None);
        };
        Ok(Some(process.has_exited()?))
    }

    fn process_is_active(&mut self, pid: crate::Pid) -> crate::Result<bool> {
        match self.states.get_mut(&pid.get()) {
            Some(state) => state.is_running(),
            None => Ok(false),
        }
    }

    #[cfg(test)]
    fn has_active_processes_except(&mut self, excluded_pid: i32) -> crate::Result<bool> {
        for (&pid, state) in &mut self.states {
            if pid != excluded_pid && state.is_running()? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn activity(&mut self, root: crate::Pid) -> crate::Result<(bool, usize)> {
        let root_active = self.process_is_active(root)?;
        let mut active = usize::from(root_active);
        for (&pid, state) in &mut self.states {
            if pid != root.get() {
                active += usize::from(state.is_running()?);
            }
        }
        Ok((root_active, active))
    }

    fn capture_image(&mut self, pid: i32) {
        if let Ok(image) = self.read_tracked(pid, read_process_image_identity) {
            self.state_mut(pid).image = Some(image);
        }
    }

    fn forget_image(&mut self, pid: i32) {
        if let Some(state) = self.states.get_mut(&pid) {
            state.image = None;
        }
    }
}

fn read_process_image_identity(pid: u32) -> io::Result<ProcessImageIdentity> {
    let exe = format!("/proc/{pid}/exe");
    let metadata = std::fs::metadata(exe)?;
    Ok(ProcessImageIdentity {
        device: metadata.dev(),
        inode: metadata.ino(),
    })
}

fn read_process_comm(pid: u32) -> io::Result<Vec<u8>> {
    let mut comm = std::fs::read(format!("/proc/{pid}/comm"))?;
    while matches!(comm.last(), Some(b'\n' | b'\r')) {
        comm.pop();
    }
    Ok(comm)
}

enum PreparedEvent {
    Sample(PreparedSample),
    Record {
        timestamp_ns: u64,
        privilege: Priv,
        record: Record,
    },
}

impl PreparedEvent {
    fn detach_ring_storage(&mut self) {
        if let Self::Sample(PreparedSample {
            payload: PreparedSamplePayload::Ring(sample),
            ..
        }) = self
        {
            sample.detach();
        }
    }
}

struct PreparedSample {
    meta: PreparedSampleMeta,
    privilege: Priv,
    code_addr: Option<u64>,
    payload: PreparedSamplePayload,
}

enum PreparedSamplePayload {
    Owned {
        user_regs: Option<Vec<u64>>,
        user_stack: Option<Vec<u8>>,
        callchain_stack: Vec<StackFrame>,
    },
    Ring(RingSample),
}

#[derive(Clone, Copy)]
struct PreparedSampleMeta {
    timestamp_ns: u64,
    pid: i32,
    tid: u64,
}

struct DrainSink<'a, W: std::io::Write> {
    ctx: EventContext<'a, W>,
    sorter: &'a mut EventSorter<RawFd, u64, PreparedEvent>,
    result: io::Result<()>,
    last_finished_timestamp_ns: u64,
    saw_record: bool,
}

impl<W: std::io::Write> EventConsumer for DrainSink<'_, W> {
    type Prepared = Option<PreparedEvent>;

    fn begin_group(&mut self, fd: RawFd) {
        self.sorter.begin_group(fd);
    }

    fn prepare_event(&mut self, event_ref: EventRef) -> Self::Prepared {
        if self.result.is_err() {
            return None;
        }
        self.saw_record = true;
        prepare_event(event_ref, self.ctx.summary)
    }

    fn queue_event(&mut self, timestamp: u64, prepared: Self::Prepared) {
        let Some(prepared) = prepared else { return };
        self.sorter.push_current_group(timestamp, prepared);
    }

    fn drain_ready_events(&mut self) {
        self.drain_sorter(false);
    }

    fn advance_round(&mut self) {
        self.sorter.advance_round();
    }

    fn abort_round(&mut self) {
        self.sorter.abort_round();
    }

    fn has_queued_events(&self) -> bool {
        self.sorter.has_more()
    }

    fn detach_queued_events(&mut self) {
        self.sorter
            .visit_values_mut(PreparedEvent::detach_ring_storage);
    }

    fn flush_ready_events(&mut self) {
        self.drain_sorter(true);
    }
}

impl<W: std::io::Write> DrainSink<'_, W> {
    fn drain_sorter(&mut self, force: bool) {
        loop {
            let prepared = if force {
                self.sorter.force_pop()
            } else {
                self.sorter.pop()
            };
            let Some(prepared) = prepared else { break };
            self.finish_event(prepared);
            if self.result.is_err() {
                break;
            }
        }
    }

    fn finish_event(&mut self, prepared: PreparedEvent) {
        if self.result.is_err() {
            return;
        }
        let timestamp_ns = match &prepared {
            PreparedEvent::Sample(sample) => sample.meta.timestamp_ns,
            PreparedEvent::Record { timestamp_ns, .. } => *timestamp_ns,
        };
        if let Err(err) = finish_prepared_event(prepared, &mut self.ctx) {
            self.result = Err(err);
        } else {
            self.last_finished_timestamp_ns = self.last_finished_timestamp_ns.max(timestamp_ns);
        }
    }
}

impl Recorder {
    /// Configure a recording with a validated positive sampling rate.
    pub fn builder(rate: SampleRate) -> RecorderBuilder {
        RecorderBuilder::new(rate)
    }

    /// Take the sole recorder-linked reader.
    pub fn take_reader(&mut self) -> crate::Result<crate::spool::LiveReader> {
        let images = self.exact_images.clone().ok_or_else(|| {
            crate::Error::message(
                crate::ErrorKind::InvalidInput,
                "recording reader was already taken",
            )
        })?;
        self.flush()?;
        let file = self.writer.open_reader()?;
        let discarder = self
            .disposable
            .then(|| self.writer.open_discarder())
            .transpose()?;
        let reader =
            crate::spool::LiveReader::new(file, discarder, images, self.publisher.clone())?;
        self.exact_images = None;
        Ok(reader)
    }
}

impl<W: std::io::Write> Recorder<W> {
    /// Attach to `pid` and write the spool to a caller-owned writer.
    ///
    /// The writer is used through static dispatch. Passing `&mut W` lets the
    /// caller recover the completed bytes after [`Self::finish`] consumes the
    /// recorder.
    ///
    /// # Errors
    ///
    /// Returns an error when the options are invalid, perf cannot attach, the
    /// process cannot be inspected, or the writer rejects the spool header.
    pub(crate) fn attach_with_writer(
        pid: crate::Pid,
        output: W,
        attach_mode: AttachMode,
        options: RecorderOptions,
    ) -> crate::Result<Self> {
        let origin = crate::spool::ClockOrigin::capture()?;
        let metadata = RecordingMetadata::new(&options, origin)?;
        let mut options = options;
        options.sample_rate = SampleRate::Hertz(metadata.nominal_rate);
        let mut process = ProcessHandle::open(pid);
        let mut perf =
            open_perf_group(&mut process, attach_mode, &options).map_err(crate::Error::target)?;
        let writer = PerfSpoolWriter::from_writer_with_origin(
            output,
            0,
            metadata.nominal_interval.as_nanos() as u64,
            Some(origin),
        )
        .map_err(|err| perf.resume_error_or(err))?;
        Self::finish_attach(process, attach_mode, perf, writer, metadata)
    }

    fn finish_attach(
        process: ProcessHandle,
        attach_mode: AttachMode,
        mut perf: perf_group::PerfGroup,
        mut writer: PerfSpoolWriter<W>,
        metadata: RecordingMetadata,
    ) -> crate::Result<Self> {
        let pid = process.pid();
        let raw_pid = pid.get_u32();
        let kernel_enabled = perf.kernel_enabled();
        let mut modules = ModuleTable::default();
        let exact_images = crate::native_module::ExactImageStore::default();
        let mut processes = ProcessTable {
            elf_sections: ElfSectionCache::publishing_exact_images_to(exact_images.clone()),
            ..ProcessTable::default()
        };
        processes.track(process);
        let python_perf_support = process_has_python_perf_support(raw_pid, &mut processes);
        let registered_existing_maps = if matches!(
            attach_mode,
            AttachMode::Running | AttachMode::StopWhileAttaching
        ) {
            let maps = processes
                .read_tracked(pid.get(), read_existing_maps)
                .map_err(|error| crate::Error::target(perf.resume_error_or(error)))?;
            register_existing_maps_snapshot(
                raw_pid,
                &maps,
                &mut modules,
                &mut processes,
                &mut writer,
            )
            .map_err(|error| crate::Error::from(perf.resume_error_or(error)))?
        } else {
            false
        };
        (|| {
            if let Some(pid_i32) =
                i32_from_u32(raw_pid).filter(|_| registered_existing_maps && python_perf_support)
            {
                mark_python_runtime_process(&mut processes, &mut writer, 0, pid_i32)?;
            }
            Ok::<_, io::Error>(())
        })()
        .map_err(|error| crate::Error::from(perf.resume_error_or(error)))?;

        let (minimum_ring_buffer_bytes, maximum_ring_buffer_bytes) =
            perf.ring_capacity_bytes_range().unwrap_or_default();
        let mut recorder = Self {
            perf,
            event_sorter: EventSorter::new(),
            writer,
            modules,
            processes,
            exact_images: Some(exact_images),
            stack_scratch: Vec::with_capacity(128),
            callchain_scratch: Vec::with_capacity(32),
            capture_pacing: CapturePacing::default(),
            summary: RecordingSummary {
                kernel_enabled,
                minimum_ring_buffer_bytes,
                maximum_ring_buffer_bytes,
                ..RecordingSummary::default()
            },
            disable_on_drop: true,
            metadata,
            publisher: crate::spool::Publisher::new(),
            publish_interval: Duration::from_millis(500),
            last_publish: Instant::now(),
            last_reconcile: Instant::now(),
            disposable: false,
            root_pid: pid,
            last_poll: PollSummary {
                root_active: true,
                active_processes: 1,
                ..PollSummary::default()
            },
            failure: None,
        };
        if matches!(
            attach_mode,
            AttachMode::Running | AttachMode::StopWhileAttaching
        ) {
            recorder.perf.enable().map_err(crate::Error::target)?;
        }
        Ok(recorder)
    }

    fn drain_events(&mut self, mode: DrainMode) -> io::Result<()> {
        let result = self.drain_events_inner(mode);
        refresh_recording_summary(&mut self.summary, &self.perf);
        result
    }

    fn drain_events_inner(&mut self, mode: DrainMode) -> io::Result<()> {
        let open_new_perf_events = mode.opens_new_perf_events();
        let Self {
            perf,
            event_sorter,
            modules,
            processes,
            stack_scratch,
            callchain_scratch,
            capture_pacing,
            writer,
            summary,
            ..
        } = self;
        let mut lifecycle_actions = Vec::new();
        let mut recovered_process_forks = Vec::new();
        let inherit_child_processes = perf.inherit_child_processes;
        let (result, recovery_timestamp_ns, mut recovered_lifecycle_gap) = {
            let ctx = EventContext {
                modules,
                processes,
                writer,
                summary,
                stack_scratch,
                callchain_scratch,
                lifecycle_actions: &mut lifecycle_actions,
                inherit_child_processes,
            };
            let mut sink = DrainSink {
                ctx,
                sorter: event_sorter,
                result: Ok(()),
                last_finished_timestamp_ns: 0,
                saw_record: false,
            };
            let drain_result = match mode {
                DrainMode::Consume => perf.consume_events(&mut sink),
                DrainMode::Flush | DrainMode::Final => perf.flush_events(&mut sink),
            };
            if let Err(error) = drain_result {
                sink.result = Err(error);
            }
            if sink.saw_record {
                capture_pacing.observe_ring_records();
            }
            // Forced drains read once after lifecycle replay so the same
            // syscall sweep includes final counters from retired members.
            if sink.result.is_ok()
                && !mode.forces_bookkeeping()
                && capture_pacing.should_read_lost_records(mode)
            {
                match perf.take_lost_records() {
                    Ok(lost) => {
                        sink.result =
                            record_observed_lost_events(sink.ctx.summary, capture_pacing, lost)
                    }
                    Err(err) => sink.result = Err(err),
                }
            }
            let run_recovery_sweep =
                sink.result.is_ok() && capture_pacing.should_run_recovery_sweep(mode);
            if run_recovery_sweep {
                // A /proc snapshot is current state, not state at the LOST
                // record timestamp. Drain every event already collected before
                // installing that snapshot so it cannot resolve older samples.
                sink.drain_sorter(true);
            }
            (
                sink.result,
                sink.last_finished_timestamp_ns,
                run_recovery_sweep,
            )
        };
        result?;
        replay_lifecycle_actions(perf, processes, &lifecycle_actions, open_new_perf_events)?;
        let mut dead_processes = processes.dead_or_reused_pids()?;
        let mut last_exit_by_pid = FxHashMap::<i32, u64>::default();
        if !dead_processes.is_empty() {
            for action in &lifecycle_actions {
                let LifecycleAction::ThreadExit {
                    pid, timestamp_ns, ..
                } = *action
                else {
                    continue;
                };
                let Some(pid) = i32_from_u32(pid) else {
                    continue;
                };
                last_exit_by_pid
                    .entry(pid)
                    .and_modify(|latest| *latest = (*latest).max(timestamp_ns))
                    .or_insert(timestamp_ns);
            }
        }
        if mode.defers_retirement() {
            // Death is seen after the rings were read, so they can still hold
            // the process's final events, and the last ring round leaves some
            // queued in the sorter. The next drain finishes both; retiring now
            // would leave them without the process's modules and unwinder.
            dead_processes.retain(|&pid| {
                !processes.defer_retirement(pid, last_exit_by_pid.get(&pid).copied())
            });
        }
        let retire_result = (|| {
            for &pid in &dead_processes {
                if let Ok(pid_u32) = u32::try_from(pid) {
                    perf.remove_process(pid_u32)?;
                }
                let timestamp_ns = last_exit_by_pid
                    .get(&pid)
                    .copied()
                    .or_else(|| processes.pending_exit_timestamp(pid))
                    .unwrap_or(recovery_timestamp_ns);
                end_python_runtime_process(processes, writer, timestamp_ns, pid)?;
                cleanup_process(pid, modules, processes, writer)?;
            }
            Ok::<(), io::Error>(())
        })();
        processes.recycle_dead_pid_scratch(dead_processes);
        retire_result?;
        // Retiring a member snapshots its final PERF_FORMAT_LOST value into
        // PerfGroup. Forced drains read here, after replay, so one counter
        // sweep includes both live and newly retired members.
        if mode.forces_bookkeeping() {
            let lost = perf.take_lost_records()?;
            record_observed_lost_events(summary, capture_pacing, lost)?;
            recovered_lifecycle_gap |= capture_pacing.should_run_recovery_sweep(mode);
        }
        if recovered_lifecycle_gap {
            let tracked_pids = processes.tracked_pids();
            for pid in tracked_pids {
                let Ok(pid_u32) = u32::try_from(pid) else {
                    continue;
                };
                if reconcile_process_image(
                    pid_u32,
                    recovery_timestamp_ns,
                    modules,
                    processes,
                    writer,
                )? {
                    continue;
                }
                if mode.defers_retirement() {
                    processes.defer_retirement(pid, None);
                } else {
                    perf.remove_process(pid_u32)?;
                    cleanup_process(pid, modules, processes, writer)?;
                }
            }
        }
        if open_new_perf_events && recovered_lifecycle_gap && inherit_child_processes {
            let roots = processes.tracked_pids();
            let edges = crate::children::discover_descendant_edges_raw_for_roots(&roots);
            processes.retain_unreadable_descendants(&edges);
            for (child, parent) in edges {
                if processes.is_tracked(child) {
                    continue;
                }
                if let Some(process_fork) = register_recovered_descendant(
                    child,
                    parent,
                    recovery_timestamp_ns,
                    modules,
                    processes,
                    writer,
                )? {
                    recovered_process_forks.push(process_fork);
                }
            }
        }
        if open_new_perf_events {
            for fork in perf.recover_forked_processes(&recovered_process_forks) {
                open_forked_process(perf, processes, fork.pid, fork.parent_pid)?;
            }
        }
        if open_new_perf_events && recovered_lifecycle_gap {
            for pid in processes.tracked_pids() {
                let Some(process) = processes.process_mut(pid) else {
                    continue;
                };
                if let Err(err) = perf.refresh_threads(process) {
                    if !crate::error::is_target_gone_io(&err) {
                        return Err(err);
                    }
                }
            }
        }
        if recovered_lifecycle_gap {
            capture_pacing.complete_recovery_sweep();
        }
        Ok(())
    }

    /// Wait for data for at most `timeout`, then drain every ready event.
    ///
    /// # Errors
    ///
    /// Returns an error when polling perf, decoding events, unwinding a stack,
    /// or writing a spool record fails.
    pub fn poll(&mut self, timeout: std::time::Duration) -> crate::Result<PollSummary> {
        match self.poll_recording(timeout) {
            Ok(summary) => {
                self.last_poll = summary;
                Ok(summary)
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    fn poll_recording(&mut self, timeout: Duration) -> crate::Result<PollSummary> {
        self.check_failure()?;
        self.disable_on_drop = true;
        let samples = self.summary.samples;
        let lost_events = self.summary.lost_events;
        if !self.event_sorter.has_more() {
            self.perf.wait(timeout)?;
        }
        self.drain_events(DrainMode::Consume)?;
        if self.last_reconcile.elapsed() >= Duration::from_millis(100) {
            self.last_reconcile = Instant::now();
            for state in self.processes.states.values_mut() {
                let Some(process) = &mut state.process else {
                    continue;
                };
                if !process.has_exited()? {
                    self.perf.refresh_threads(process)?;
                    refresh_recording_summary(&mut self.summary, &self.perf);
                }
            }
        }
        if self.last_publish.elapsed() >= self.publish_interval {
            self.flush()?;
        }
        let (root_active, active_processes) = self.processes.activity(self.root_pid)?;
        let pending_events = self.has_pending_events();
        Ok(PollSummary {
            root_active,
            active_processes,
            pending_events,
            samples: self.summary.samples.saturating_sub(samples),
            lost_events: self.summary.lost_events.saturating_sub(lost_events),
        })
    }

    /// Attach another process using the selected initial mapping policy.
    pub fn attach_additional(
        &mut self,
        pid: crate::Pid,
        policy: AttachPolicy,
    ) -> crate::Result<AttachOutcome> {
        self.check_failure()?;
        let mode = match policy {
            AttachPolicy::Running => AttachMode::Running,
            AttachPolicy::StopWhileAttaching => AttachMode::StopWhileAttaching,
        };
        self.attach_process(pid, mode)
    }

    /// Add another process to this recording.
    ///
    /// # Errors
    ///
    /// Returns an error when perf cannot attach, process metadata cannot be
    /// read, or the spool cannot record the new mappings.
    pub(crate) fn attach_process(
        &mut self,
        pid: crate::Pid,
        attach_mode: AttachMode,
    ) -> crate::Result<AttachOutcome> {
        let mut process = ProcessHandle::open(pid);
        let pid = pid.get_u32();
        if let Some(pid_i32) = i32_from_u32(pid) {
            // Finish the events a known process left queued before its state
            // can be retired or replaced below.
            if self.processes.states.contains_key(&pid_i32) {
                if let Err(error) = self.drain_events(DrainMode::Flush) {
                    return Err(self.fail(error.into()));
                }
            }
            if let Some(stale) = self.processes.tracked_process_is_stale(pid_i32)? {
                // Reopen only after proving that the old process is gone.
                if !stale {
                    return Ok(AttachOutcome::AlreadyAttached);
                }
                // The old process can write events after the drain above read
                // the rings and die before this check. Now that it is gone,
                // one more drain reads all of them.
                if let Err(error) = self.drain_events(DrainMode::Flush) {
                    return Err(self.fail(error.into()));
                }
                self.perf.remove_process(pid)?;
                cleanup_process(
                    pid_i32,
                    &mut self.modules,
                    &mut self.processes,
                    &mut self.writer,
                )?;
            }
        }
        let opened = match self.perf.open_process(&mut process, attach_mode) {
            Ok(opened) => opened,
            Err(error) if crate::error::is_target_gone_io(&error) => {
                return Ok(AttachOutcome::Exited);
            }
            Err(error) => return Err(error.into()),
        };
        if let Some(pid_i32) = i32_from_u32(pid) {
            self.processes.track(process);
            let python_perf_support = process_has_python_perf_support(pid, &mut self.processes);
            let maps = match self.processes.read_tracked(pid_i32, read_existing_maps) {
                Ok(maps) => maps,
                Err(err) if crate::error::is_target_gone_io(&err) => {
                    return match self.rollback_open_process(pid, opened) {
                        Ok(()) => Ok(AttachOutcome::Exited),
                        Err(cleanup_error) => {
                            Err(crate::error::with_cleanup_error(err, cleanup_error).into())
                        }
                    };
                }
                Err(err) => {
                    return Err(self.rollback_open_process_error(pid, opened, err).into());
                }
            };
            match register_existing_maps_snapshot(
                pid,
                &maps,
                &mut self.modules,
                &mut self.processes,
                &mut self.writer,
            ) {
                Ok(true) if python_perf_support => {
                    if let Err(err) = mark_python_runtime_process(
                        &mut self.processes,
                        &mut self.writer,
                        0,
                        pid_i32,
                    ) {
                        return Err(self.rollback_open_process_error(pid, opened, err).into());
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    return Err(self.rollback_open_process_error(pid, opened, err).into());
                }
            }
        }
        if matches!(
            attach_mode,
            AttachMode::Running | AttachMode::StopWhileAttaching
        ) {
            if let Err(err) = self.perf.enable_if_running() {
                return Err(self.rollback_open_process_error(pid, opened, err).into());
            }
        }
        refresh_recording_summary(&mut self.summary, &self.perf);
        self.disable_on_drop = true;
        Ok(AttachOutcome::Attached)
    }

    /// Drain all collected events, force loss bookkeeping and recovery, then
    /// flush the spool writer. Sampling and lifecycle discovery remain active.
    ///
    /// When loss has made lifecycle state uncertain, this call can perform an
    /// expensive reconciliation pass over tracked processes and `/proc`,
    /// discover descendants, rebuild module state, and open missing perf
    /// events before it flushes the writer.
    ///
    /// # Errors
    ///
    /// Returns an event-processing or writer error.
    pub fn flush(&mut self) -> crate::Result<()> {
        self.check_failure()?;
        if let Err(error) = self
            .drain_events(DrainMode::Flush)
            .and_then(|()| self.writer.flush())
        {
            return Err(self.fail(error.into()));
        }
        self.publisher.publish(self.writer.position());
        self.last_publish = Instant::now();
        Ok(())
    }

    /// Pause sampling without changing the recording's process scope.
    pub fn pause(&mut self) -> crate::Result<()> {
        self.perf.disable()?;
        self.disable_on_drop = false;
        Ok(())
    }
    /// Resume sampling, including counters added while paused.
    pub fn resume(&mut self) -> crate::Result<()> {
        self.check_failure()?;
        self.disable_on_drop = true;
        Ok(self.perf.enable()?)
    }
    /// The most recent poll summary, without performing new I/O.
    pub fn last_poll(&self) -> PollSummary {
        self.last_poll
    }

    /// Derived capture metadata.
    pub fn metadata(&self) -> &RecordingMetadata {
        &self.metadata
    }
    /// Current capture counters.
    pub fn stats(&self) -> RecordingSummary {
        self.summary.clone()
    }

    fn fail(&mut self, error: crate::Error) -> crate::Error {
        let failure = match &self.failure {
            Some(failure) => std::sync::Arc::clone(failure),
            None => {
                let failure = std::sync::Arc::new(error);
                self.failure = Some(std::sync::Arc::clone(&failure));
                self.publisher.abort(Some(std::sync::Arc::clone(&failure)));
                let _ = self.perf.disable();
                failure
            }
        };
        crate::Error::new(failure.kind(), builder::SharedFailure(failure))
    }

    fn check_failure(&mut self) -> crate::Result<()> {
        if let Some(failure) = self.failure.clone() {
            return Err(crate::Error::new(
                failure.kind(),
                builder::SharedFailure(failure),
            ));
        }
        if let Some(error) = self.writer.failure() {
            return Err(self.fail(error.into()));
        }
        Ok(())
    }

    /// Return whether userspace has queued events or [`Self::poll`] observed a
    /// readable perf buffer.
    pub fn has_pending_events(&self) -> bool {
        self.event_sorter.has_more() || self.perf.has_pending_events()
    }

    /// Flush the spool file and return the final counters.
    ///
    /// # Errors
    ///
    /// Returns the first disable, drain, or flush error. Later failures are
    /// retained as cleanup context, and flushing is attempted in every case.
    pub fn finish(mut self) -> Result<RecordingSummary, FinishError> {
        let initial = self.check_failure().map_err(io::Error::from);
        let disabled = self.perf.disable();
        if disabled.is_ok() {
            self.disable_on_drop = false;
        }
        let mut result = crate::error::and_cleanup(initial, disabled);
        if self.failure.is_none() && !self.writer.failed() {
            result = crate::error::and_cleanup(result, self.drain_events(DrainMode::Final));
        }
        result = crate::error::and_cleanup(result, self.writer.flush());
        match result {
            Ok(()) => {
                self.publisher
                    .finish(self.writer.position(), self.summary.clone());
                Ok(std::mem::take(&mut self.summary))
            }
            Err(error) => {
                let source = std::sync::Arc::new(crate::Error::from(error));
                self.publisher.abort(Some(source.clone()));
                Err(FinishError {
                    summary: Box::new(std::mem::take(&mut self.summary)),
                    source,
                })
            }
        }
    }

    fn rollback_open_process(
        &mut self,
        pid: u32,
        opened: perf_group::OpenTransaction,
    ) -> io::Result<()> {
        let resume_result = self.perf.resume_stopped_processes();
        self.perf.rollback_open(opened);
        let cleanup_result = if let Some(pid) = i32_from_u32(pid) {
            cleanup_process(
                pid,
                &mut self.modules,
                &mut self.processes,
                &mut self.writer,
            )
        } else {
            Ok(())
        };
        crate::error::and_cleanup(resume_result, cleanup_result)
    }

    fn rollback_open_process_error(
        &mut self,
        pid: u32,
        opened: perf_group::OpenTransaction,
        original_error: io::Error,
    ) -> io::Error {
        match self.rollback_open_process(pid, opened) {
            Ok(()) => original_error,
            Err(cleanup_error) => crate::error::with_cleanup_error(original_error, cleanup_error),
        }
    }
}

fn prepare_event(event_ref: EventRef, summary: &mut RecordingSummary) -> Option<PreparedEvent> {
    let event_timestamp_ns = event_ref.timestamp().unwrap_or(0);
    let (privilege, record) = event_ref.into_parts();
    match record {
        EventRecord::RingSample { sample, metadata } => {
            prepare_ring_sample(summary, sample, metadata, privilege)
        }
        EventRecord::Owned(Record::Sample(sample)) => prepare_sample(summary, *sample, privilege),
        EventRecord::Owned(record) => Some(PreparedEvent::Record {
            timestamp_ns: event_timestamp_ns,
            privilege,
            record,
        }),
    }
}

fn handle_non_sample_record<W: std::io::Write>(
    event_timestamp_ns: u64,
    privilege: Priv,
    record: Record,
    ctx: &mut EventContext<'_, W>,
) -> io::Result<()> {
    match record {
        Record::Mmap(mmap) => {
            record_mmap(ctx.modules, ctx.processes, ctx.writer, &mmap, privilege)?;
            record_python_runtime_mmap(
                &mmap,
                privilege,
                event_timestamp_ns,
                ctx.processes,
                ctx.writer,
            )
        }
        Record::Fork(fork) if fork.task.pid != fork.parent_task.pid => {
            if !ctx.inherit_child_processes {
                return Ok(());
            }
            let Some(pid) = i32_from_u32(fork.task.pid) else {
                return Ok(());
            };
            let Some(ppid) = i32_from_u32(fork.parent_task.pid) else {
                return Ok(());
            };

            // Snapshot all inherited state before touching the child: numeric
            // PID reuse can make child cleanup mutate the same table.
            let inheritance = ctx.processes.snapshot_for_fork(ppid);
            let reused_pid = ctx
                .processes
                .tracked_process_is_stale(pid)
                .map_err(io::Error::from)?
                .unwrap_or(false);
            if reused_pid {
                end_python_runtime_process(ctx.processes, ctx.writer, event_timestamp_ns, pid)?;
                cleanup_process(pid, ctx.modules, ctx.processes, ctx.writer)?;
                ctx.lifecycle_actions
                    .push(LifecycleAction::ProcessRetire { pid: fork.task.pid });
            }
            ctx.processes.ensure_tracked(pid);
            if inheritance.python_runtime {
                mark_python_runtime_process(ctx.processes, ctx.writer, event_timestamp_ns, pid)?;
            }
            let cloned = ctx.modules.clone_process_modules(ppid, pid, ctx.writer)?;
            ctx.processes.install_fork_inheritance(pid, inheritance);
            ctx.processes.apply_fork_module_update(pid, &cloned);
            ctx.lifecycle_actions.push(LifecycleAction::ProcessFork {
                pid: fork.task.pid,
                parent_tid: fork.parent_task.tid,
            });
            Ok(())
        }
        Record::Fork(fork) if fork.task.pid == fork.parent_task.pid => {
            if fork.task.tid != fork.parent_task.tid {
                ctx.lifecycle_actions.push(LifecycleAction::ThreadFork {
                    tid: fork.task.tid,
                    pid: fork.task.pid,
                    parent_tid: fork.parent_task.tid,
                });
            }
            Ok(())
        }
        Record::Comm(comm) if comm.task.pid == comm.task.tid => {
            let Some(pid) = i32_from_u32(comm.task.pid) else {
                return Ok(());
            };
            let current_identity = ctx
                .processes
                .read_tracked(pid, read_process_image_identity)
                .ok();
            let identity_changed = current_identity.as_ref().is_some_and(|identity| {
                ctx.processes
                    .states
                    .get(&pid)
                    .and_then(|state| state.image.as_ref())
                    .is_some_and(|previous| {
                        previous.device != identity.device || previous.inode != identity.inode
                    })
                    && ctx
                        .processes
                        .read_tracked(pid, read_process_comm)
                        .ok()
                        .as_deref()
                        == Some(comm.comm.as_bytes())
            });
            if !comm.by_execve && !identity_changed {
                return Ok(());
            }

            // A confirmed exec is an epoch boundary. Do not read current maps
            // here: the subsequent MMAP records retain their proper ordering.
            cleanup_process_modules(pid, ctx.modules, ctx.processes, ctx.writer)?;
            if let Some(state) = ctx.processes.states.get_mut(&pid) {
                state.python_perf_support = None;
            }
            end_python_runtime_process(ctx.processes, ctx.writer, event_timestamp_ns, pid)?;
            ctx.processes.state_mut(pid).image = current_identity;
            Ok(())
        }
        Record::Exit(exit) => {
            // pid == tid identifies the thread-group leader, not necessarily
            // the death of the process: the leader may call pthread_exit while
            // siblings continue. Retire the thread here; drain_events performs
            // process cleanup only after pidfd or /proc confirms group death.
            ctx.lifecycle_actions.push(LifecycleAction::ThreadExit {
                tid: exit.task.tid,
                pid: exit.task.pid,
                timestamp_ns: event_timestamp_ns,
            });
            Ok(())
        }
        Record::LostRecords(_) => Ok(()),
        Record::LostSamples(lost) => {
            ctx.summary.lost_events = checked_loss_sum(ctx.summary.lost_events, lost.lost_samples)?;
            Ok(())
        }
        _ => Ok(()),
    }
}

fn record_lost_events(summary: &mut RecordingSummary, lost: u64) -> io::Result<()> {
    if lost == 0 {
        return Ok(());
    }
    summary.lost_events = checked_loss_sum(summary.lost_events, lost)?;
    summary.lifecycle_gaps = summary
        .lifecycle_gaps
        .checked_add(1)
        .ok_or_else(|| invalid_data("perf lifecycle-gap overflow"))?;
    Ok(())
}

fn replay_lifecycle_actions(
    perf: &mut perf_group::PerfGroup,
    processes: &mut ProcessTable,
    lifecycle_actions: &[LifecycleAction],
    open_new_perf_events: bool,
) -> io::Result<()> {
    // Replay lifecycle mutations in event order. Only adjacent thread
    // forks can share one open transaction without crossing a reuse or
    // retirement boundary.
    let mut action_index = 0;
    let mut thread_fork_batch = Vec::new();
    while action_index < lifecycle_actions.len() {
        if open_new_perf_events {
            thread_fork_batch.clear();
            while let Some(LifecycleAction::ThreadFork {
                tid,
                pid,
                parent_tid,
            }) = lifecycle_actions.get(action_index)
            {
                thread_fork_batch.push(ThreadFork {
                    tid: *tid,
                    owner_pid: *pid,
                    parent_tid: *parent_tid,
                });
                action_index += 1;
            }
            if !thread_fork_batch.is_empty() {
                perf.open_forked_threads(&thread_fork_batch)?;
                continue;
            }
        }
        match lifecycle_actions[action_index] {
            LifecycleAction::ProcessRetire { pid } => perf.remove_process(pid)?,
            LifecycleAction::ProcessFork { pid, parent_tid } if open_new_perf_events => {
                open_forked_process(perf, processes, pid, parent_tid)?;
            }
            LifecycleAction::ThreadExit { tid, .. } => perf.remove_thread(tid)?,
            LifecycleAction::ProcessFork { .. } | LifecycleAction::ThreadFork { .. } => {}
        }
        action_index += 1;
    }
    Ok(())
}

fn open_forked_process(
    perf: &mut perf_group::PerfGroup,
    processes: &mut ProcessTable,
    pid: u32,
    parent_tid: u32,
) -> io::Result<()> {
    match i32_from_u32(pid).and_then(|pid| processes.process_mut(pid)) {
        Some(process) => perf.open_forked_process(process, parent_tid),
        None => Ok(()),
    }
}

fn record_observed_lost_events(
    summary: &mut RecordingSummary,
    capture_pacing: &mut CapturePacing,
    lost: u64,
) -> io::Result<()> {
    let lifecycle_gaps_before = summary.lifecycle_gaps;
    record_lost_events(summary, lost)?;
    capture_pacing.lost_read_pending =
        summary.lost_events != 0 && summary.minimum_ring_buffer_bytes < 2 * MAX_PERF_RECORD_BYTES;
    capture_pacing.observe_recovery_gap(summary.lifecycle_gaps != lifecycle_gaps_before);
    Ok(())
}

fn refresh_recording_summary(summary: &mut RecordingSummary, perf: &perf_group::PerfGroup) {
    summary.kernel_enabled &= perf.kernel_enabled();
    if let Some((minimum, maximum)) = perf.ring_capacity_bytes_range() {
        summary.minimum_ring_buffer_bytes = minimum;
        summary.maximum_ring_buffer_bytes = maximum;
    }
}

fn i32_from_u32(value: u32) -> Option<i32> {
    i32::try_from(value).ok()
}

fn cleanup_process(
    pid: i32,
    modules: &mut ModuleTable,
    processes: &mut ProcessTable,
    writer: &mut PerfSpoolWriter<impl std::io::Write>,
) -> io::Result<()> {
    let result = cleanup_process_modules(pid, modules, processes, writer);
    processes.states.remove(&pid);
    result
}

fn cleanup_process_modules<W: std::io::Write>(
    pid: i32,
    modules: &mut ModuleTable,
    processes: &mut ProcessTable,
    writer: &mut PerfSpoolWriter<W>,
) -> io::Result<()> {
    modules.deactivate_process_modules(pid, writer, |module_id| {
        processes.elf_sections.remove(module_id);
    })?;
    if let Some(state) = processes.states.get_mut(&pid) {
        state.unwinder = None;
    }
    Ok(())
}

fn reconcile_process_image<W: std::io::Write>(
    pid: u32,
    timestamp_ns: u64,
    modules: &mut ModuleTable,
    processes: &mut ProcessTable,
    writer: &mut PerfSpoolWriter<W>,
) -> io::Result<bool> {
    let Some(pid_i32) = i32_from_u32(pid) else {
        return Ok(false);
    };

    // /proc/<tgid>/exe can disappear after the thread-group leader exits even
    // while sibling threads remain alive. The maps snapshot, not the exe
    // symlink alone, determines whether this image survives.
    let current_identity = processes
        .read_tracked(pid_i32, read_process_image_identity)
        .ok();

    let maps = match processes.read_tracked(pid_i32, read_existing_maps) {
        Ok(maps) => maps,
        Err(err) if crate::error::is_target_gone_io(&err) => {
            processes.forget_image(pid_i32);
            return Ok(false);
        }
        Err(err) if crate::error::is_access_denied_io(&err) => {
            // Counters keep sampling a process that called
            // PR_SET_DUMPABLE(0), though a secure exec detaches them, so
            // keep its last known modules and unwinder.
            report_unreadable_maps(pid_i32, &err, processes);
            return Ok(true);
        }
        Err(err) => return Err(err),
    };
    let snapshot: Vec<_> = executable_modules_from_maps(pid, &maps).collect();
    if snapshot.is_empty() {
        // A live group whose leader has exited can expose an empty maps file.
        // Without a usable replacement snapshot, preserve the last known
        // modules and unwinder instead of destructively reconciling to empty.
        return Ok(true);
    }

    let image_matches = current_identity.as_ref().is_none_or(|identity| {
        processes
            .states
            .get(&pid_i32)
            .and_then(|state| state.image.as_ref())
            == Some(identity)
    });
    if image_matches && modules.process_modules_match(pid_i32, &snapshot) {
        if let Some(identity) = current_identity {
            processes.state_mut(pid_i32).image = Some(identity);
        }
        return Ok(true);
    }

    cleanup_process_modules(pid_i32, modules, processes, writer)?;
    if let Some(state) = processes.states.get_mut(&pid_i32) {
        state.python_perf_support = None;
    }
    end_python_runtime_process(processes, writer, timestamp_ns, pid_i32)?;

    match register_existing_modules(snapshot, modules, processes, writer) {
        Ok(saw_python_runtime) => {
            let should_mark_python =
                saw_python_runtime && process_has_python_perf_support(pid, processes);
            let state = processes.state_mut(pid_i32);
            if let Some(identity) = current_identity {
                state.image = Some(identity);
            }
            if should_mark_python {
                mark_python_runtime_process(processes, writer, timestamp_ns, pid_i32)?;
            }
            Ok(true)
        }
        Err(err) => Err(err),
    }
}

/// Warn once per process when `/proc/<pid>/maps` is unreadable, as when a
/// same-uid process turns non-dumpable after a setuid, setgid or
/// file-capability exec, an exec of an unreadable binary, or
/// `PR_SET_DUMPABLE=0`; that must not fail the whole recording.
fn report_unreadable_maps(pid: i32, err: &io::Error, processes: &mut ProcessTable) {
    let state = processes.state_mut(pid);
    if !std::mem::replace(&mut state.unreadable_maps_reported, true) {
        warn_unreadable_maps(pid, err);
    }
}

fn warn_unreadable_maps(pid: i32, err: &io::Error) {
    tracing::warn!(
        "{err}; access was denied, so the maps snapshot of pid {pid} cannot be refreshed"
    );
}

fn register_recovered_descendant<W: std::io::Write>(
    child: i32,
    parent: i32,
    timestamp_ns: u64,
    modules: &mut ModuleTable,
    processes: &mut ProcessTable,
    writer: &mut PerfSpoolWriter<W>,
) -> io::Result<Option<RecoveredProcessFork>> {
    let Some(child_pid) = crate::Pid::new(child) else {
        return Ok(None);
    };
    let mut process = ProcessHandle::open(child_pid);
    let child_pid = child_pid.get_u32();
    // Create no process state before the maps are read: an untracked entry
    // left by a skipped child is never retired.
    let maps = match process.read_checked(read_existing_maps) {
        Ok(maps) => maps,
        Err(err) if crate::error::is_target_gone_io(&err) => return Ok(None),
        Err(err) if crate::error::is_access_denied_io(&err) => {
            // Without a maps snapshot the child cannot be registered, so
            // treat it like a descendant that could not be attached.
            let warned = match processes.unreadable_descendants.get_mut(&child) {
                Some(previous) => !previous.has_exited()?,
                None => false,
            };
            if !warned {
                processes.unreadable_descendants.insert(child, process);
                warn_unreadable_maps(child, &err);
            }
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    processes.track(process);
    let python_perf_support = process_has_python_perf_support(child_pid, processes);
    match register_existing_maps_snapshot(child_pid, &maps, modules, processes, writer) {
        Ok(true) if python_perf_support => {
            mark_python_runtime_process(processes, writer, timestamp_ns, child)?;
        }
        Ok(_) => {}
        Err(err) => return Err(err),
    }

    Ok(u32::try_from(parent)
        .ok()
        .map(|parent_pid| RecoveredProcessFork {
            pid: child_pid,
            parent_pid,
        }))
}

fn process_has_python_perf_support_enabled(pid: u32) -> bool {
    process_has_python_perf_support_env(pid)
        || std::fs::read(format!("/proc/{pid}/cmdline"))
            .ok()
            .is_some_and(|cmdline| cmdline_has_python_perf_support(&cmdline))
}

fn process_has_python_perf_support_env(pid: u32) -> bool {
    std::fs::read(format!("/proc/{pid}/environ"))
        .ok()
        .is_some_and(|env| {
            env.split(|byte| *byte == 0)
                .any(|entry| entry == b"PYTHONPERFSUPPORT=1")
        })
}

fn cmdline_has_python_perf_support(cmdline: &[u8]) -> bool {
    let mut args = cmdline
        .split(|byte| *byte == 0)
        .filter(|arg| !arg.is_empty())
        .peekable();
    while let Some(arg) = args.next() {
        if arg == b"-Xperf" {
            return true;
        }
        if arg == b"-X"
            && args
                .peek()
                .is_some_and(|next| *next == b"perf" || next.starts_with(b"perf,"))
        {
            return true;
        }
    }
    false
}

fn process_has_python_perf_support(pid: u32, processes: &mut ProcessTable) -> bool {
    let Some(pid_i32) = i32_from_u32(pid) else {
        return false;
    };
    if let Some(supported) = processes
        .states
        .get(&pid_i32)
        .and_then(|state| state.python_perf_support)
    {
        return supported;
    }
    // An untracked child (found by a sample or mmap after a lost fork) has no
    // handle yet; read it directly rather than caching a false result.
    let supported = processes
        .read_process(pid_i32, |pid| {
            Ok(process_has_python_perf_support_enabled(pid))
        })
        .unwrap_or(false);
    processes.state_mut(pid_i32).python_perf_support = Some(supported);
    supported
}

fn mark_python_runtime_process<W: std::io::Write>(
    processes: &mut ProcessTable,
    writer: &mut PerfSpoolWriter<W>,
    timestamp_ns: u64,
    pid: i32,
) -> io::Result<()> {
    let state = processes.state_mut(pid);
    if !std::mem::replace(&mut state.python_runtime, true) {
        writer.write_python_runtime(timestamp_ns, pid, true)?;
    }
    Ok(())
}

fn end_python_runtime_process<W: std::io::Write>(
    processes: &mut ProcessTable,
    writer: &mut PerfSpoolWriter<W>,
    timestamp_ns: u64,
    pid: i32,
) -> io::Result<()> {
    let Some(state) = processes.states.get_mut(&pid) else {
        return Ok(());
    };
    if !state.python_runtime {
        return Ok(());
    }
    writer.write_python_runtime(timestamp_ns, pid, false)?;
    state.python_runtime = false;
    Ok(())
}

fn record_python_runtime_mmap<W: std::io::Write>(
    mmap: &Mmap,
    privilege: Priv,
    timestamp_ns: u64,
    processes: &mut ProcessTable,
    writer: &mut PerfSpoolWriter<W>,
) -> io::Result<()> {
    if is_kernel_mode(privilege) || !mmap_is_executable(mmap) {
        return Ok(());
    }
    let Some(pid) = i32_from_u32(mmap.task.pid) else {
        return Ok(());
    };
    use std::os::unix::ffi::OsStrExt;

    let path = std::path::Path::new(std::ffi::OsStr::from_bytes(mmap.file.as_bytes()));
    if !crate::is_python_runtime_module_path(path) {
        return Ok(());
    }
    if process_has_python_perf_support(mmap.task.pid, processes) {
        mark_python_runtime_process(processes, writer, timestamp_ns, pid)?;
    }
    Ok(())
}

fn prepare_sample(
    summary: &mut RecordingSummary,
    sample: Sample,
    privilege: Priv,
) -> Option<PreparedEvent> {
    let Sample {
        record_id,
        call_chain,
        user_stack,
        code_addr,
        user_regs,
        ..
    } = sample;
    let task = record_id.task.as_ref().map(|task| (task.pid, task.tid));
    let meta = prepare_sample_meta(summary, task, record_id.time)?;

    Some(PreparedEvent::Sample(PreparedSample {
        meta,
        privilege,
        code_addr: code_addr.map(|(ip, _)| ip),
        payload: PreparedSamplePayload::Owned {
            user_regs: user_regs
                .and_then(|(regs, abi)| (abi == SampleRegsAbi::_64).then_some(regs)),
            user_stack,
            callchain_stack: call_chain
                .as_deref()
                .map_or(SampleCallChain::None, SampleCallChain::Owned)
                .to_stack_frames(),
        },
    }))
}

fn prepare_ring_sample(
    summary: &mut RecordingSummary,
    sample: RingSample,
    metadata: perf_event::SampleMetadata,
    privilege: Priv,
) -> Option<PreparedEvent> {
    let meta = prepare_sample_meta(
        summary,
        metadata.task.map(|task| (task.pid, task.tid)),
        metadata.time,
    )?;
    Some(PreparedEvent::Sample(PreparedSample {
        meta,
        privilege,
        code_addr: metadata.code_addr.map(|(ip, _)| ip),
        payload: PreparedSamplePayload::Ring(sample),
    }))
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct SampleView<'a> {
    task: Option<(u32, u32)>,
    timestamp_ns: Option<u64>,
    code_addr: Option<u64>,
    user_regs: Option<&'a [u64]>,
    user_stack: Option<&'a [u8]>,
    call_chain: SampleCallChain<'a>,
}

#[derive(Clone, Copy)]
enum SampleCallChain<'a> {
    None,
    Owned(&'a [CallChain]),
    Borrowed(CallChainRef<'a>),
}

enum PreparedCallChain<'a> {
    Frames(&'a [StackFrame]),
    Raw(SampleCallChain<'a>),
}

enum SampleCallChainIter<'a> {
    None,
    Owned(std::slice::Iter<'a, CallChain>),
    Borrowed(CallChainIter<'a>),
}

impl<'a> SampleCallChain<'a> {
    fn iter(self) -> SampleCallChainIter<'a> {
        match self {
            SampleCallChain::None => SampleCallChainIter::None,
            SampleCallChain::Owned(chains) => SampleCallChainIter::Owned(chains.iter()),
            SampleCallChain::Borrowed(chains) => SampleCallChainIter::Borrowed(chains.iter()),
        }
    }

    fn stack_frame_capacity(self) -> usize {
        match self {
            SampleCallChain::None => 0,
            SampleCallChain::Borrowed(chains) => chains.raw_address_count(),
            SampleCallChain::Owned(_) => self.iter().map(|(_, addresses)| addresses.len()).sum(),
        }
    }

    fn to_stack_frames(self) -> Vec<StackFrame> {
        let mut frames = Vec::with_capacity(self.stack_frame_capacity());
        push_sample_callchain(self, &mut frames);
        frames
    }
}

impl<'a> Iterator for SampleCallChainIter<'a> {
    type Item = (StackMode, &'a [u64]);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            SampleCallChainIter::None => None,
            SampleCallChainIter::Owned(chains) => {
                for chain in chains {
                    let entry = match chain {
                        CallChain::Kernel(addresses)
                        | CallChain::Hv(addresses)
                        | CallChain::GuestKernel(addresses) => {
                            (StackMode::Kernel, addresses.as_slice())
                        }
                        CallChain::User(addresses)
                        | CallChain::Guest(addresses)
                        | CallChain::GuestUser(addresses)
                        | CallChain::Unknown(addresses) => (StackMode::User, addresses.as_slice()),
                        CallChain::UserDeferred { .. } => continue,
                    };
                    return Some(entry);
                }
                None
            }
            SampleCallChainIter::Borrowed(chains) => chains.next().map(|chain| match chain {
                CallChainEntry::Kernel(addresses)
                | CallChainEntry::Hv(addresses)
                | CallChainEntry::GuestKernel(addresses) => (StackMode::Kernel, addresses),
                CallChainEntry::User(addresses)
                | CallChainEntry::Guest(addresses)
                | CallChainEntry::GuestUser(addresses)
                | CallChainEntry::Unknown(addresses) => (StackMode::User, addresses),
            }),
        }
    }
}

#[cfg(test)]
fn prepare_sample_view(
    summary: &mut RecordingSummary,
    sample: SampleView<'_>,
    privilege: Priv,
) -> Option<PreparedEvent> {
    let meta = prepare_sample_meta(summary, sample.task, sample.timestamp_ns)?;

    Some(PreparedEvent::Sample(PreparedSample {
        meta,
        privilege,
        code_addr: sample.code_addr,
        payload: PreparedSamplePayload::Owned {
            user_regs: sample.user_regs.map(<[u64]>::to_vec),
            user_stack: sample.user_stack.map(<[u8]>::to_vec),
            callchain_stack: sample.call_chain.to_stack_frames(),
        },
    }))
}

fn prepare_sample_meta(
    summary: &mut RecordingSummary,
    task: Option<(u32, u32)>,
    timestamp_ns: Option<u64>,
) -> Option<PreparedSampleMeta> {
    bump(&mut summary.sample_events);
    let Some((raw_pid, raw_tid)) = task else {
        bump(&mut summary.missing_pid_samples);
        return None;
    };
    let Some(pid) = i32_from_u32(raw_pid) else {
        bump(&mut summary.missing_pid_samples);
        return None;
    };
    let Some(tid) = i32_from_u32(raw_tid) else {
        bump(&mut summary.missing_tid_samples);
        return None;
    };
    if tid == 0 {
        bump(&mut summary.idle_tid_samples);
        return None;
    }
    let Some(timestamp_ns) = timestamp_ns else {
        bump(&mut summary.missing_timestamp_samples);
        return None;
    };

    Some(PreparedSampleMeta {
        timestamp_ns,
        pid,
        tid: tid as u64,
    })
}

fn finish_prepared_event<W: std::io::Write>(
    prepared: PreparedEvent,
    ctx: &mut EventContext<'_, W>,
) -> io::Result<()> {
    match prepared {
        PreparedEvent::Sample(sample) => record_prepared_sample(ctx, sample),
        PreparedEvent::Record {
            timestamp_ns,
            privilege,
            record,
        } => handle_non_sample_record(timestamp_ns, privilege, record, ctx),
    }
}

fn record_prepared_sample<W: std::io::Write>(
    ctx: &mut EventContext<'_, W>,
    sample: PreparedSample,
) -> io::Result<()> {
    let PreparedSample {
        meta,
        privilege,
        code_addr,
        payload,
    } = sample;
    let (user_regs, user_stack, callchain_stack) = match payload {
        PreparedSamplePayload::Ring(ring_sample) => {
            return ring_sample
                .with_sample(|view| {
                    record_prepared_sample_input(
                        ctx,
                        meta,
                        privilege,
                        StackInput {
                            code_addr,
                            user_regs: view.user_regs,
                            user_stack: view.user_stack,
                        },
                        PreparedCallChain::Raw(
                            view.call_chain
                                .map_or(SampleCallChain::None, SampleCallChain::Borrowed),
                        ),
                    )
                })
                .unwrap_or_else(|| {
                    Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "held ring sample no longer parses",
                    ))
                });
        }
        PreparedSamplePayload::Owned {
            user_regs,
            user_stack,
            callchain_stack,
        } => (user_regs, user_stack, callchain_stack),
    };
    record_prepared_sample_input(
        ctx,
        meta,
        privilege,
        StackInput {
            code_addr,
            user_regs: user_regs.as_deref(),
            user_stack: user_stack.as_deref(),
        },
        PreparedCallChain::Frames(&callchain_stack),
    )
}

fn record_prepared_sample_input<W: std::io::Write>(
    ctx: &mut EventContext<'_, W>,
    meta: PreparedSampleMeta,
    privilege: Priv,
    input: StackInput<'_>,
    callchain: PreparedCallChain<'_>,
) -> io::Result<()> {
    if is_kernel_mode(privilege) && !ctx.summary.kernel_enabled {
        bump(&mut ctx.summary.excluded_kernel_samples);
        return Ok(());
    }
    let pid = meta.pid;
    refresh_maps_for_uncovered_user_pc(ctx, meta, privilege, input)?;
    let callchain_stack = match callchain {
        PreparedCallChain::Frames(frames) => frames,
        PreparedCallChain::Raw(call_chain) => {
            ctx.callchain_scratch.clear();
            push_sample_callchain(call_chain, ctx.callchain_scratch);
            &*ctx.callchain_scratch
        }
    };
    let unwinder = ctx
        .processes
        .state_mut(pid)
        .unwinder
        .get_or_insert_default();
    unwinder.refresh_runtime_modules(pid, ctx.modules, ctx.writer)?;
    build_sample_stack::<ConvertRegsNative>(
        input,
        privilege,
        unwinder,
        ctx.stack_scratch,
        callchain_stack,
        ctx.summary,
        |unwinder, address| unwinder.refresh_runtime_frame(address, pid, ctx.modules, ctx.writer),
    )?;
    let stack_id = {
        let modules = &mut *ctx.modules;
        let summary = &mut *ctx.summary;
        if unwinder.has_jit_frames() {
            ctx.writer.write_sample_frames(
                meta.timestamp_ns,
                pid,
                meta.tid,
                ctx.stack_scratch
                    .iter()
                    .copied()
                    .map(|frame| resolve_stack_frame(unwinder, modules, summary, pid, frame)),
            )
        } else {
            ctx.writer.write_sample_addresses(
                meta.timestamp_ns,
                pid,
                meta.tid,
                ctx.stack_scratch
                    .iter()
                    .copied()
                    .map(|frame| frame_address(summary, frame)),
                modules,
            )
        }
    };
    match stack_id? {
        None => bump(&mut ctx.summary.empty_stack_samples),
        Some(_) => bump(&mut ctx.summary.samples),
    }
    Ok(())
}

fn refresh_maps_for_uncovered_user_pc<W: std::io::Write>(
    ctx: &mut EventContext<'_, W>,
    meta: PreparedSampleMeta,
    privilege: Priv,
    input: StackInput<'_>,
) -> io::Result<()> {
    let Some(pid) = u32::try_from(meta.pid).ok() else {
        return Ok(());
    };
    let register_pc = input
        .user_regs
        .and_then(ConvertRegsNative::convert_regs)
        .map(|(pc, _, _)| pc);
    let sampled_user_pc = matches!(privilege, Priv::User)
        .then_some(input.code_addr)
        .flatten();
    let Some(pc) = register_pc.or(sampled_user_pc) else {
        return Ok(());
    };
    if ctx.modules.covers_user_pc(meta.pid, pc) {
        return Ok(());
    }
    if !ctx
        .processes
        .state_mut(meta.pid)
        .unwinder
        .get_or_insert_default()
        .should_refresh_for_uncovered_pc(pc)
    {
        return Ok(());
    }
    let maps = match ctx.processes.read_process(meta.pid, read_existing_maps) {
        Ok(maps) => maps,
        Err(err) if crate::error::is_target_gone_io(&err) => return Ok(()),
        Err(err) if crate::error::is_access_denied_io(&err) => {
            report_unreadable_maps(meta.pid, &err, ctx.processes);
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    match register_existing_maps_snapshot(pid, &maps, ctx.modules, ctx.processes, ctx.writer) {
        Ok(true) if process_has_python_perf_support(pid, ctx.processes) => {
            mark_python_runtime_process(ctx.processes, ctx.writer, meta.timestamp_ns, meta.pid)
        }
        Ok(_) => Ok(()),
        Err(err) => Err(err),
    }
}

fn bump(counter: &mut u64) {
    *counter = counter.saturating_add(1);
}

fn is_kernel_mode(privilege: Priv) -> bool {
    matches!(privilege, Priv::Kernel | Priv::GuestKernel)
}

fn open_perf_group(
    process: &mut ProcessHandle,
    attach_mode: AttachMode,
    options: &RecorderOptions,
) -> io::Result<perf_group::PerfGroup> {
    if options.stack_size == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "sample_user_stack must be at least 1 byte for native unwinding",
        ));
    }
    let regs_mask = ConvertRegsNative::regs_mask();
    perf_group::PerfGroup::open(
        process,
        attach_mode,
        PerfGroupOptions {
            frequency: options.sample_rate.resolve()?,
            stack_size: options.stack_size,
            ring_stacks: options.ring_stacks,
            event_source: match options.sampling_event {
                SamplingEvent::CpuCycles => EventSource::HwCpuCycles,
                SamplingEvent::CpuClock => EventSource::SwCpuClock,
            },
            regs_mask,
            include_kernel: options.include_kernel,
            inherit_child_processes: options.inherit_child_processes,
        },
    )
}

fn push_sample_callchain(call_chain: SampleCallChain<'_>, stack: &mut Vec<StackFrame>) {
    for (mode, addresses) in call_chain.iter() {
        push_callchain_addresses(mode, addresses, stack);
    }
}

fn push_callchain_addresses(mode: StackMode, addresses: &[u64], stack: &mut Vec<StackFrame>) {
    for (index, &address) in addresses.iter().enumerate() {
        stack.push(if index == 0 {
            StackFrame::InstructionPointer(address, mode)
        } else {
            StackFrame::ReturnAddress(address, mode)
        });
    }
}

/// Normalize sampled addresses and preserve explicit truncation markers.
fn resolve_stack_frame(
    unwinder: &ProcessUnwinder,
    modules: &mut ModuleTable,
    summary: &mut RecordingSummary,
    process_id: i32,
    frame: StackFrame,
) -> FrameRecord {
    let (address, mode) = frame_address(summary, frame);
    if mode == FrameMode::TruncatedStackMarker {
        return FrameRecord::truncated_stack_marker();
    }
    unwinder.resolve_frame(process_id, address, mode, modules)
}

fn frame_address(summary: &mut RecordingSummary, frame: StackFrame) -> (u64, FrameMode) {
    match frame {
        StackFrame::InstructionPointer(address, mode) => (address, frame_mode(mode)),
        StackFrame::ReturnAddress(address, mode) => (address.saturating_sub(1), frame_mode(mode)),
        StackFrame::TruncatedStackMarker => {
            summary.truncated_frame_markers = summary.truncated_frame_markers.saturating_add(1);
            (0, FrameMode::TruncatedStackMarker)
        }
    }
}

fn frame_mode(mode: StackMode) -> FrameMode {
    match mode {
        StackMode::User => FrameMode::User,
        StackMode::Kernel => FrameMode::Kernel,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;
    use crate::stats::SampleErrorKind;
    use crate::test_support::{perf_unavailable, SleepChild, TempDir};
    use perf_event_open::sample::record::comm::Comm;
    use perf_event_open::sample::record::lost::{LostRecords, LostSamples};
    use perf_event_open::sample::record::task::{Exit, Fork};
    use perf_event_open::sample::record::Task;

    #[test]
    fn capture_pacing_rate_limits_counter_reads_and_recovery_sweeps() {
        let now = Instant::now();
        let mut pacing = CapturePacing {
            last_lost_read: Some(now),
            last_recovery_sweep: Some(now),
            recovery_sweep_pending: false,
            lost_read_pending: true,
        };

        assert!(!pacing.should_read_lost_records(DrainMode::Consume));
        pacing.observe_recovery_gap(true);
        assert!(!pacing.should_run_recovery_sweep(DrainMode::Consume));
        assert!(pacing.recovery_sweep_pending);

        pacing.last_lost_read = Some(now - LOST_RECORD_READ_INTERVAL);
        pacing.last_recovery_sweep = Some(now - RECOVERY_SWEEP_INTERVAL);
        assert!(pacing.should_read_lost_records(DrainMode::Consume));
        pacing.observe_recovery_gap(false);
        assert!(pacing.should_run_recovery_sweep(DrainMode::Consume));
        assert!(pacing.recovery_sweep_pending);
        pacing.complete_recovery_sweep();
        assert!(!pacing.recovery_sweep_pending);
    }

    #[test]
    fn capture_pacing_reads_counters_after_ring_records_or_loss_with_a_small_ring() {
        let mut pacing = CapturePacing {
            last_lost_read: Some(Instant::now() - LOST_RECORD_READ_INTERVAL),
            ..CapturePacing::default()
        };
        let mut summary = RecordingSummary::default();

        assert!(!pacing.should_read_lost_records(DrainMode::Consume));
        pacing.observe_ring_records();
        assert!(pacing.should_read_lost_records(DrainMode::Consume));
        record_observed_lost_events(&mut summary, &mut pacing, 0).unwrap();
        pacing.last_lost_read = Some(Instant::now() - LOST_RECORD_READ_INTERVAL);
        assert!(!pacing.should_read_lost_records(DrainMode::Consume));

        // A loss with a ring too small for two maximum-size records keeps
        // every due poll reading.
        record_observed_lost_events(&mut summary, &mut pacing, 7).unwrap();
        pacing.last_lost_read = Some(Instant::now() - LOST_RECORD_READ_INTERVAL);
        assert!(pacing.should_read_lost_records(DrainMode::Consume));
    }

    #[test]
    fn capture_flush_forces_pending_bookkeeping() {
        let now = Instant::now();
        let mut pacing = CapturePacing {
            last_lost_read: Some(now),
            last_recovery_sweep: Some(now),
            recovery_sweep_pending: true,
            lost_read_pending: false,
        };

        assert!(pacing.should_read_lost_records(DrainMode::Flush));
        pacing.observe_recovery_gap(false);
        assert!(pacing.should_run_recovery_sweep(DrainMode::Flush));
        assert!(DrainMode::Flush.opens_new_perf_events());
        assert!(!DrainMode::Final.opens_new_perf_events());
        assert!(pacing.recovery_sweep_pending);
        pacing.complete_recovery_sweep();
        assert!(!pacing.recovery_sweep_pending);
    }

    #[test]
    fn forced_recount_schedules_recovery_for_loss_retired_during_replay() {
        let now = Instant::now();
        let mut pacing = CapturePacing {
            last_lost_read: Some(now),
            last_recovery_sweep: Some(now),
            recovery_sweep_pending: false,
            lost_read_pending: false,
        };
        let mut summary = RecordingSummary::default();

        record_observed_lost_events(&mut summary, &mut pacing, 0).unwrap();
        assert!(!pacing.should_run_recovery_sweep(DrainMode::Final));

        record_observed_lost_events(&mut summary, &mut pacing, 7).unwrap();
        assert_eq!(summary.lost_events, 7);
        assert_eq!(summary.lifecycle_gaps, 1);
        assert!(pacing.should_run_recovery_sweep(DrainMode::Final));
    }

    #[test]
    fn failed_recovery_attempt_keeps_the_gap_pending() {
        let mut pacing = CapturePacing::default();
        pacing.observe_recovery_gap(true);

        assert!(pacing.should_run_recovery_sweep(DrainMode::Consume));
        assert!(pacing.recovery_sweep_pending);
        assert!(!pacing.should_run_recovery_sweep(DrainMode::Consume));
        assert!(pacing.should_run_recovery_sweep(DrainMode::Flush));
        assert!(pacing.recovery_sweep_pending);
    }

    #[test]
    fn untracked_process_metadata_is_not_active() {
        let pid = i32::MAX;
        let mut processes = ProcessTable::default();
        let state = processes.state_mut(pid);
        state.unwinder = Some(ProcessUnwinder::default());
        state.image = Some(ProcessImageIdentity {
            device: 1,
            inode: 2,
        });
        state.python_perf_support = Some(false);
        state.python_runtime = true;

        assert!(!processes.is_tracked(pid));
        assert!(processes.tracked_pids().is_empty());
        assert!(processes.dead_or_reused_pids().unwrap().is_empty());
        assert_eq!(processes.tracked_process_is_stale(pid).unwrap(), None);
        assert!(!processes
            .process_is_active(crate::Pid::new(pid).unwrap())
            .unwrap());
        assert!(!processes.has_active_processes_except(0).unwrap());
        assert_eq!(
            processes.activity(crate::Pid::new(pid).unwrap()).unwrap(),
            (false, 0)
        );
    }

    #[test]
    fn tracked_process_queries_follow_liveness() {
        let live_pid = i32::try_from(std::process::id()).expect("current PID fits in i32");
        let missing_pid = i32::MAX;
        let mut processes = ProcessTable::default();

        processes.ensure_tracked(live_pid);
        processes.ensure_tracked(missing_pid);

        assert!(processes.is_tracked(live_pid));
        assert!(processes.is_tracked(missing_pid));
        let mut tracked = processes.tracked_pids();
        tracked.sort_unstable();
        assert_eq!(tracked, [live_pid, missing_pid]);
        assert_eq!(
            processes.tracked_process_is_stale(live_pid).unwrap(),
            Some(false)
        );
        assert_eq!(
            processes.tracked_process_is_stale(missing_pid).unwrap(),
            Some(true)
        );
        assert!(processes
            .process_is_active(crate::Pid::new(live_pid).unwrap())
            .unwrap());
        assert!(!processes
            .process_is_active(crate::Pid::new(missing_pid).unwrap())
            .unwrap());
        assert!(processes.has_active_processes_except(missing_pid).unwrap());
        assert!(!processes.has_active_processes_except(live_pid).unwrap());
        assert_eq!(
            processes
                .activity(crate::Pid::new(live_pid).unwrap())
                .unwrap(),
            (true, 1)
        );
        assert_eq!(
            processes
                .activity(crate::Pid::new(missing_pid).unwrap())
                .unwrap(),
            (false, 1)
        );
        assert_eq!(processes.dead_or_reused_pids().unwrap(), [missing_pid]);
        processes.states.remove(&missing_pid);
        assert_eq!(
            processes
                .activity(crate::Pid::new(missing_pid).unwrap())
                .unwrap(),
            (false, 1)
        );
    }

    #[test]
    fn batched_pidfd_poll_associates_exit_with_the_right_process() {
        let mut exited = SleepChild::spawn();
        let live = SleepChild::spawn();
        let exited_pid = exited.pid_i32();
        let live_pid = live.pid_i32();
        let mut processes = ProcessTable::default();
        processes.ensure_tracked(exited_pid);
        processes.ensure_tracked(live_pid);

        crate::process::Process::open(crate::Pid::new(exited_pid).unwrap())
            .unwrap()
            .kill()
            .unwrap();
        exited
            .wait_timeout(Duration::from_secs(2))
            .unwrap()
            .expect("child exits");

        assert_eq!(processes.dead_or_reused_pids().unwrap(), [exited_pid]);
        assert!(processes
            .process_is_active(crate::Pid::new(live_pid).unwrap())
            .unwrap());
    }

    #[test]
    fn default_attach_accepts_process_with_non_utf8_name() {
        let child = SleepChild::spawn_named(c"sl\xffeep");
        let recorder = match Recorder::builder(SampleRate::hz(1).unwrap()).attach_writer(
            crate::Pid::try_from(child.pid_u32()).expect("child pid is valid"),
            Vec::new(),
        ) {
            Ok(recorder) => recorder,
            Err(err) if perf_unavailable(&err) => {
                return;
            }
            Err(err) => panic!("attach recorder: {err}"),
        };
        recorder.finish().expect("finish recording");
    }

    #[test]
    fn reopening_the_same_process_is_idempotent() {
        let child = SleepChild::spawn();
        let temp = TempDir::new("duplicate-open");
        let spool = crate::spool::Spool::retained(
            std::fs::File::create(temp.path().join("profile.stackpulse")).unwrap(),
        )
        .unwrap();
        let mut recorder = match Recorder::builder(SampleRate::hz(1).unwrap()).attach(
            crate::Pid::try_from(child.pid_u32()).expect("child pid is valid"),
            spool,
        ) {
            Ok(recorder) => recorder,
            Err(err) if perf_unavailable(&err) => {
                return;
            }
            Err(err) => panic!("attach recorder: {err}"),
        };
        let before = recorder.perf.resource_counts();

        recorder
            .attach_process(
                crate::Pid::try_from(child.pid_u32()).expect("child pid is valid"),
                AttachMode::StopWhileAttaching,
            )
            .expect("repeat process attachment");

        assert_eq!(recorder.perf.resource_counts(), before);

        let mut reader = recorder.take_reader().expect("create live reader");
        let crate::spool::ReadStatus::Batch(_) =
            reader.poll(Duration::ZERO).expect("poll initial batch")
        else {
            panic!("initial batch is available");
        };
        let error = recorder
            .take_reader()
            .expect_err("a recorder creates one live reader");
        assert_eq!(error.kind(), crate::ErrorKind::InvalidInput);
    }

    #[test]
    fn leader_exit_retires_thread_without_deactivating_process_modules() {
        let pid = std::process::id();
        let pid_i32 = i32::try_from(pid).unwrap();
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut module = test_module(0x1000, 0x2000);
        module.set_pid(crate::Pid::new(pid_i32).unwrap());
        modules.intern_module(module, &mut writer).unwrap();

        {
            let mut ctx = EventContext {
                modules: &mut modules,
                processes: &mut processes,
                writer: &mut writer,
                summary: &mut summary,
                stack_scratch: &mut stack_scratch,
                callchain_scratch: &mut callchain_scratch,
                lifecycle_actions: &mut lifecycle_actions,
                inherit_child_processes: false,
            };
            handle_non_sample_record(
                123,
                Priv::User,
                Record::Exit(Box::new(Exit {
                    record_id: None,
                    task: Task { pid, tid: pid },
                    parent_task: Task { pid: 1, tid: 1 },
                    time: 123,
                })),
                &mut ctx,
            )
            .unwrap();
        }

        assert!(matches!(
            lifecycle_actions.as_slice(),
            [LifecycleAction::ThreadExit { tid, .. }] if *tid == pid
        ));
        assert!(modules
            .resolve_frame(pid_i32, 0x1800, FrameMode::User)
            .module_id
            .is_some());
    }

    #[test]
    fn reused_tid_actions_preserve_exit_then_fork_order() {
        let pid = std::process::id();
        let tid = pid.saturating_add(1);
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: false,
        };

        handle_non_sample_record(
            100,
            Priv::User,
            Record::Exit(Box::new(Exit {
                record_id: None,
                task: Task { pid, tid },
                parent_task: Task { pid: 1, tid: 1 },
                time: 100,
            })),
            &mut ctx,
        )
        .unwrap();
        handle_non_sample_record(
            101,
            Priv::User,
            Record::Fork(Box::new(Fork {
                record_id: None,
                task: Task { pid, tid },
                parent_task: Task { pid, tid: pid },
                time: 101,
            })),
            &mut ctx,
        )
        .unwrap();

        assert_eq!(
            lifecycle_actions,
            [
                LifecycleAction::ThreadExit {
                    tid,
                    pid,
                    timestamp_ns: 100,
                },
                LifecycleAction::ThreadFork {
                    tid,
                    pid,
                    parent_tid: pid,
                },
            ]
        );
    }

    #[test]
    fn ring_lost_record_is_not_counted_twice() {
        let pid = i32::try_from(std::process::id()).unwrap();
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut module = test_module(0x1000, 0x2000);
        module.set_pid(crate::Pid::new(pid).unwrap());
        modules.intern_module(module, &mut writer).unwrap();

        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: false,
        };
        handle_non_sample_record(
            123,
            Priv::User,
            Record::LostRecords(Box::new(LostRecords {
                record_id: None,
                id: 99,
                lost_records: 7,
            })),
            &mut ctx,
        )
        .unwrap();
        handle_non_sample_record(
            124,
            Priv::User,
            Record::LostSamples(Box::new(LostSamples {
                record_id: None,
                lost_samples: 11,
            })),
            &mut ctx,
        )
        .unwrap();

        assert_eq!(summary.lost_events, 11);
        assert_eq!(summary.lifecycle_gaps, 0);
        assert!(modules
            .resolve_frame(pid, 0x1800, FrameMode::User)
            .module_id
            .is_some());
    }

    #[test]
    fn authoritative_loss_advances_loss_and_recovery_once() {
        let mut summary = RecordingSummary::default();

        record_lost_events(&mut summary, 0).unwrap();
        assert_eq!((summary.lost_events, summary.lifecycle_gaps), (0, 0));

        record_lost_events(&mut summary, 7).unwrap();
        assert_eq!((summary.lost_events, summary.lifecycle_gaps), (7, 1));

        summary.lost_events = u64::MAX;
        assert_eq!(
            record_lost_events(&mut summary, 1).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn empty_maps_snapshot_cannot_replace_live_process_modules() {
        assert_eq!(executable_modules_from_maps(42, "").count(), 0);
        assert_eq!(
            executable_modules_from_maps(42, "1000-2000 r-xp 00000000 00:00 0\n").count(),
            0
        );
        assert_eq!(
            executable_modules_from_maps(42, "1000-2000 r-xp 00000000 08:01 42 /tmp/lib.so\n")
                .count(),
            1
        );
    }

    #[test]
    fn unchanged_process_reconciliation_preserves_module_generation() {
        let pid = std::process::id();
        let pid_i32 = i32::try_from(pid).unwrap();
        let maps = std::fs::read(format!("/proc/{pid}/maps")).unwrap();
        let snapshot: Vec<_> = executable_modules_from_maps(pid, &maps).collect();
        let probe_address = snapshot.first().expect("executable mapping").start;
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        register_existing_modules(snapshot, &mut modules, &mut processes, &mut writer).unwrap();
        let module_id = modules
            .resolve_frame(pid_i32, probe_address, FrameMode::User)
            .module_id
            .expect("registered mapping");
        processes.ensure_tracked(pid_i32);
        processes.state_mut(pid_i32).image = Some(read_process_image_identity(pid).unwrap());

        assert!(
            reconcile_process_image(pid, 123, &mut modules, &mut processes, &mut writer,).unwrap()
        );
        assert_eq!(
            modules
                .resolve_frame(pid_i32, probe_address, FrameMode::User)
                .module_id,
            Some(module_id)
        );
    }

    #[test]
    fn ordinary_leader_comm_does_not_create_an_exec_epoch() {
        let pid_u32 = std::process::id();
        let pid = i32::try_from(pid_u32).unwrap();
        let identity = read_process_image_identity(pid_u32).unwrap();
        let current_comm = read_process_comm(pid_u32).unwrap();
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        processes.state_mut(pid).image = Some(identity);
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut module = test_module(0x1000, 0x2000);
        module.set_pid(crate::Pid::new(pid).unwrap());
        let module_id = modules.intern_module(module, &mut writer).unwrap();

        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: false,
        };
        handle_non_sample_record(
            123,
            Priv::User,
            Record::Comm(Box::new(Comm {
                record_id: None,
                by_execve: false,
                task: Task {
                    pid: pid_u32,
                    tid: pid_u32,
                },
                comm: std::ffi::CString::new(current_comm).unwrap(),
            })),
            &mut ctx,
        )
        .unwrap();

        assert_eq!(
            modules
                .resolve_frame(pid, 0x1800, FrameMode::User)
                .module_id,
            Some(module_id)
        );
    }

    #[test]
    fn fork_inherits_event_time_image_and_later_comm_detects_exec() {
        let child_pid_u32 = std::process::id();
        let child_pid = i32::try_from(child_pid_u32).unwrap();
        let parent_pid = 1;
        let inherited_identity = ProcessImageIdentity {
            device: u64::MAX,
            inode: u64::MAX,
        };
        let current_comm = read_process_comm(child_pid_u32).unwrap();
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        processes.state_mut(parent_pid).image = Some(inherited_identity);
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut module = test_module(0x1000, 0x2000);
        module.set_pid(crate::Pid::new(parent_pid).unwrap());
        modules.intern_module(module, &mut writer).unwrap();

        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: true,
        };
        handle_non_sample_record(
            100,
            Priv::User,
            Record::Fork(Box::new(Fork {
                record_id: None,
                task: Task {
                    pid: child_pid_u32,
                    tid: child_pid_u32,
                },
                parent_task: Task { pid: 1, tid: 1 },
                time: 100,
            })),
            &mut ctx,
        )
        .unwrap();

        assert_eq!(
            ctx.processes
                .states
                .get(&child_pid)
                .and_then(|state| state.image.as_ref()),
            Some(&inherited_identity)
        );
        assert!(ctx
            .processes
            .states
            .get(&child_pid)
            .is_some_and(|state| state.process.is_some()));
        assert!(ctx
            .modules
            .resolve_frame(child_pid, 0x1800, FrameMode::User)
            .module_id
            .is_some());

        handle_non_sample_record(
            101,
            Priv::User,
            Record::Comm(Box::new(Comm {
                record_id: None,
                by_execve: false,
                task: Task {
                    pid: child_pid_u32,
                    tid: child_pid_u32,
                },
                comm: std::ffi::CString::new(current_comm).unwrap(),
            })),
            &mut ctx,
        )
        .unwrap();

        assert!(ctx
            .modules
            .resolve_frame(child_pid, 0x1800, FrameMode::User)
            .module_id
            .is_none());
    }

    #[test]
    fn uncovered_pc_refresh_is_once_per_page() {
        let mut unwinder = ProcessUnwinder::default();
        let page_size = crate::elf::system_page_size();

        assert!(unwinder.should_refresh_for_uncovered_pc(page_size + 1));
        assert!(!unwinder.should_refresh_for_uncovered_pc(page_size + 2));
        assert!(unwinder.should_refresh_for_uncovered_pc(page_size * 2));
    }

    #[test]
    fn uncovered_user_sample_ip_refreshes_without_unwind_registers() {
        let pid_u32 = std::process::id();
        let pid = i32::try_from(pid_u32).unwrap();
        let pc = uncovered_user_sample_ip_refreshes_without_unwind_registers as *const () as u64;
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: false,
        };
        refresh_maps_for_uncovered_user_pc(
            &mut ctx,
            PreparedSampleMeta {
                timestamp_ns: 0,
                pid,
                tid: u64::from(pid_u32),
            },
            Priv::User,
            StackInput {
                code_addr: Some(pc),
                user_regs: None,
                user_stack: None,
            },
        )
        .unwrap();

        assert!(ctx.modules.covers_user_pc(pid, pc));
    }

    struct SwitchWriter {
        fail: Rc<Cell<bool>>,
    }

    impl io::Write for SwitchWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if self.fail.get() {
                Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "synthetic missing spool sink",
                ))
            } else {
                Ok(buffer.len())
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[derive(Default)]
    struct HeaderOnlyWriter {
        writes: usize,
    }

    impl io::Write for HeaderOnlyWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if self.writes >= 3 {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "synthetic missing spool sink",
                ));
            }
            self.writes += 1;
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn attach_does_not_classify_writer_not_found_as_target_gone() {
        let result = Recorder::attach_with_writer(
            crate::Pid::try_from(std::process::id()).expect("current PID is valid"),
            HeaderOnlyWriter::default(),
            AttachMode::Running,
            RecorderOptions::new(SampleRate::hz(1).expect("one hertz is valid")),
        );
        let error = match result {
            Err(error) if perf_unavailable(&error) => {
                return;
            }
            Err(error) => error,
            Ok(_) => panic!("writer should reject the first module record"),
        };

        assert_eq!(error.kind(), crate::ErrorKind::Io);
        assert_eq!(error.to_string(), "synthetic missing spool sink");
    }

    #[test]
    fn map_refresh_does_not_mistake_writer_not_found_for_process_exit() {
        let pid_u32 = std::process::id();
        let pid = i32::try_from(pid_u32).unwrap();
        let pc = map_refresh_does_not_mistake_writer_not_found_for_process_exit as *const () as u64;
        let fail = Rc::new(Cell::new(false));
        let mut writer = PerfSpoolWriter::from_writer(
            SwitchWriter {
                fail: Rc::clone(&fail),
            },
            0,
            0,
        )
        .unwrap();
        fail.set(true);
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: false,
        };
        let error = refresh_maps_for_uncovered_user_pc(
            &mut ctx,
            PreparedSampleMeta {
                timestamp_ns: 0,
                pid,
                tid: u64::from(pid_u32),
            },
            Priv::User,
            StackInput {
                code_addr: Some(pc),
                user_regs: None,
                user_stack: None,
            },
        )
        .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(error.to_string(), "synthetic missing spool sink");
    }

    #[test]
    fn hypervisor_sample_ip_does_not_refresh_user_maps() {
        let pid_u32 = std::process::id();
        let pid = i32::try_from(pid_u32).unwrap();
        let pc = hypervisor_sample_ip_does_not_refresh_user_maps as *const () as u64;
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: false,
        };
        refresh_maps_for_uncovered_user_pc(
            &mut ctx,
            PreparedSampleMeta {
                timestamp_ns: 0,
                pid,
                tid: u64::from(pid_u32),
            },
            Priv::Hv,
            StackInput {
                code_addr: Some(pc),
                user_regs: None,
                user_stack: None,
            },
        )
        .unwrap();

        assert!(!ctx.modules.covers_user_pc(pid, pc));
    }

    #[test]
    fn forked_unwinder_resets_refresh_cache() {
        let mut unwinder = ProcessUnwinder::default();
        assert!(unwinder.should_refresh_for_uncovered_pc(0x3000));

        let mut inherited = unwinder.inherit_for_fork();

        assert!(inherited.should_refresh_for_uncovered_pc(0x3000));
    }

    #[test]
    fn recovery_sweep_keeps_non_dumpable_process_modules() {
        let child = SleepChild::spawn_non_dumpable();
        let (pid, pid_i32) = (child.pid_u32(), child.pid_i32());
        if read_existing_maps(pid).is_ok() {
            return; // Privileged enough to read non-dumpable processes.
        }
        let pc = recovery_sweep_keeps_non_dumpable_process_modules as *const () as u64;
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
        // The forked child still runs this test binary's mappings.
        let maps = read_existing_maps(std::process::id()).unwrap();
        register_existing_maps_snapshot(pid, &maps, &mut modules, &mut processes, &mut writer)
            .unwrap();
        processes.ensure_tracked(pid_i32);
        processes.capture_image(pid_i32);

        assert!(
            reconcile_process_image(pid, 0, &mut modules, &mut processes, &mut writer).unwrap()
        );
        assert!(modules.covers_user_pc(pid_i32, pc));
    }

    fn test_module(start: u64, end: u64) -> ModuleRecord {
        ModuleRecord {
            jit_symbols: None,
            id: 0,
            owner: ModuleOwner::Process(crate::Pid::new(7).unwrap()),
            start,
            end,
            file_offset: 0,
            inode: 0,
            device_major: 0,
            device_minor: 0,
            inode_generation: 0,
            path: std::path::Path::new("/tmp/libtest.so").into(),
        }
    }

    #[test]
    fn excluded_kernel_records_never_reach_unwinding() {
        for (privilege, kernel_enabled) in [
            (Priv::Kernel, false),
            (Priv::GuestKernel, false),
            (Priv::Kernel, true),
        ] {
            let mut modules = ModuleTable::default();
            let mut processes = ProcessTable::default();
            let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).unwrap();
            let mut summary = RecordingSummary {
                kernel_enabled,
                ..RecordingSummary::default()
            };
            let mut stack_scratch = Vec::new();
            let mut callchain_scratch = Vec::new();
            let mut lifecycle_actions = Vec::new();
            let sample = SampleView {
                task: Some((7, 8)),
                timestamp_ns: Some(42),
                code_addr: Some(0xffff_ffff_8100_0000),
                user_regs: Some(&[]),
                user_stack: Some(&[0_u8; 8]),
                call_chain: SampleCallChain::None,
            };
            let prepared = prepare_sample_view(&mut summary, sample, privilege).unwrap();
            let mut ctx = EventContext {
                modules: &mut modules,
                processes: &mut processes,
                writer: &mut writer,
                summary: &mut summary,
                stack_scratch: &mut stack_scratch,
                callchain_scratch: &mut callchain_scratch,
                lifecycle_actions: &mut lifecycle_actions,
                inherit_child_processes: false,
            };
            finish_prepared_event(prepared, &mut ctx).unwrap();
            assert_eq!(processes.states.is_empty(), !kernel_enabled);
            assert_eq!(summary.sample_events, 1);
            assert_eq!(summary.samples, u64::from(kernel_enabled));
            assert_eq!(summary.excluded_kernel_samples, u64::from(!kernel_enabled));
            assert_eq!(summary.truncated_frame_markers, 0);
            assert_eq!(
                summary
                    .error_stats
                    .count(SampleErrorKind::NativeRegisterCapture),
                u64::from(kernel_enabled)
            );
        }
    }

    #[test]
    fn sample_prepare_defers_unwind_until_finish() {
        let mut modules = ModuleTable::default();
        let mut processes = ProcessTable::default();
        let mut writer = PerfSpoolWriter::from_writer(Vec::new(), 0, 0).expect("spool writer");
        let mut summary = RecordingSummary::default();
        let mut stack_scratch = Vec::new();
        let mut callchain_scratch = Vec::new();
        let mut lifecycle_actions = Vec::new();
        let user_stack = [0_u8; 8];
        let chains = vec![CallChain::User(vec![0x1000, 0x2000])];
        let sample = SampleView {
            task: Some((7, 8)),
            timestamp_ns: Some(42),
            code_addr: None,
            user_regs: Some(&[]),
            user_stack: Some(&user_stack),
            call_chain: SampleCallChain::Owned(&chains),
        };
        let prepared =
            prepare_sample_view(&mut summary, sample, Priv::User).expect("prepared sample");

        assert!(processes.states.is_empty());
        assert_eq!(summary.sample_events, 1);
        assert_eq!(
            summary
                .error_stats
                .count(SampleErrorKind::NativeRegisterCapture),
            0
        );

        let mut ctx = EventContext {
            modules: &mut modules,
            processes: &mut processes,
            writer: &mut writer,
            summary: &mut summary,
            stack_scratch: &mut stack_scratch,
            callchain_scratch: &mut callchain_scratch,
            lifecycle_actions: &mut lifecycle_actions,
            inherit_child_processes: false,
        };
        finish_prepared_event(prepared, &mut ctx).expect("finish sample");

        assert!(processes
            .states
            .get(&7)
            .is_some_and(|state| state.unwinder.is_some()));
        assert_eq!(
            summary
                .error_stats
                .count(SampleErrorKind::NativeRegisterCapture),
            1
        );
    }

    #[test]
    fn rejected_sample_metadata_updates_exact_counters() {
        for (task, timestamp, expected) in [
            (None, Some(1), (1, 1, 0, 0, 0)),
            (Some((u32::MAX, 1)), Some(1), (1, 1, 0, 0, 0)),
            (Some((1, u32::MAX)), Some(1), (1, 0, 1, 0, 0)),
            (Some((1, 0)), Some(1), (1, 0, 0, 1, 0)),
            (Some((1, 1)), None, (1, 0, 0, 0, 1)),
        ] {
            let mut summary = RecordingSummary::default();
            assert!(prepare_sample_meta(&mut summary, task, timestamp).is_none());
            assert_eq!(
                (
                    summary.sample_events,
                    summary.missing_pid_samples,
                    summary.missing_tid_samples,
                    summary.idle_tid_samples,
                    summary.missing_timestamp_samples,
                ),
                expected
            );
        }
    }

    #[test]
    fn resolve_stack_frame_preserves_truncated_stack_marker() {
        let mut modules = ModuleTable::default();
        let mut summary = RecordingSummary::default();

        let frame = resolve_stack_frame(
            &ProcessUnwinder::default(),
            &mut modules,
            &mut summary,
            123,
            StackFrame::TruncatedStackMarker,
        );

        assert!(frame.is_truncated_stack_marker());
        assert_eq!(summary.truncated_frame_markers, 1);
    }

    #[test]
    fn resolve_stack_frame_only_counts_explicit_truncated_marker() {
        let mut modules = ModuleTable::default();
        let mut summary = RecordingSummary::default();

        let frame = resolve_stack_frame(
            &ProcessUnwinder::default(),
            &mut modules,
            &mut summary,
            123,
            StackFrame::InstructionPointer(0x1000, StackMode::User),
        );

        assert!(!frame.is_truncated_stack_marker());
        assert_eq!(summary.truncated_frame_markers, 0);
    }

    #[test]
    fn bench_replay_live_perf_ring_records_smoke() {
        let fixture = live_perf_sample_bench_fixture();
        let checksum = bench_replay_live_perf_ring_records(&fixture, 1)
            .expect("replay synthetic ring records");

        assert!(checksum > 0);
    }

    #[test]
    fn bench_perf_ring_lifecycle_refills_wrapped_rings() {
        let fixture = live_perf_sample_bench_fixture();
        for ring_count in [1, 4, 64] {
            let consumed = bench_perf_ring_record_lifecycle(&fixture, ring_count, 2)
                .expect("consume synthetic mmap ring records");
            assert_eq!(consumed, fixture.sample_count() * 2);
        }
        for ring_count in [0, fixture.sample_count() + 1] {
            assert_eq!(
                bench_perf_ring_record_lifecycle(&fixture, ring_count, 1)
                    .expect_err("reject invalid ring count")
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn each_callchain_context_starts_with_an_instruction_pointer() {
        let mut stack = Vec::new();

        push_callchain_addresses(StackMode::Kernel, &[0xffff_1000, 0xffff_2000], &mut stack);
        push_callchain_addresses(StackMode::User, &[0x1000, 0x2000], &mut stack);

        assert_eq!(
            stack,
            vec![
                StackFrame::InstructionPointer(0xffff_1000, StackMode::Kernel),
                StackFrame::ReturnAddress(0xffff_2000, StackMode::Kernel),
                StackFrame::InstructionPointer(0x1000, StackMode::User),
                StackFrame::ReturnAddress(0x2000, StackMode::User),
            ]
        );
    }

    #[test]
    fn resolving_multisegment_callchain_preserves_context_heads() {
        let mut stack = Vec::new();
        push_callchain_addresses(StackMode::Kernel, &[0xffff_1000, 0xffff_2000], &mut stack);
        push_callchain_addresses(StackMode::User, &[0x1000, 0x2000], &mut stack);
        let mut modules = ModuleTable::default();
        let mut summary = RecordingSummary::default();

        let frames: Vec<_> = stack
            .into_iter()
            .map(|frame| {
                resolve_stack_frame(
                    &ProcessUnwinder::default(),
                    &mut modules,
                    &mut summary,
                    7,
                    frame,
                )
            })
            .collect();

        assert_eq!(frames[0].abs_ip, 0xffff_1000);
        assert_eq!(frames[1].abs_ip, 0xffff_1fff);
        assert_eq!(frames[2].abs_ip, 0x1000);
        assert_eq!(frames[3].abs_ip, 0x1fff);
    }

    #[test]
    fn cmdline_detects_python_x_perf_flag() {
        assert!(cmdline_has_python_perf_support(
            b"python3\0-X\0perf\0app.py\0"
        ));
        assert!(cmdline_has_python_perf_support(
            b"python3\0-X\0perf,jit\0app.py\0"
        ));
        assert!(cmdline_has_python_perf_support(
            b"python3\0-Xperf\0app.py\0"
        ));
        assert!(!cmdline_has_python_perf_support(
            b"python3\0-X\0dev\0app.py\0"
        ));
    }

    #[test]
    fn forked_python_runtime_child_gets_runtime_marker() {
        let path = std::env::temp_dir().join(format!(
            "stackpulse-forked-python-runtime-{}.spool",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let mut writer = PerfSpoolWriter::create(&path, 123, 10).unwrap();
        let mut processes = ProcessTable::default();
        processes.state_mut(7).python_runtime = true;

        if processes.states[&7].python_runtime {
            mark_python_runtime_process(&mut processes, &mut writer, 456, 8).unwrap();
        }
        writer.flush().unwrap();
        drop(writer);

        let reader = crate::spool::Snapshot::open(&path).unwrap();
        let _ = std::fs::remove_file(path);
        assert!(processes.states[&8].python_runtime);
        let [runtime] = reader.python_runtime_records() else {
            panic!("expected one Python-runtime record");
        };
        assert_eq!(runtime.timestamp_ns, 456);
        assert_eq!(runtime.process_id.get(), 8);
        assert!(runtime.is_python_runtime);
    }
}

#[cfg(test)]
mod recording_lifecycle_tests {
    use super::*;
    use crate::test_support::TempDir;
    use perf_event_open::sample::record::task::Exit;
    use perf_event_open::sample::record::Task;

    fn empty_recorder<W: io::Write>(output: W) -> Recorder<W> {
        let origin = crate::spool::ClockOrigin::capture().unwrap();
        let metadata = RecordingMetadata::new(&RecorderOptions::default(), origin).unwrap();
        let writer = PerfSpoolWriter::from_writer_with_origin(
            output,
            0,
            metadata.nominal_interval.as_nanos() as u64,
            Some(origin),
        )
        .unwrap();
        let perf = perf_group::PerfGroup::new(PerfGroupOptions {
            frequency: 1,
            stack_size: 0,
            ring_stacks: 0,
            event_source: EventSource::SwCpuClock,
            regs_mask: 0,
            include_kernel: false,
            inherit_child_processes: false,
        })
        .unwrap();
        Recorder::finish_attach(
            ProcessHandle::open(crate::Pid::try_from(std::process::id()).unwrap()),
            AttachMode::OnExec,
            perf,
            writer,
            metadata,
        )
        .unwrap()
    }

    #[test]
    fn periodic_reconciliation_preserves_process_tracking() {
        let child = crate::test_support::SleepChild::spawn();
        let pid = crate::Pid::new(child.pid_i32()).unwrap();
        let mut recorder = empty_recorder(Vec::new());
        recorder.root_pid = pid;
        recorder.processes = ProcessTable::default();
        recorder.processes.ensure_tracked(pid.get());
        recorder.processes.state_mut(std::process::id() as i32);
        recorder.last_reconcile = Instant::now() - Duration::from_secs(1);
        let previous_reconcile = recorder.last_reconcile;

        let summary = recorder.poll(Duration::ZERO).unwrap();
        assert!(recorder.last_reconcile > previous_reconcile);
        assert!(summary.root_active());
        assert_eq!(summary.active_processes(), 1);
        assert!(!recorder.processes.is_tracked(std::process::id() as i32));

        let other = crate::test_support::SleepChild::spawn();
        recorder.processes.ensure_tracked(other.pid_i32());
        drop(child);
        let summary = recorder.poll(Duration::ZERO).unwrap();
        assert!(!summary.root_active());
        assert_eq!(summary.active_processes(), 1);

        drop(other);
        let summary = recorder.poll(Duration::ZERO).unwrap();
        assert!(!summary.root_active());
        assert_eq!(summary.active_processes(), 0);
    }

    #[test]
    fn gone_process_waits_one_drain_for_its_events() {
        let child = crate::test_support::SleepChild::spawn();
        let pid = child.pid_i32();
        let mut recorder = empty_recorder(Vec::new());
        recorder.processes.ensure_tracked(pid);
        drop(child);
        let exit = |timestamp_ns| PreparedEvent::Record {
            timestamp_ns,
            privilege: Priv::User,
            record: Record::Exit(Box::new(Exit {
                record_id: None,
                task: Task {
                    pid: pid as u32,
                    tid: pid as u32,
                },
                parent_task: Task { pid: 1, tid: 1 },
                time: timestamp_ns,
            })),
        };

        recorder.event_sorter.push_next_round(3, 10, exit(10));
        recorder.poll(Duration::ZERO).unwrap();
        assert!(recorder.processes.is_tracked(pid));

        recorder.event_sorter.push_next_round(3, 20, exit(20));
        recorder.poll(Duration::ZERO).unwrap();
        assert!(!recorder.processes.states.contains_key(&pid));
    }

    #[test]
    fn reader_observes_finish_and_abandoned_recording() {
        for finish in [false, true] {
            let dir = TempDir::new("recorder-completion");
            let file = std::fs::File::create(dir.path().join("capture")).unwrap();
            let mut recorder =
                empty_recorder(crate::spool::Spool::retained(file).unwrap().into_writer());
            let mut reader = recorder.take_reader().unwrap();
            assert!(recorder.take_reader().is_err());
            assert!(reader.started_at().is_some());
            assert_eq!(reader.nominal_interval(), Some(Duration::from_millis(1)));
            if finish {
                recorder.finish().unwrap();
            } else {
                drop(recorder);
            }
            assert!(matches!(
                reader.poll(Duration::ZERO).unwrap(),
                crate::spool::ReadStatus::Batch(_)
            ));
            if finish {
                assert!(matches!(
                    reader.poll(Duration::ZERO).unwrap(),
                    crate::spool::ReadStatus::Finished(_)
                ));
            } else {
                assert!(reader.poll(Duration::ZERO).is_err());
            }
        }
    }

    #[test]
    fn finish_error_preserves_final_counters_and_primary_failure() {
        struct FailingFlush;
        impl io::Write for FailingFlush {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("flush refused"))
            }
        }
        let mut recorder = empty_recorder(FailingFlush);
        recorder.summary.samples = 17;
        let error = recorder.finish().unwrap_err();
        assert_eq!(error.summary().samples, 17);
        assert_eq!(error.to_string(), "flush refused");
    }
}
