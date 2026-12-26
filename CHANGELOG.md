# Changelog

## Unreleased

## 0.12.5 - 2026-12-26

### Changed

- Skip hash lookups when a stack node immediately follows its parent in the spool. Stack IDs and the spool format stay the same.

## 0.12.4 - 2026-12-26

### Changed

- Reuse common caller frames and decode live spool records in one pass.
- Reduce work when reading process mappings, opening perf counters and unwinding x86-64 stacks.
- Reuse JIT descriptor lookups across mappings of the same image. Index recorded JIT symbol ranges and share names across frames.
- Limit initial symbolizer allocations when a live reader has already seen many frames.
- Use `framehop-stackpulse` 0.17.3, `stackpulse-jit` 0.1.2 and `wholesym-stackpulse` 0.2.0. The built-in symbolizer now uses `ruzstd` 0.9.1 for compressed debug information.

## 0.12.3 - 2026-10-07

### Fixed

- Drain perf events after each descendant attachment, reducing sample loss while attaching to large existing process trees.

## 0.12.2 - 2026-09-29

### Fixed

- Keep recordings running when a tracked process becomes non-dumpable, warning and retaining its last known mappings. A privileged exec can still stop kernel sampling of that target.
- Prevent dropping an unstarted `PreparedRecording` from hanging while another prepared child remains suspended.
- Preserve module information for samples queued when a process exits.
- Avoid debug-build panics and leaked image references when a child is discovered before its fork event is processed.
- Close inherited perf event descriptors after their owning tasks and remaining descendants exit.
- Avoid confusing reused PIDs with tracked processes when pidfds are available.
- Recognize exited, unreaped processes when pidfds are unavailable, so recordings do not keep waiting for them.
- Allow attachment and descendant discovery for processes whose command names contain non-UTF-8 bytes.
- Retry attachment with smaller buffers across CPUs when the shared ring-buffer budget is exhausted, down to the minimum capacity.
- Fall back from hardware CPU-cycle sampling to software CPU-clock sampling when the hardware lacks sampling support, including in some virtual machines.
- Reject attachment to a non-leader thread ID with `ErrorKind::InvalidInput`, naming the owning process ID to use.
- Reject a zero `RecorderBuilder::stack_size` with `ErrorKind::InvalidInput` when attaching or preparing a recording, before opening perf events.
- Report execution failures from `PreparedRecording::start` as `ErrorKind::ProcessLaunch`, naming the program and failing any linked `LiveReader`.
- Restore default `SIGPIPE` handling in launched programs, matching `std::process::Command`.
- Unwind AArch64 code built with return-address signing through its DWARF information.
- Preserve AArch64 caller frames when DWARF restores x29 as a general-purpose register.
- Stop x86-64 stacks at DWARF's undefined return address, including thread entry points that also describe saved registers.
- Bound DWARF expression evaluation so looping unwind expressions cannot hang the unwinder.
- Prevent x86-64 unwind panics when corrupt stack data or unwind information causes return-address arithmetic to underflow.
- Preserve exact x86-64 DWARF stack offsets and avoid premature unwinding failures when a saved frame pointer is unreadable.
- Avoid panics when `framehop-stackpulse` unwinds x86-64 PE files with truncated instruction data.
- Recover native unwinding and symbols through a target's chroot or mount namespace when accessible files match the recorded device and inode. This fallback does not cover overlayfs containers.
- Recover native unwinding and symbols for running executables replaced on disk when the original image remains accessible through `/proc/<pid>/exe`.
- Resolve vDSO function names with the built-in backend for recorder-linked live readers when the target's vDSO can be verified against the recorder's. Saved spools remain address-only.
- Keep perf-map symbols containing invalid UTF-8, replacing invalid bytes with U+FFFD instead of discarding the map.

### Changed

- Add target and operation details to attach setup errors, including the CPU for perf failures and relevant permission or ring-buffer limit hints.
- Report `ErrorKind::Unsupported` with the Linux 6.0 requirement when attachment confirms that the kernel lacks `PERF_FORMAT_LOST` support.
- Include record tags and byte offsets in spool record-decoding errors. Recognized unsupported spool versions name the recorded and supported versions while retaining `ErrorKind::CorruptSpool`.
- Log a ptrace-permission warning once per `stackpulse_jit::Registry` when GDB JIT registration reads are denied.
- Require `framehop-stackpulse` 0.17.2 in both `stackpulse` and `stackpulse-jit`.

### Performance

- Reduce symbolization time and memory for recordings with many exited processes sharing the same libraries.
- Speed up DWARF unwinding, especially optimized x86-64 code and mixed native/JIT stacks after many module changes.
- Speed up opening and reading spools with many short-lived processes or loaded modules, and reduce spool size when kernel stacks are recorded alongside frequent user-space mapping changes.
- Reduce recorder CPU and memory use: skip unneeded loss-counter reads when idle, copy less per sample, make mapping changes cheaper, and allocate no unwind cache for child processes that are never sampled.
- Reduce JIT discovery overhead, especially with large libraries or frequent anonymous executable mapping changes.
- Reduce symbolization CPU and memory use: share function names and source paths, store cached stacks compactly, resolve new stacks of known frames faster, and load kernel symbols more cheaply, including on systems that hide kernel symbol addresses.
- Speed up live perf-map updates and lookups for addresses between symbols.
- Speed up gzip-compressed output from the `gecko_profile` example.

## 0.12.1 - 2026-09-20

### Fixed

- Discard and count kernel-mode records when kernel capture is disabled, before using their saved user registers for unwinding.
- Use the registered object's text base consistently across executable sections sharing JIT unwind data.
- Index shared JIT unwind tables with 64-bit addresses when executable sections are more than 4 GiB apart.
- Keep JIT registration updates current across mapping changes, metadata retries, removal, and address reuse without replacing symbol identities during CFI-only refreshes.
- Require `framehop-stackpulse` 0.17.1 to preserve frame-pointer fallback before the first indexed FDE.

### Added

- Publish `stackpulse-jit` 0.1.0 for GDB JIT discovery, symbols, and unwind data without perf dependencies. StackPulse preserves the `stackpulse::jit` API and its existing custom-symbolizer feature behavior.
- Share the JIT overlay assembler fixture through `stackpulse_jit::fixtures`, preserving the StackPulse benchmark import.
- `RecorderBuilder::sampling_event` can select software CPU-clock sampling. Hardware CPU cycles remain the default.

## 0.12.0 - 2026-09-19

### Added

- Record generated function names and recover callers through the GDB JIT interface, including supported LLVM MCJIT workloads. Saved names remain available after code removal, address reuse, and process exit.
- Refresh runtime information when unwinding fails inside known JIT code, then retry the captured stack once if the information changed.
- Add a [JIT recording guide](https://pablogsal.com/stackpulse/stackpulse/docs/index.html#recording-generated-code) with runtime settings, update timing, and measured cost.

### Changed

- Recordings with registered JIT code require an updated reader. Recordings without JIT entries remain compatible with StackPulse 0.11 readers.
- Update `framehop-stackpulse` to 0.17.0 and Gimli to 0.34. Framehop's public DWARF errors now contain Gimli 0.34 errors.
- Update the locked rustls and rustls-webpki patch releases.

### Performance

- Skip repeated JIT checks after confirming that no supported runtime is present. Reuse temporary storage during metadata checks and avoid rescanning executables after unrelated anonymous mapping changes.

## 0.11.1 - 2026-09-07

### Fixed

- `framehop-stackpulse` 0.16.5 treats a zero frame pointer as the end of a fallback walk, so loader entry frames no longer produce a false truncated-stack marker.

## 0.11.0 - 2026-09-06

### Changed

- Breaking API redesign: recorder builders and prepared launches, source-bound samples and stacks, repeatable resolved frames, and identity-bound process handles replace the previous public interfaces without compatibility wrappers.
- Recorder-owned live readers expose published batches, completion and failures. Disposable spools reclaim consumed pages as the linked reader advances.
- Live symbolization sessions manage bounded caller-produced stack values and invalidate them when native or perf-map symbols change.
- Native backends receive paired lookup/result batches, report persistent refresh generations, and borrow retained image handles.
- SPULSE4 records nanosecond sampling intervals, optional monotonic/wall-clock correlation, and native paths preserving operating-system bytes. Earlier spool versions are rejected.
- Python source positions use optional coordinates, and truncated stacks have an explicit frame variant.
- StackPulse now requires `framehop-stackpulse` 0.16.4.

### Fixed

- AArch64 unwinding can recover the stack pointer when a frame-pointer fallback is followed by an SP-relative DWARF rule.
- Frame-pointer fallback diagnostics are tested through the rule cache, including retry after sample-dependent DWARF failures.
- Unwind-cache generation rollover cannot reuse stale rules.
- Adding counters to a paused recording keeps them paused. Terminal writer failures prevent subsequent records, and finish errors retain final recording counters and cleanup sources.

### Performance

- Prepared-stack cache hits avoid symbol resolution; warmed repeated live batches and module clones avoid allocations.
- Recorded modules, module identities, and native mappings share immutable path storage.
- Live sessions reuse mapping-context storage and perf-map paths between batches, including batches introducing new frames.
- Module indexes sort existing entries, stack compaction uses smaller temporary buffers, and inherited threads skip unnecessary counter setup.

## 0.10.2 - 2026-09-05

### Added

- `Tail::discard_consumed` can release filesystem blocks for batches already processed by a recorder-owned tail.

## 0.10.1 - 2026-09-05

### Changed

- StackPulse now maintains its Framehop integration as the separately published `framehop-stackpulse` workspace crate.
- Linux perf samples now capture every x86-64 general-purpose register needed by DWARF CFA expressions.
- Recording summaries report why native unwinding used frame-pointer fallback.

## 0.10.0 - 2026-09-03

### Added

- `Tail` incrementally reads a growing spool into bounded, reusable sample batches. `Symbolizer::update` applies definition and symbol-source changes and reports invalidations for caller-owned prepared-stack caches.
- `Recorder::tail` shares validated image handles with a live reader, and native symbolizer plug-ins receive module-retirement notifications.

### Changed

- `Snapshot` and `Replay` now accept only the current SPULSE3 format.
- CI no longer checks public API compatibility against the previous crates.io release.

## 0.9.0 - 2026-09-01

### Changed

- Linux capture now holds zero-copy ring records until timestamp ordering releases them, uses bounded loss/recovery pacing, and reports the effective per-CPU data-ring capacity.
- Perf rings use a 1 GiB aggregate recorder budget and a 256 MiB per-CPU ceiling. Wakeup watermarks follow the effective budgeted or fallback capacity.
- Forked processes reuse inherited unwind and ELF state. Shared ELF retention is bounded by image count and bytes.
- CI now tests Linux x86-64 and AArch64, Rust 1.88, and every Cargo feature combination.
- CI audits `Cargo.lock`, checks public API compatibility, verifies the packaged crate, and rejects undocumented unsafe blocks and unannotated explicit panics in library code.
- Rustdoc now links tutorials, recipes, reference material, design notes, and the SPULSE format contract. GitHub Pages publishes the generated documentation.
- Perf-map parsing moved to `symbolize::perf_map`; executable module tracking moved to `linux::module_tracking`.
- AArch64 unwinding now strips pointer-authentication bits from recovered return addresses.
- Recording, spool reading, and symbolization now use the `Recorder`, `Snapshot`, `Replay`, and `Symbolizer` APIs. Typed `Pid` and `Tid` values reject invalid identifiers at the boundary, and `Recorder::poll` combines waiting with event draining.
- Native symbolizers now receive batched `NativeLookup` requests. `Symbolizer::resolve` returns borrowed resolved stacks and supports caller-owned stack caching.
- `NativeModule` and `NativeLookup` have public constructors for custom-symbolizer tests, with opaque image identities generated by StackPulse.
- Recording, process management, liveness checks, spool reading, and symbolization return `stackpulse::Result`. `ErrorKind::TargetGone` distinguishes a vanished process while retaining the original OS error.

## 0.8.0 - 2026-08-22

### Added

- Consumers that provide a `native_symbolizer_factory` can omit StackPulse's Wholesym and Tokio dependencies by disabling the default `builtin-wholesym` feature.

### Changed

- `RunningProcess` returns `std::process::ExitStatus` instead of Nix's `WaitStatus`, and StackPulse now uses Nix 0.31 internally.
- Framehop is built without Mach-O and PE unwind support.

## 0.7.1 - 2026-08-20

### Fixed

- Prefer the `PT_LOAD` segment at an executable mapping's starting file offset when resolving ELF image bases for coarse mappings.

## 0.7.0 - 2026-07-30

### Added

- `PerfSpoolReplayReader` validates spool files while retaining definitions instead of every sample, then decodes samples and raw stacks sequentially.
- Replay readers expose recorded frame-module contexts, and `PerfSymbolizer::for_replay` plus its builder and stack methods preserve mapping-generation-aware symbolization.

### Performance

- Sequential replay uses a bounded 8 MiB sample-range index and switches to allocation-free record scanning for any unindexed suffix.

## 0.6.0 - 2026-07-30

### Added

- `PerfSymbolizer::for_each_sample_stack_without_stack_cache` resolves spool-backed frames while retaining frame and symbol caches without retaining a redundant resolved-stack cache.

## 0.5.1 - 2026-07-21

### Fixed

- ELF image-base correlation preserves valid page-rounded executable mapping tails when a following `PT_LOAD` begins in the shared file page, retains mappings made executable with `mprotect`, and rejects ambiguous shared-page heads.
- Empty or overflowing ELF file ranges no longer participate in load-segment correlation, and overflowing module-relative addresses remain unassociated during both recording and spool replay.
- User samples without usable unwind registers can recover missed mappings from their sampled instruction pointer without treating hypervisor or guest addresses as host user addresses.

## 0.5.0 - 2026-07-20

### Changed

- The doc-hidden benchmark API now requires the non-default `bench-support` feature, and benchmark fixtures are generated through the current `SPULSE3` writer instead of a duplicate legacy encoder.
- `PerfSymbolizerBuilder` replaces the combinatorial symbolizer constructors; spool samples and Python-runtime records now use names that match their contents; native source fields are grouped under `SourceLocation`; and `ModuleImageBase` exposes only checked address translation.
- Removed the unused public `Error` wrapper. Internal ELF parsing continues to preserve the affected path and parser source inside an `InvalidData` I/O error.

## 0.4.0 - 2026-07-19

### Fixed

- Launched commands honor their configured `PATH`, stop recording promptly when they exit, and preserve their real exit status.
- Valid user-stack sizes are aligned for perf, unsupported guest sampling is retried without guest events, and sparse CPU identifiers are preserved when sysfs is unavailable.
- Events from multiple rings retain previous-round ordering; lost-event totals include every event, unchanged mappings survive loss recovery, and exited-process event descriptors are retired.
- Mixed kernel/user callchains preserve each context's activation address, and DWARF recording no longer splices in an incompatible perf user callchain.
- Invalid or unusable `.eh_frame_hdr` indexes fall back to Framehop's existing `.eh_frame` index construction instead of losing valid unwind data.
- Perf-map symbols keep their declared ranges, accept perf's ASCII field separators, cover perf's anonymous/no-DSO mapping classes, and no longer override known file-backed modules.
- Kernel symbols use perf's type, ignored-label, and equal-address selection rules in both full and sparse loading.
- Proc-map pathnames remain verbatim, including literal ` (deleted)` suffixes, and pinned frames resolve modules by stable ID rather than vector position.
- Final profile-write failures are reported, unknown Python positions retain their documented sentinel, and Gecko output no longer labels Python frames as JavaScript.

### Changed

- The minimum supported kernel is Linux 6.0; no compatibility path is provided for older kernels.

## 0.3.0 - 2026-07-18

### Fixed

- Perf output rings retain a live poll anchor after their owning task exits, preventing high-frequency samples from waiting on the periodic drain timeout.
- Ring-buffer sizing uses the runtime page size instead of assuming 4 KiB pages.
- Attach success now reports resume failures instead of silently leaving a target stopped.
- Hardware-to-software event fallback is limited to unavailable hardware counters and preserves unrelated OS errors.
- Repeated attachment to the same process generation is idempotent instead of opening duplicate counters.
- Process snapshots verify the leader identity after thread enumeration, closing a PID-reuse race.
- Thread enumeration propagates directory-entry errors instead of returning a partial snapshot.

### Changed

- `Error` is non-exhaustive and replaces the stringly `RuntimeError` variant with `ElfParse(ElfParseError)`, which exposes the affected path and preserves the parser source chain; the unused public `Result` alias was removed.
- Perf events now use one fixed-CPU member representation and one bounded output ring per CPU.
- Removed unused hidden live-recording benchmark helpers.

## 0.2.0 - 2026-07-18

### Fixed

- ELF image-base correlation accepts legitimate page-rounded load-segment tails while rejecting ambiguous shared boundary pages.
- Process-image changes, overlapping executable remaps, and lost perf lifecycle records now rebuild stale module and Framehop state.
- Exact-address DSO reuse and partial `MAP_FIXED` replacements now retain correct module generations and surviving VMA fragments.
- LOST recovery now runs at a forward event boundary, rescans every tracked image, and repairs missed child/thread bookkeeping.
- Thread-group leader exit no longer tears down profiling state while sibling threads are still running.
- Exited process perf and pidfd state is released promptly, preventing descriptor exhaustion under process churn.
- 32-bit perf register samples no longer enter the native 64-bit unwinder.
- Transient and deleted mapped ELF files can be retried and opened through `/proc/<pid>/map_files` while the target is alive.
- Unresolved or invalid image bases no longer poison symbol caches or produce wrapped AVMA/SVMA translations.
- Live native unwinding now consumes canonical assigned module IDs instead of aliasing unrelated ELF files through ID zero.
- Device and inode-generation identity are retained across MMAP2 events, profile files, and symbolizer reuse.
- vDSO mappings now provide ELF unwind information when the target mapping is readable.
- Attaching waits for the complete thread group to stop and resumes only processes Stackpulse stopped itself.

### Performance

- Perf recording no longer requests non-executable MMAP traffic that Stackpulse does not consume.
- Sampling counters share bounded output rings instead of allocating a full mmap ring for every CPU/task pair.
- Repeated mappings of the same ELF reuse symbolizer state, keeping high-churn `dlopen` workloads bounded.

### Changed

- `ModuleRecord` now exposes device and inode-generation identity for mapped files.
- New profiles use spool format `SPULSE3`; the reader remains compatible with `SPULSE1` and `SPULSE2` profiles.

## 0.1.4 - 2026-07-06

### Fixed

- Perf-mode native unwinding now resolves ELF image bases correctly for large executable mappings that span multiple load segments.
- Perf-mode module tracking now reconciles executable mappings from `/proc/<pid>/maps` when a sampled user address is not covered by the current module table.

## 0.1.3 - 2026-07-06

### Fixed

- Kernel frames resolve more reliably when kernel symbol data is sparse or only partially available.
- Truncated user stacks are reported consistently when perf samples are missing user-register state or contain a truncated user callchain tail.
- Missing user-register samples are counted separately as `NativeUserRegistersMissing` instead of being grouped with generic register-capture failures.

## 0.1.2 - 2026-07-05

### Fixed

- Recording and profile reads are more resilient to malformed ELF data and truncated spool files.
- Truncated stack markers are preserved when reading and symbolizing profiles.
- Child and forked process profiling is more reliable and respects live kernel perf frequency limits.
- Symbolization works correctly when called from inside an existing Tokio runtime.
- Kernel symbolization handles malformed or unavailable kernel symbol data more gracefully.
- `NativeSymbol::offset` and `inline_depth` documentation now match their actual meanings.

### Changed

- Examples, tutorials, API docs, and reference docs were updated for the current recorder and symbolizer behavior.

### Performance

- Perf event draining and symbolization are faster on repeated or high-volume profiles.
