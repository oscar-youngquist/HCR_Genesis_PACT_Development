# B1Z1 PACT collection follow-up

Execution-only experiments against `68407b1c`, in the `HCR_legged_manip`
worktree. No training configuration, curriculum, randomization, reward,
architecture, sampling frequency, or feasibility threshold is changed.

## Scope and invariants

Recovery prefix checks bind the selected original environment IDs, including
when prefix clipping performs a second selection. Nonrecovering references
are not modified. The compatibility callback remains available to callers
without a subset-aware geometry implementation.

Target checks use 4,096-candidate chunks instead of the previous 2,730 at the
default probe count. Clearance scratch retains its separate existing bound;
all collision probes still run. Padding/gathers are retained because removing
identity gathers did not improve end-to-end collection. `solve_ex` was also
tested and excluded because it was slower in these workloads.

The refinement gathers initially failed rows once, then evaluates the same
three opportunities with device-side active masks. Converged rows remain
frozen; only residual-improving joint
proposals replace their previous state. Weighted DLS, 0.25-rad correction
bounds, 25-mm endpoint tolerance, joint margins, collision/path checks, and
the separate 4-cm recruitment probe remain unchanged. No geometry result is
reused across a changed target or configuration, and zero force does not
bypass checks.

## Measured results

Means after five warmup and twenty measured updates per run:

| Condition | Collection before/after (s) | Learning before/after (s) | Total before/after (s) |
| --- | ---: | ---: | ---: |
| Nominal, native loading disabled | 5.112 / 4.482 | 2.492 / 2.542 | 7.604 / 7.023 |
| Diagnostic active loading | 5.341 / 4.559 | 2.558 / 2.518 | 7.900 / 7.077 |

The measured savings are 0.581 and 0.823 s/update, not a full second.
Neither final run compiled after warmup. PyTorch peak allocation remained
approximately 12.16 GiB (reserved approximately 12.27 GiB). Total above means
collection plus learning, excluding startup, reporting and checkpoint export.

Validation passed 80 focused CPU and two focused CUDA tests. The rejected
`solve_ex` prototype also passed two explicit solver-failure tests. Combined
CPU and CUDA reference/filter oracle replay each covered 144 intervals and
2,592 tensor checks with exact discrete decisions and zero observed maximum
absolute difference. Saved real CUDA packets retain exact prefix decisions
and targets; witness joint differences were at most 1.669e-6 rad. The
deterministic elevated acceptance counts remained 637/639 and 465/639.

Separate nominal profiling shows inclusive reference spans of 2.267 / 1.308
s/update and simulation spans of 2.035 / 2.033 s/update. Instrumentation added
approximately 0.455 / 0.103 s to collection over the corresponding uninstrumented
updates; these spans are not substituted for throughput measurements. A fixed
difficult 4,096-row microbenchmark retained all 228 decisions while reducing
subset-selection synchronization calls from six to one. Full operator counts
and per-variant kernel/allocator measurements are in the archive.

## Reproduction and evidence

The compact archive `analysis/pact_collection_followup_4096.zip` contains
executed commands, immutable baseline/variant source snapshots, resolved
settings, initial/final mechanics readbacks, scalar logs, validation outputs,
per-update timings, and bounded replay inputs. Checkpoints, TensorBoard event
files and large profiler traces are excluded.

Throughput uses canonical `train.py` through process-local diagnostic hooks,
physical cuda:1 (RTX 4090), 4,096 environments, 24 steps, seed 1, and
`Dec08_11-06-03_b1z1_pact_improved/model_200.pt`. Each condition has five
warmup and twenty measured updates. The second condition uses the existing
diagnostic-only 40 N heading-frame lateral pulse; production force curricula
are not changed. Runs are sequential, not concurrent.

The saved checkpoint has source hashes. The benchmark records only the
existing narrowly checked provenance exception for the changed reference
source files; all remaining contract checks stay active. Production resume
validation is untouched, and the original checkpoint is never overwritten.

CPU oracle replay requires exact discrete decisions and `atol=rtol=1e-6`
for reference/filter values. Saved CUDA witness replay uses `atol=2e-5 rad,
rtol=2e-5` for joint corrections and `atol=2e-6 m, rtol=2e-5` for residuals,
with exact acceptance decisions and prefix targets. These are comparison
tolerances, not relaxed geometric acceptance criteria. The deterministic
1,024-configuration benchmark must retain elevated endpoint acceptance
637/639 and all-check acceptance 465/639.

Component timings are inclusive unless explicitly marked exclusive and must
not be summed across nested calls. CUDA-event spans include host launch gaps.
Memory figures are PyTorch allocator peaks, not total PhysX/driver memory.
Compilation warmup uses existing disk caches. Repeated updates are not
independent training seeds, and same-input parity does not imply bitwise
identical closed-loop PPO after repeated FP32 simulation/update steps.

Do not extrapolate these local results to Unity or claim improved learned
task performance from these checks.
