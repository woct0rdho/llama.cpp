# P0-4: TG per-token overhead - what is measurable and what is not

## The premise is solid

TG128 is 27.9 ms per token with 4.254 GB of weight bytes per token, i.e. 152 GB/s against a measured DRAM read ceiling of 230 GB/s. The weight kernels are therefore not the whole story. About 9 ms per token is something else. That accounting only needs bytes and time, so it holds regardless of how the kernels are attributed.

## The profiler does not attribute time on this machine

`rocprofv3 --kernel-trace` returns dispatch records whose `Start_Timestamp`/`End_Timestamp` do not reflect execution: a 128-token decode produces 10716 dispatches over a 26.2 s span with 61 ms of total recorded duration, i.e. 0.23% "busy", and 145 idle gaps that include the 27.9 ms per-token period. The dispatch counts are useful (84 per token, which is far below the real kernel count), the durations are not, and the percentages built on them are misleading: they rank kernels by how long the *dispatch* took, not by how long the GPU ran them.

The plan's original P0-4 evidence was collected the same way, so its 2.05 ms / 0.88 ms / 1.65 ms figures are launch-cost estimates rather than execution times and should be read as an upper bound on the host side only. Anything built on them needs to be re-measured end to end.

## What the numbers look like end to end

The only reliable signal is the accepted one: pp512 and tg128 with 3 repeats, and pp16384 with tg128 in the same run with 1 repeat, all three models, one exclusive job at a time. TG128 run-to-run spread on this machine is about 0.4% in a quiet state and up to 3% when the APU has been busy, so a TG change below roughly 1% is not evidence of anything.

## Tried and reverted: the combine's control chain

`build_hc_combine` builds `w = 2*sigmoid(inject/hc)` as three separate nodes (SCALE, UNARY/SIGMOID, SCALE) on an `[hc, T]` tensor - four floats per token at TG - and that is 288 launches per token at 96 combines per pass. The kernel now computes the weight itself, matched structurally: the three nodes have to be immediately in front of the combine, which they are, and the combine has to be the only reader of each.

Measured, it is neutral: tg128 36.07 / 33.25 / 35.84 against 36.19 / 33.82 / 35.88, inside the run-to-run spread, with identical PPL (3.4126 / 3.6258 / 3.6291 against 3.4131 / 3.6290 / 3.6320). So the three tiny kernels cost less than 0.5% of TG: the launches are already overlapped with the GEMMs that surround them. The change was reverted rather than kept unmeasured, since the matcher is about forty lines of structure that buys nothing that can be demonstrated.

That is the useful negative result of this item: the per-token launch overhead is not where the 9 ms is, and the way to find where it is, is not to count kernels.

## The submission path, measured

With the retained-PM4 path (`DEBUG_HIP_GRAPH_PM4=1`) the decode submission cost is small enough to account for:
- A token issues about 15 `hipGraphLaunch` calls, and ROCr lowers each graph into 30 command lists of 33-198 dispatches (~38 dwords per dispatch, ~200k dwords per token against a command-processor capability of ~1G dwords/s).
- `hipGraphLaunch` itself costs a median of 9 us (p90 15 us), i.e. ~0.15 ms per token, 0.6 % of a 26 ms token.
- The benchmark process burns ~1.2 cores of CPU during steady decode, measured from `/proc/<pid>/stat` deltas at 1 Hz (`ps -o %cpu` reports a lifetime average and reads ~60 %, which is why it must not be used for this). About 33 ms of CPU per 26 ms token is more than the GPU's share, but part of it is the 64-thread PLE gather pool and the multi-threaded graph build, so it does not say which thread is on the critical path.

So the submission path is worth about 3 ms of the ~9 ms: `tg128` on IQ4_NL is 38.00 t/s (26.3 ms/token) with the retained path against 33.94 t/s (29.5 ms/token) on the AQL packet path, and PM4 is worth +7.0 % on UD-Q4_K_XL and +2.4 % on GSQ-RCO-Q2_0 as well (`qwen4exp_plan.md` has the table). What is left of the 9 ms after that is the per-token graph build in llama.cpp (thousands of nodes rebuilt and scheduled) and the kernel-side gaps, not the runtime.

## What is left, with honest estimates

- MoE activation quantization. Each token is quantized to q8_1 once per expert that uses it, ten times over, because the expert kernels read their own slice of the sorted activation buffer. The work is 7x the necessary bytes but the same number of launches. Deduplicating it means quantizing before the sort and gathering q8_1 blocks instead of F32 rows. Estimated 1-2%.
- The GDN conv window shift. Three 12-byte rows copied per layer through `cpy_scalar_transpose` with a 122880-byte extent. The fix is a window pointer or an offset in the conv kernel, not a faster copy. Estimated 0.5-1%.
- The gate+mix path at m=1. The fused gate+mix kernel needs 512 rows, so TG runs the gate GEMM, the PRE op and nothing else - two kernels where one would do. An m=1 epilogue on the matvec is the way, about 0.7%.
- The LM head is 0.68 GB per token, 16% of the weight bytes, and stays quantized.

None of these is large enough to justify guessing at it, which is why this item stops here: the measured state is committed, the profiler cannot attribute the remaining 9 ms, and the next step is a timing method that works on this APU - a wall-clock ablation per kernel family (disable one family, measure TG) rather than a trace.
