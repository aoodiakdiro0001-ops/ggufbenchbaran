# ggufbenchbaran - measure GGUF memory, speed and context stability

**Open-model developers still ask volunteers to "try 32k and tell me if it crashes". This runs `llama-cli` across a list of context sizes, samples RSS / free RAM / GPU VRAM during the run, records tokens per second, detects OOM and timeouts, computes context stability, and diffs two runs to show the regression.**

```bash
ggufbench run --model ./m.gguf --llama-bin ./llama-cli \
    --ctx 4096,16384,32768 --suite ./prompts.json
ggufbench diff --baseline run_1.json --candidate run_2.json
```

Python 3.8+ standard library. `psutil`, `nvidia-smi` / `rocm-smi` and `llama-cli` are optional and detected at runtime.

## The problem it solves

A "works at 32k" claim with no numbers is not a test. What matters is: did it finish, how fast, how much memory did it need, and at which context size did it die. This records exactly that, locally, with no service and no account.

## What you get

- **`telemetry`** - process RSS (`psutil`, else `ps` on macOS, else `/proc/<pid>/status`), system available memory (`vm_stat` on macOS, `/proc/meminfo` on Linux), GPU VRAM (`nvidia-smi`, else `rocm-smi`), and a peak summary per run.
- **`runner`** - loads a prompts JSON (a list, or `{"prompts": [...]}`), runs
  `llama-cli -m MODEL -c CTX -n MAX --seed 42 -p PROMPT` with memory sampling, parses `tokens per second` from the output, flags OOM (`failed to allocate` + non-zero exit) and timeouts, and stops growing the context after an OOM instead of hanging.
- **context stability** - the share of requested context sizes that completed at least one prompt successfully.
- **`diff`** - per (context, prompt) speed delta, RSS before/after, and findings: `WARN` when speed drops by more than `--speed-drop` (default 10%), `FAIL` on a new out-of-memory.
- **`--json`** for both commands; each run is saved as `ggufbench-<model>-<timestamp>.json`.

## Proof from this build

**16/16 unit tests pass** (`pytest tests -q`): the memory snapshot, a missing pid, the peak summary (with and without VRAM), both suite shapes, tokens-per-second parsing, a real short process sampled through `run_with_telemetry`, a fake `llama-cli` (speed parsed, no OOM), a fake OOM binary (flagged), a full run writing its JSON report, an OOM run keeping one row per context, the regression diff (speed WARN + new OOM FAIL), an identical diff, and the CLI `run --json` / missing suite / `diff` exit codes.

The OOM test uses a shell script that prints `failed to allocate buffer` and exits 1 - no real model is needed, and no result is invented.

## Requirements

Python 3.8+. A `llama-cli` binary and a GGUF model to run it for real.

## Honest scope

- It measures; it does not judge model quality (no perplexity, no eval score).
- The speed comes from llama.cpp's own timing line; a build that does not print it yields `tps: null`.
- Memory sampling is periodic (200 ms by default): a very short spike can be missed.
- VRAM is only visible with a vendor tool on the box; on a CPU-only machine it is `null`.
- The prompts are yours: the report says nothing about correctness.
- `diff` compares matching (context, prompt) pairs only.

---

# العربية - ggufbenchbaran

**مطوّرو النماذج المفتوحة ما زالوا يطلبون من متطوعين «جرّب 32k وأخبرني إن انهار». هذه الأداة تشغّل `llama-cli` على قائمة أحجام سياق، وتقيس أثناء التشغيل ذاكرة العملية والذاكرة الحرة وVRAM، وتسجّل التوكنات/ثانية، وتكشف OOM والمهلة، وتحسب ثبات السياق، وتقارن جولتين لإظهار الانحدار.**

- **`telemetry`**: ذاكرة العملية (psutil أو ps أو /proc)، والذاكرة المتاحة (vm_stat أو meminfo)، وVRAM (nvidia-smi أو rocm-smi)، وملخص القمم.
- **`runner`**: يحمّل ملف المطالبات، يشغّل llama-cli بعينات ذاكرة، يستخرج tokens per second، ويعلّم OOM والمهلة، ويتوقف عن تكبير السياق بعد OOM.
- **ثبات السياق**: نسبة أحجام السياق التي أكملت مطالبة واحدة بنجاح.
- **`diff`**: فرق السرعة لكل (سياق، مطالبة)، وRSS قبل/بعد، و`WARN` عند هبوط أكبر من 10%، و`FAIL` عند OOM جديد.
- **16/16 اختباراً ناجحاً** · Python 3.8+ والمكتبة المعيارية فقط.
- **النطاق بصدق:** يقيس ولا يحكم على جودة النموذج؛ والسرعة من سطر توقيت llama.cpp؛ والعينات دورية فقد يفوتها ارتفاع لحظي؛ وVRAM يحتاج أداة المورّد؛ و`diff` يقارن الأزواج المطابقة فقط.

---

**License:** MIT © 2026 Baran Avisat - free to use, modify and redistribute with the copyright notice kept.
