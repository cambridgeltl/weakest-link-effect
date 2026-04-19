# Merge validation and smoke tests

## merge_validation_run.sh

End-to-end checks for the merged repo: static validation (compileall, bash -n, Python --help), optional vLLM startup, then API experiments for NeoQA, MuSiQue (spread + cross), 2Wiki compositional (via run_2wiki_compositional.sh), and MuSiQue 3-hop multihop.

All experiment outputs go under `results/merge_validation/<RUN_ID>/` so existing `results/neoqa_spread`, `results/musique_spread`, etc. are not modified.

### Requirements

- Conda env `event` (or set `PYTHON` to your interpreter).
- GPU node for anything beyond `--tests-only`.
- vLLM on the chosen port before experiments, or pass `--start-vllm` (starts scripts/infer/start_vllm_server.sh for Qwen/Qwen2.5-7B-Instruct by default).

### Examples

Static checks only (no GPU, no API):

```bash
cd /path/to/weakest-link-effect
./scripts/test/merge_validation_run.sh --tests-only
```

Assume vLLM is already running on port 8000:

```bash
./scripts/test/merge_validation_run.sh --skip-vllm
```

If you use `--start-vllm` but port 8000 is already taken by a running server, the script will detect `/health` and **skip** starting a second server instead of failing.

Start vLLM, then run smoke experiments (default: small grids):

```bash
screen -S mergeval
./scripts/test/merge_validation_run.sh --start-vllm
```

Larger grids:

```bash
./scripts/test/merge_validation_run.sh --skip-vllm --full
```

Run only some phases:

```bash
./scripts/test/merge_validation_run.sh --skip-vllm --phases tests,neoqa
```

Custom run directory:

```bash
export MERGE_TEST_ROOT="$PWD/results/merge_validation/my_run"
./scripts/test/merge_validation_run.sh --skip-vllm
```

### Flags

- `--tests-only` — Only compileall, bash -n, module --help
- `--skip-vllm` — Do not start vLLM; still waits for API health
- `--start-vllm` — Run start_vllm_server.sh
- `--vllm-foreground` — Foreground vLLM (blocks)
- `--full` — Bigger bucket/distance grids (default is smoke)
- `--phases` — Comma list: tests, neoqa, musique, 2wiki, multihop
- `--model` — HuggingFace model id (default Qwen/Qwen2.5-7B-Instruct)
- `--api-url` — OpenAI-compatible base (default http://localhost:8000/v1)
- `--vllm-port` — Port for health checks / start-vllm (default 8000)

Logs: `results/merge_validation/<RUN_ID>/logs/`.

### 2Wiki output path

`scripts/infer/run_2wiki_compositional.sh` accepts `--results-root DIR`; outputs go to `DIR/2wiki_spread` and `DIR/2wiki_cross`. The merge script passes `--results-root` to the isolated merge-validation tree.
