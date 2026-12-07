# OpsArena and CAPO

This repository holds the code of the paper "From Trial-and-Error to Experiment Design: Optimal Diagnostic Strategies for LLM Agents via Counterfactual Reinforcement Learning" (AAAI 2027). The extended version, with appendices, is at https://qqyjx.github.io/papers/CAPO-AAAI2027-extended.pdf.

This repository contains:

- OpsArena: a microservice fault simulator, the scenario generator and the fault injector.
- The agent scaffold and the baseline agents.
- The CAPO trainer and the GRPO trainer, as used for the reported runs.
- The evaluation script, the configs of the reported runs and the per-seed result records.

It contains no model weights, no LoRA adapters and no licensed data. OpsArena is fully synthetic.

The reproducibility checklist of the paper, revised for the camera-ready, is `docs/reproducibility_checklist.pdf` (source: `docs/reproducibility_checklist.tex`). The checklist also lists what this release does not yet contain.

## Layout

| Path | Content |
|---|---|
| `experiments/simulator/` | OpsArena: `core.py` (simulator and resolution criterion), `faults.py` (fault injector and scenario generator), `actions.py`, `services.py`, `architecture.py` (15 architecture templates), `observation.py` |
| `experiments/agents/` | Agent scaffold: base agents, memory, reasoning protocols |
| `experiments/baselines/` | ReAct, Reflexion, RAG, SFT and RLHF agents |
| `real_capo/core/` | CAPO algorithm (`capo_algorithm.py`), rollout with forks (`capo_rollout.py`), LLM policy, simulator wrapper with Save/Restore |
| `real_capo/training/` | Baseline trainers (GRPO, RLOO, iStar, Agent-R1) and rollout helpers |
| `real_capo/scripts/` | `p2_train.py` (CAPO), `p3_driver.py` (GRPO and other baselines), `eval_baseline.py` (evaluation), `generate_scenarios.py`, `oracle_policy.py`, finalizers and analysis scripts |
| `real_capo/configs/` | YAML configs of the reported runs and of the ablations |
| `real_capo/results/` | Per-seed evaluation records, curves, verdict files and run manifests of the submitted package |
| `results/results.json` | Aggregated results file of the paper |
| `results/paired_seeds_partA/` | Post-submission re-evaluation of the six reported checkpoints on the same instances, with adapter sha256 values |
| `real_capo/tests/` | CPU unit tests |
| `launch/` | Three launch scripts: CAPO training, GRPO training, held-out evaluation |

## Install

CPU only (simulator, scenario generation, oracle, evaluation smoke test, tests):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

GPU (training and LLM evaluation). The reported runs used Python 3.11, torch 2.4.1 (CUDA 12.1), transformers 5.5.4, peft 0.19.1 and numpy 1.26.4.

```bash
pip install -r requirements-gpu.txt
```

The base model is Llama-3.1-8B-Instruct. You must get the weights from Hugging Face under the Llama licence. Set `model_path` in the config to the local directory (or keep the Hugging Face id if you are logged in), and set `BASE_MODEL_PATH` for the evaluation script. One GPU with at least 40 GB is needed. The reported runs used an 80 GB card.

## Check the install (CPU)

```bash
python -m pytest -q real_capo/tests experiments/simulator/test_config_action_types.py
```

## Generate the 1,080 scenarios

```bash
python real_capo/scripts/generate_scenarios.py --output scenarios.json
python real_capo/scripts/generate_scenarios.py --last 300 --output heldout.json
```

The first command writes 1,080 scenarios: 315 Easy, 540 Medium and 225 Hard. The held-out set is the last 300 ids, `scenario_0780` to `scenario_1079`: 84 Easy, 144 Medium and 72 Hard. Training uses the first 500 ids at most.

The scenario generator uses a stable hash (sha256 of `repr`, first 8 bytes), not Python's `hash()`. One scenario id gives one instance in every process, for every `PYTHONHASHSEED`. Each scenario has a `fingerprint` in the output. Compare fingerprints to check that two runs used the same instances.

## Resolution criterion

An episode is resolved when all of these hold at the end:

1. All services are healthy.
2. The fault injector holds no active fault. This is the corrected criterion and it is the default.
3. With `strict_resolution`: at least one DIAGNOSE hit a true root-cause service, and at least one action was not NOOP (`min_active_actions_for_resolved=1`).

The evaluation limit is 20 steps.

The records submitted with the paper used a criterion without point 2. An episode that restarted the targets and then reached the clock limit (600 s) counted as resolved while the fault was still active. This clock path can be used on Hard scenarios, where no action clears the fault. To reproduce the submitted records, set the flag `--legacy-clock-resolution` in `eval_baseline.py`, or `legacy_clock_resolution: true` in the `simulator:` block of a training config. The shipped training configs set it to `true` because the reported runs used the old criterion.

No action in the action set clears a Hard fault (a persistent cascade). Under the corrected criterion no policy resolves a Hard scenario, and the oracle resolves 0 of 72.

## Run the scripted oracle

The oracle is a scripted policy that reads the true fault targets. It issues one DIAGNOSE on the first target, then RESTART on every target.

```bash
python real_capo/scripts/oracle_policy.py --output oracle.json
```

Result on the 300 held-out ids under the corrected criterion: Easy 84/84, Medium 144/144, Hard 0/72.

To see the clock path of the old criterion:

```bash
python real_capo/scripts/oracle_policy.py --burn-clock --legacy-clock-resolution
```

This gives Hard 72/72 with the old criterion. With the default criterion the same actions give Hard 0/72.

## Run the beam-search oracle

The Appendix G oracle searches up to 20 actions with a beam width of 8. On the 300 held-out scenarios, 300 satisfy the original criterion (`literal`). Requiring an empty fault injector (`clearing`) gives 84/84 Easy, 144/144 Medium and 0/72 Hard.

```bash
python3 real_capo/scripts/oracle_ceiling.py --jobs 8
```

Add `--output oracle_ceiling.json` to save the action plans and counts.

## Table 2 read-out

Run this command to compare the original unpaired results with the six checkpoints evaluated on the same 300 instances. It prints the instance checks, resolution rates, confidence intervals and seed comparisons.

```bash
python3 real_capo/scripts/paired_seeds_readout.py
```

Use `--out-dir DIR` to save the JSON and Markdown read-outs.

## Table 4 and Appendix read-outs

Run these commands from the repository root. Each script reads the released records and writes JSON and Markdown to the output directory.

```bash
python3 real_capo/scripts/nocf_traj_readout.py --out-dir readouts
python3 real_capo/scripts/nocf_forkpos_readout.py --out-dir readouts
python3 real_capo/scripts/ablation_bootstrap.py --out-dir readouts
python3 real_capo/scripts/instance_noise_check.py --out-dir readouts
```

## Train

GPU needed. Edit `model_path` in the configs first. Outputs go to `runs/`.

```bash
bash launch/train_capo.sh 42     # also 123, 7. Config: p2_full_v6_igshape*.yaml
bash launch/train_grpo.sh 42     # also 123, 7. Config: p3_full_v6*.yaml
```

Checkpoints are saved as `runs/<name>/adapter_ep<N>`. The reported runs used `adapter_ep300` for CAPO seeds 42 and 123, `adapter_ep500` for CAPO seed 7, and `adapter_ep200`, `adapter_ep150` and `adapter_ep250` for GRPO seeds 42, 123 and 7.

Training takes many hours. The reported GRPO runs took 39 to 47 hours for 325 to 350 episodes.

Ablation configs: `p2_full_v6_igshape_{M5,M7,K5,klsoff,noCF,randfork}.yaml`, `p2_full_v6_noCF*.yaml`, `p2_full_v6_nocf_traj_s*.yaml` and `p2_full_v6_nocf_forkpos_s*.yaml`. The SFT-Synthetic data are generated by `real_capo/scripts/generate_synthetic_trajectories.py`.

## Evaluate on the 300 held-out ids

GPU needed.

```bash
export BASE_MODEL_PATH=/path/to/Llama-3.1-8B-Instruct
bash launch/eval_heldout.sh capo_s42 runs/capo_s42/adapter_ep300
bash launch/eval_heldout.sh capo_s42_old runs/capo_s42/adapter_ep300 --legacy-clock-resolution
```

The script uses greedy decoding, `--seed 42`, 20 steps and the strict criterion. `--log-episode-detail` adds the actions, the end clock, the faults left in the injector, the end reason and the scenario fingerprint to each record.

Evaluation smoke test without a GPU and without an LLM. The policy picks random actions:

```bash
python real_capo/scripts/eval_baseline.py --baseline smoke --random-policy --num-scenarios 3 \
  --strict-resolution --gate-time-bonus --min-active-actions 1 --output smoke.json
```

## Which files reproduce which paper table

Table and figure numbers are those of the AAAI 2027 paper.

| Paper item | Source records | Scripts |
|---|---|---|
| Table 1: main results (CAPO, GRPO, baselines) | `results/results.json` (`main_table_rq1`, `significance_rq1`), `real_capo/results/eval_*_v6*.json`, `MAIN_TABLE_unified.json`, `SOTA_SIGNIFICANCE_300.json` | `eval_baseline.py`, `unified_finalizer.py`, `sig300_finalizer.py`, `build_results_json.py` |
| Table 2: instance-paired re-evaluation | `results/paired_seeds_partA/`, `real_capo/results/SOTA_SIGNIFICANCE_300.json` | `eval_baseline.py --log-episode-detail`, `paired_seeds_readout.py` |
| Figure 3 and Table 3: advantage decomposition (controlled MDP, graded outcome) | `rq2_controlled*.json`, `rq2_graded_sweep.json`, `rq2_correlation*.json`, `rq2_v3_*.json`, `rq2_v4_clean_s42.json` | `rq2_controlled_validation*.py`, `rq2_eval*.py` |
| Table 4: matched controls without counterfactual branches | `results/matched_controls/` (see below) | `nocf_traj_readout.py`, `nocf_forkpos_readout.py` (training configs `p2_full_v6_nocf_traj_s*.yaml` and `p2_full_v6_nocf_forkpos_s*.yaml`) |
| Table 5: fork points M and alternatives K | 100 ids: `results/results.json` (`mk_sensitivity_rq4`), `MK_ABLATION_VERDICT.json`, `eval_M5_v6.json`, `eval_K5_v6.json`, `eval_capo_v6_M5.json`, `eval_capo_v6_M7.json`; 300 ids: `results/ablations_300/mk_{M5,M7,K5}_s42.json`, `results/matched_controls/capo_final_s42.json` (default) | configs `p2_full_v6_igshape_{M5,M7,K5}.yaml` |
| Appendix G: beam-search oracle | Held-out scenarios 0780–1079 from `experiments/simulator/` | `oracle_ceiling.py` |
| Appendix, KL term | `results/matched_controls/`, `results/ablations_300/` | `ablation_bootstrap.py` |
| Appendix, Fork placement | `results/matched_controls/`, `results/ablations_300/` | `ablation_bootstrap.py` |
| Appendix, Instance noise in the original records | `results/instance_noise/` | `instance_noise_check.py` |
| Training recipe (extended version) | `real_capo/configs/p2_full_v6_igshape.yaml`, `manifest_*.json` | `snapshot_manifest.py` |

`results/matched_controls/` holds the records of Table 4. Every record is an evaluation of the final checkpoint (episode 500) on the 300 held-out ids under the old resolution criterion (reproduce with `--legacy-clock-resolution`). `rr_all` is the resolution rate and `da` the diagnosis accuracy.

- `untrained_base.json`: the base model without an adapter.
- `whole_trajectory_s{42,123,7}/`: trained on whole trajectories with the episode score as advantage.
- `fork_positions_s{42,123,7}/`: trained at CAPO's fork positions without branches. Seed 123 never issues DIAGNOSE and is excluded by the registered gate.
- `capo_final_s{42,123,7}.json`: CAPO at the same final checkpoint.

Each control directory also has the training curve (`curves.json`) and a check that the adapter weights moved from zero (`adapter_check.json`). The adapters are not part of this repository.

The original CAPO training logs report 1,356, 1,387 and 1,393 samples for seeds 42, 123 and 7. Each seed had 125 updates, or 10.85, 11.10 and 11.14 samples per update. Those logs are outside the release.

`results/ablations_300/` holds final-checkpoint evaluations on 300 scenario ids for random fork placement and for training with the KL term off. Each arm has three seeds. The directory also holds a second evaluation of the seed-42 CAPO checkpoint. The files `mk_{M5,M7,K5}_s42.json` are the seed-42 final checkpoints of Table 5 on the 300 ids; `rr_easy`, `rr_medium` and `da` give the per-difficulty values in the appendix.

`results/instance_noise/` holds two evaluations each for seed-42 CAPO and GRPO. Separate processes evaluated the same 300 ids. A given id could have a different target service in the second process.

`real_capo/results/rq2_v4_clean_s42.json` is the larger real-fork sample of the Experiments section: 525 forks from 200 episodes of the same adapter as `rq2_v3_full.json` (137 forks). It was produced with `python3 real_capo/scripts/rq2_eval_v3.py --adapter <p2_full_v6 adapter_ep500> --num-episodes 200 --seed 42 --output rq2_v4_clean_s42.json`.

The camera-ready paper withdraws the earlier w/o CF arm (`cf_ablation_rq4` in `results/results.json`, `NOCF_FAIR_VERDICT.json`, `p2_full_v6_noCF*`). Its records stay in `real_capo/results/` for reference.

The finalizer scripts read their inputs from `real_capo/results/unified_eval*/`. Those per-checkpoint evaluation files are produced by `eval_baseline.py`. Only the final records are shipped here.

The records in `results/paired_seeds_partA/` are a post-submission re-evaluation of the six reported checkpoints. All six used the same 300 instances (identical scenario fingerprints) and the old resolution criterion. They record the actions of each episode. The adapter sha256 values are in `adapters_sha256.txt`. The adapters are not part of this repository.

## What does not run on CPU

- Training, and evaluation of an LLM policy: they need a GPU and the base model weights.
- Re-running the table finalizers: they need the per-checkpoint evaluation files from a GPU evaluation.
- The shipped records were produced on GPUs. They cannot be regenerated without the adapters.

## Changes from the submitted package

- The `experiments/` tree was missing from the submitted archive. It is included here, with the symbolic links replaced by real directories.
- The scenario generator uses a stable hash. The submitted records were produced with Python's salted `hash()`, so a scenario id could give different instances in different processes.
- The corrected resolution criterion is the default. `legacy_clock_resolution` restores the old one.
- The env-variable code path `OPTF_GATED_CASCADE` (a diagnosis-gated clearing of Hard faults) is removed. A review found that it can be solved by a policy that diagnoses and restarts every service, so it measured action coverage, not diagnostic skill. No reported number uses it.
- Not included: the early EGPO trainer, the experiment runner and the scripts that generated placeholder results. The paper does not use them.
- Machine-specific launcher scripts, host names, absolute paths and time zones are removed from code and records. Numbers in the records are unchanged.
- `--stable-scenario-hash` in `eval_baseline.py` is kept as a no-op for old command lines.

## Licence

MIT. See `LICENSE`. The licence covers the code and the records in this repository. The Llama-3.1-8B-Instruct weights are not included and stay under the Llama licence.
