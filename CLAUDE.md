# CLAUDE.md (modules/hugs)

Capstone fork of the pipeline (HUGS + orchestrator). Loaded when working under `modules/hugs`; root rules: `/mnt/data1/samk/2026_NSTC_Avatar/.claude/CLAUDE.md`. Moved here from the root CLAUDE.md 2026-11-26.

Research code (ImmerCom '26 paper) for a text/speech → animated 3DGS avatar pipeline: Whisper STT → Ollama LLM prompt normalization → MDM motion diffusion → coordinate rotation → HUGS (Human Gaussian Splats) render → MP4 (+ optional per-frame PLY). `hugs/` and `main.py` are Apple's ml-hugs code; `scripts/` is this project's pipeline layer. README.md has full setup, argument tables, and paper results.

## Environment

- HUGS + MDM/DiP: `source envs/hugs/bin/activate` (py3.8, torch 1.13.1+cu117 via pip, pytorch3d 0.7.3, CUDA exts built with `CUDA_HOME=/usr/local/cuda-11.7`). Recipe: `setup/env_hugs.sh`. Not a conda env: conda's solver stalled repeatedly on `mario` (uv's python download timed out on 2026-09-17 but worked on 2026-10-16 for `envs/guava`).
- GUAVA + MDM/DiP: `envs/guava` (py3.10, torch 2.2 cu118), `setup/env_guava.sh`; `pipeline/single_proc.py` / `live.py --avatar guava` only.
- Orchestrator defaults: `--mdm_repo` = sibling `modules/motion-diffusion-model`, `--mdm_py` = current interpreter, `--motion_model dip|mdm` (default dip), `--ik smplify|analytic` (default analytic).
- `diff-gaussian-rasterization` / `simple-knn` sources in `modules/hugs/submodules/` (copied at the commits pinned in `modules.txt`; not git submodules in the capstone repo).
- Ollama service with `llama3.2:3b` is on `mario` for prompt normalization; `speech_io.py` skips normalization if the `ollama` package is missing.
- HUGS paths in `hugs/cfg/constants.py` are cwd-relative: run HUGS / the orchestrator from `modules/hugs`.

## Commands

No test suite, linter, or build system. Verification is done by running the pipeline.

```bash
cd modules/hugs && source ../../envs/hugs/bin/activate

# End-to-end (text)
python scripts/run_text2hugs.py --prompt "a person jumps" --scene bike --out_root ../../outputs --center

# Print every stage command without executing (fast sanity check, no GPU)
python scripts/run_text2hugs.py --prompt "a person jumps" --out_root ./test --dry_run

# Speech input variants: --speech-input (mic), --browser-input (http://localhost:9876), --audio-file x.wav
# Keyframe subsampling: --subsample-k 4 ; per-frame PLY: --save_ply

# Run only the coordinate rotation stage (MDM Y-up -> HUGS Z-up; always rx=90 rz=180)
python scripts/rotate_hugs_motion_v2.py --input motion.npz --output motion_upright.npz --rx 90 --rz 180 --center --tz 1.0

# Run only HUGS on an existing SMPL npz (what stage 4 executes)
python main.py --cfg_file cfg_files/release/neuman/hugs_human_scene.yaml \
  dataset.seq=bike eval=true mode=human bg_color=white \
  human.ckpt=output/pretrained_models/bike/human_final.pth \
  custom_motion_path=data/custom_motions/jumping_motion_bike.npz anim_subsample_k=1

# Run a single experiment from a sweep config
python main.py --cfg_file cfg_files/ablation/neuman/abl_densify.yaml --cfg_id 0
```

## Architecture

### Orchestrator (`scripts/run_text2hugs.py`)
Runs stages 0–5 (1–4 as subprocesses), each logging to its own subdir under `<out_root>/<timestamp>_<slug>/`:
0. LLM prompt normalization (Ollama), timed as stage 0
1. DiP or MDM `python -m sample.generate` (cwd = MDM repo) → `results.npy`
2. root `pipeline/extract_smpl_params.py --method analytic|smplify` (cwd = MDM repo) → `smpl_npz/hugs_smpl_original.npz`
3. `rotate_hugs_motion_v2.py` → `rotated_npz/hugs_smpl_upright.npz` (rotates root `global_orient`/`transl` only; body pose untouched)
4. `main.py` with `hugs_human_scene.yaml` plus CLI overrides (see command above); `--scene` selects `dataset.seq` and `human.ckpt` via the `SCENE_CONFIGS` dict
5. Finds the newest `anim_*.mp4` written under the repo's `output/` after stage 4 started and copies it (and `anim_ply/`) to `final/`

`StageBenchmark` writes `benchmark_timing.{json,csv}`; `run_record.json` stores all executed commands. Speech/LLM helpers (`transcribe`, `normalize_prompt`, `refine_prompt`, browser recorder, HiggsAudio TTS) live in `scripts/speech_io.py` and are imported lazily so optional deps stay optional.

### HUGS (`main.py`, `hugs/`)
- Config: `hugs/cfg/config.py` holds the full default OmegaConf tree. `main.py` merges defaults ← YAML ← CLI dotlist (`key.sub=value`). Any **list-valued** YAML field is treated as a hyperparameter sweep by `hugs/utils/config.get_cfg_items` (Cartesian product, appended to `exp_name`); `--cfg_id N` picks one. This is why configs write `seq: ["bike"]`.
- `cfg.mode`: `human`, `scene`, or `human_scene`. Pipeline renders `mode=human` with `eval=true` (no training: load ckpt → validate → `animate()` → canonical renders).
- `hugs/trainer/gs_trainer.py::GaussianTrainer` owns model construction, train loop, densification, `validate`, `animate`, `render_canonical`. Datasets are chosen by `cfg.dataset.name`; only `neuman` is implemented.
- Custom motion injection: `NeumanDataset` split `anim` loads `cfg.custom_motion_path` (npz with `global_orient`, `body_pose`, `transl`, `betas`) instead of the scene's default mocap. This is the seam between MDM output and HUGS.
- `cfg.anim_subsample_k` makes `animate()` skip frames (`idx % k`); output video fps is hard-coded to 20.
- Human model variants: `hugs/models/hugs_trimlp.py` (release configs use `human.name: hugs_trimlp`) and `hugs_wo_trimlp.py`; scene model `hugs/models/scene.py`; rasterization in `hugs/renderer/gs_renderer.py`.
- Run outputs go to `output/<mode>/<dataset>/<seq>/<human.name>/<exp_name>/<timestamp>/`.

## Gotchas

- Upstream capstone code ignored `cfg.save_anim_ply` and always wrote ~100 MB PLY per frame; our fork (`2f99399`) writes PLY only with `--save_ply`.
- `run_hugs.sh`, `cfg_files/custom/mdm_motion.yaml`, and a commented path in `hugs_bike_jumping.yaml` contain hard-coded `/home/sigma/...` paths from the original machine; they do not work as-is.
- Avatar lying sideways / facing away in output means the rotation stage was skipped or used wrong angles (see README Table 4).
