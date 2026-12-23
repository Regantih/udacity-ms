# nd608 Generative AI - Project 1: Teaching an LLM to Count!

**Due:** January 20, 2027
**Environment:** Udacity Vocareum GPU workspace, NVIDIA Tesla T4 (16 GB), kernel Python (venv2)

## Contents
| File | Description |
|---|---|
| `gen_ai_fundamentals_project_starter.ipynb` | Completed notebook, executed top to bottom on the T4 (26/26 code cells run, all outputs and plots visible, no errors) |
| `grpo_saved_lora/adapter_config.json` | Configuration of the GRPO-trained LoRA adapter saved by `model.save_lora("grpo_saved_lora")` |
| `requirements.txt` | Project dependencies (from `cd13303-genai-c1-classroom/project/requirements.txt`) |
| `README.md` | This file |

## Approach
- **Base model:** Qwen2.5-3B-Instruct, loaded in 4-bit with Unsloth; fast inference via vLLM.
- **LoRA:** rank r = 32, alpha = 32, applied to all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) - about 59.9M trainable parameters (1.90% of 3.15B).
- **GRPO (TRL):** learning rate 2e-5, beta 0.0001, per-device batch 16, 4 generations per prompt, gradient accumulation 1, cosine schedule, adamw_8bit, seed 3407.
- **Prompting:** chain-of-thought system prompt that spells the word letter by letter with a running count, formatted as `<reasoning>...</reasoning><answer>...</answer>`.
- **Reward functions (5):**
  1. *Numbering* - bullet numbers are sequential and in order.
  2. *Spelling* - the spelled letters exactly reproduce the target word.
  3. *Counting* - each step's running count is correct.
  4. *Format* - +0.5 if the reasoning/answer tag structure is present (else -0.5) and +0.5 if the answer is an integer (else -0.5): **+1.0 for valid formatting, -1.0 for invalid formatting** (Attempt 2 fix).
  5. *Correct answer* - the final extracted answer equals the true count.

  A verification suite checked all 401 dataset records (every word/letter pair, 7,218 checks); each reward function scored correct responses strictly higher than incorrect ones.

## Live Tesla T4 training results (Attempt 2, executed Dec 23, 2026)
- Warm-up run: 5 steps. Main run: **90 steps** (about 20 min 31 s on the T4).
- `format_reward_func` sample check: valid formatting **+1.0**, invalid formatting **-1.0**.
- Reward summary (mean of first 10 vs. last 10 logged steps):

| Reward | First 10 | Last 10 | Change |
|---|---|---|---|
| Total reward | 2.275 | 4.496 | +2.221 |
| Numbering | 0.438 | 0.482 | +0.044 |
| Spelling | -0.569 | 0.441 | +1.009 |
| Counting | 0.493 | 0.948 | +0.455 |
| Format | 1.000 | 1.000 | 0.000 |
| Correct answer | 0.912 | 1.625 | +0.712 |

- Correct-answer reward: **0.91 -> 1.62 (increased)**; total reward: **2.28 -> 4.50**.
- Held-out accuracy on 12 unseen cases: base model **3/12** -> fine-tuned model **8/12**
- General-knowledge retention check passed: both base and fine-tuned models correctly answered "What is the capital of France?" and "Who wrote the play Romeo and Juliet?"

## Note on the adapter weights
`adapter_model.safetensors` (119.8 MB) is omitted from this package because of submission size limits. It is reproduced by running `gen_ai_fundamentals_project_starter.ipynb` from top to bottom (cell "Save the LoRA adapters" writes `grpo_saved_lora/`).

## Reproducing
1. Start the Vocareum GPU workspace (T4) and select the Python (venv2) kernel, or install `requirements.txt` locally with a CUDA GPU.
2. Open the notebook and run all cells in order.
