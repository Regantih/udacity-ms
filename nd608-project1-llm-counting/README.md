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
  4. *Format* - the reasoning/answer tag structure is present and the answer is a digit.
  5. *Correct answer* - the final extracted answer equals the true count.

  A verification suite checked all 401 dataset records (every word/letter pair); each reward function scored correct responses higher than incorrect ones.

## Live Tesla T4 training results
- Warm-up run: 5 steps. Main run: **90 steps** (about 20 min 26 s).
- Correct-answer reward (mean of first 10 vs. last 10 logged steps): **0.856 -> 1.419**
- Total reward (mean of first 10 vs. last 10 logged steps): **2.017 -> 3.682**
- Held-out accuracy on 12 unseen cases: base model **3/12** -> fine-tuned model **8/12**
- General-knowledge retention check passed: both base and fine-tuned models correctly answered "What is the capital of France?" and "Who wrote the play Romeo and Juliet?"

## Note on the adapter weights
`adapter_model.safetensors` (119.8 MB) is omitted from this package because of submission size limits. It is reproduced by running `gen_ai_fundamentals_project_starter.ipynb` from top to bottom (cell "Save the LoRA adapters" writes `grpo_saved_lora/`).

## Reproducing
1. Start the Vocareum GPU workspace (T4) and select the Python (venv2) kernel, or install `requirements.txt` locally with a CUDA GPU.
2. Open the notebook and run all cells in order.
