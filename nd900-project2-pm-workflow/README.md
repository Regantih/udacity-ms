# nd900 Project 2: AI-Powered Agentic Workflow for Project Management

Udacity MS in AI, **Agentic AI (nd900)**, Course 2 project. This repository contains a reusable library of LLM agents (Phase 1) and a multi-agent workflow (Phase 2). The workflow turns the **Email Router** product specification into a structured project plan with user stories, product features, and engineering tasks.

## Repository layout

```
.
├── phase_1/
│   ├── workflow_agents/
│   │   ├── __init__.py
│   │   └── base_agents.py                  # 7 agent classes
│   ├── direct_prompt_agent.py              # test script per agent
│   ├── augmented_prompt_agent.py
│   ├── knowledge_augmented_prompt_agent.py
│   ├── rag_knowledge_prompt_agent.py
│   ├── evaluation_agent.py
│   ├── routing_agent.py
│   └── action_planning_agent.py
├── phase_2/
│   ├── workflow_agents/
│   │   ├── __init__.py
│   │   └── base_agents.py                  # copy of the Phase 1 library
│   ├── agentic_workflow.py                 # Phase 2 workflow
│   └── Product-Spec-Email-Router.txt       # product specification
├── tests/                                  # pytest suite (offline, mocked OpenAI)
└── README.md
```

## Agent library (`base_agents.py`)

| Agent | Purpose | Main method | Returns |
|---|---|---|---|
| `DirectPromptAgent` | Sends the prompt to the LLM with no system prompt | `respond(prompt)` | text |
| `AugmentedPromptAgent` | Answers in a given persona and forgets prior context | `respond(input_text)` | text |
| `KnowledgeAugmentedPromptAgent` | Persona plus answers only from the supplied knowledge | `respond(input_text)` | text |
| `RAGKnowledgePromptAgent` | Retrieval-augmented generation (provided by Udacity) | `find_prompt_in_knowledge(prompt)` | text |
| `EvaluationAgent` | Checks a worker agent's answer against criteria and feeds back corrections, up to `max_interactions` rounds (temperature 0) | `evaluate(initial_prompt)` | `{"final_response", "evaluation", "iterations"}` |
| `RoutingAgent` | Embeds the prompt and each route description (`text-embedding-3-large`), picks the highest cosine similarity, and calls that route | `route(user_input)` | selected agent's response |
| `ActionPlanningAgent` | Extracts an ordered, cleaned list of steps from a prompt | `extract_steps_from_prompt(prompt)` | list of steps |

All chat completions use **gpt-4.1-mini**. The API key is always passed in when an agent is created and is never hardcoded. The base URL is chosen like this: `OPENAI_BASE_URL` if it is set; otherwise `https://openai.vocareum.com/v1` for Vocareum keys (those starting with `voc-`, as in the Udacity workspace); otherwise the default OpenAI endpoint.

## Phase 2 workflow

1. `ActionPlanningAgent` splits the workflow prompt into steps: user stories, then product features, then engineering tasks.
2. `RoutingAgent` sends each step to one of three roles. Each role has a support function:
   - **Product Manager** writes user stories in the form *As a [user], I want [action] so that [benefit].*
   - **Program Manager** writes product features (*Feature Name / Description / Key Functionality / User Benefit*).
   - **Development Engineer** writes engineering tasks (*Task ID / Task Title / Related User Story / Description / Acceptance Criteria / Estimated Effort / Dependencies*).
3. Each support function calls its role's `EvaluationAgent.evaluate(step)`. The evaluator runs the role's knowledge agent and checks the result against the required structure, asking for corrections when needed. The support function returns `final_response`.
4. The Program Manager and Development Engineer also receive the artifacts produced earlier, so features build on the stories and tasks reference the stories. This context is added only inside the support functions. Routing only ever sees the short step text.
5. All completed artifacts are printed as **one consolidated project plan** with labelled sections for User Stories, Product Features, and Engineering Tasks.

Extra robustness: logging, a fallback to default steps if planning fails or leaves out an artifact type, per-step error handling, and section grouping by the artifact's structure.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # openai==1.78.1, pandas==2.2.3, python-dotenv==1.1.0
```

Create a `.env` file containing `OPENAI_API_KEY=...` in `phase_1/` and in `phase_2/`. **Never commit `.env` or API keys.**

## Run

```bash
cd phase_1
for s in direct_prompt_agent augmented_prompt_agent knowledge_augmented_prompt_agent \
         rag_knowledge_prompt_agent evaluation_agent routing_agent action_planning_agent; do
  python $s.py 2>&1 | tee ${s}_output.txt
done

cd ../phase_2
python agentic_workflow.py 2>&1 | tee agentic_workflow_output.txt
```

To try the scripts offline without an API key, put the test stub first on `PYTHONPATH`:
`PYTHONPATH=../tests/fake_openai OPENAI_API_KEY=voc-offline python direct_prompt_agent.py`

## Tests

```bash
pip install pytest
pytest -q tests
```

The suite mocks every OpenAI call. It covers each agent class (prompts, models, return types, the evaluation loop, routing similarity, step cleaning), base URL selection, all 7 Phase 1 scripts, and the Phase 2 workflow end to end.

## Submission

The submission zip must contain **only** these files:

- `base_agents.py`
- the 7 agent test scripts
- the outputs of all 7 Phase 1 test runs (screenshots or text files)
- `agentic_workflow.py`
- the output of the Phase 2 workflow (screenshot or text file)

Do **not** include `.env`, virtual environments, `__pycache__`, the tests folder, README files, or generated datasets such as the RAG `chunks-*.csv` / `embeddings-*.csv` files. Extra files make the submission fail with a generic error.
