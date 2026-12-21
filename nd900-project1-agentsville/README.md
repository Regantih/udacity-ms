# nd900-project1-agentsville

**Udacity Agentic AI (`nd900`) - Project 1: AgentsVille Trip Planner (A Multi-Agent Travel Assistant System)**

A multi-agent travel assistant that plans a trip to the fictional city of AgentsVille. It uses
role-based prompting, Chain-of-Thought reasoning, Pydantic structured outputs, evaluation
functions (including LLM-as-a-judge checks), and a ReAct (THOUGHT -> ACTION -> OBSERVATION)
revision agent with tools and a feedback loop.

## Files

| File | Description |
| --- | --- |
| `project_starter.ipynb` | Completed project notebook (all TODO sections implemented) |
| `project_lib.py` | Udacity helper library (Pydantic `Interest`, `ChatAgent`, mocked weather/activity APIs, `print_in_box`, `narrate_my_trip`) - unmodified |
| `tests/test_agentsville.py` | Pytest suite that runs the notebook logic with mocked OpenAI responses |
| `tests/conftest.py` | Fixtures: notebook executor and mock LLM router |

## How it works

1. **Vacation details** - `VacationInfo` / `Traveler` Pydantic models validate the travelers,
   destination, arrival/departure dates, and budget.
2. **Data gathering** - Mocked weather and activity APIs are called for every day from
   `date_of_arrival` to `date_of_departure`.
3. **ItineraryAgent** - A role-based, Chain-of-Thought system prompt (`ITINERARY_AGENT_SYSTEM_PROMPT`)
   that includes the `TravelPlan` JSON schema plus the weather and activity context. It produces a
   `TravelPlan` in a single LLM call.
4. **Evaluation** - Checks that dates match, total cost is accurate and within budget, activities are
   not hallucinated or altered, every traveler's interests are covered, activities suit the weather
   (LLM judge with `ACTIVITY_AND_WEATHER_ARE_COMPATIBLE_SYSTEM_PROMPT`), and the traveler feedback
   ("at least two activities per day") is incorporated (LLM judge).
5. **Tools** - `calculator_tool`, `get_activities_by_date_tool`, `run_evals_tool`, `final_answer_tool`.
6. **ItineraryRevisionAgent** - A ReAct agent (`ITINERARY_REVISION_AGENT_SYSTEM_PROMPT`) that runs
   `run_evals_tool` at the start, uses the tools to fix the plan, runs `run_evals_tool` again before
   finishing, and exits only through `final_answer_tool`.
7. **Narrative summary** - `narrate_my_trip` writes a fun summary of the final trip.

## Setup

```bash
pip install json-repair==0.47.1 numexpr==2.11.0 openai==1.74.0 pandas==2.3.0 pydantic==2.11.7 python-dotenv==1.1.0
```

Set your API key as an environment variable. Never hardcode it in the notebook or commit a `.env` file.

```bash
export OPENAI_API_KEY="<your Vocareum or OpenAI key>"
# Optional: override the endpoint. If it is not set, keys starting with "voc-" use
# https://openai.vocareum.com/v1 automatically.
# export OPENAI_BASE_URL="https://openai.vocareum.com/v1"
```

The default model is `gpt-4o-mini`, which the Vocareum endpoint supports.

## Run

```bash
jupyter notebook project_starter.ipynb
# or execute headless:
jupyter nbconvert --to notebook --execute --inplace project_starter.ipynb
```

## Test

```bash
pip install pytest nbformat
pytest -q tests
```

The tests execute the notebook's code cells in-process while a mock replaces OpenAI chat
completions. No API key or network access is needed. They cover the client/base URL logic, model
selection, Pydantic schemas, data gathering, every system prompt requirement, all evaluation
functions, all tools, and the ReAct revision loop, including malformed JSON, missing ACTION,
invalid final answers, unknown tools, and max-steps handling.
