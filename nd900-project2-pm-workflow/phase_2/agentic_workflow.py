# agentic_workflow.py
#
# Phase 2: an agentic workflow for Technical Project Management.
#
# Flow: ActionPlanningAgent breaks the workflow prompt into steps -> each step is
# routed by the RoutingAgent (embedding cosine similarity) to one of three role
# support functions (Product Manager, Program Manager, Development Engineer) ->
# each support function runs its role's EvaluationAgent, which has the role's
# KnowledgeAugmentedPromptAgent produce an artifact and checks it against the
# required structure, iterating with feedback until it passes -> finally all
# completed artifacts are assembled into one consolidated project plan.
#
# Organization: 1) imports & setup, 2) agent instantiation, 3) routing setup,
# 4) support functions, 5) workflow execution, 6) plan assembly.

# TODO: 1 - Import the following agents: ActionPlanningAgent, KnowledgeAugmentedPromptAgent, EvaluationAgent, RoutingAgent from the workflow_agents.base_agents module
from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
)

import os
import sys
import logging
from dotenv import load_dotenv

# Keep stdout unbuffered / line-buffered so the full workflow output (including the
# consolidated plan and the final completion line) is captured when the output is
# redirected to a file, e.g. `python -u agentic_workflow.py > outputs/08_agentic_workflow.txt`.
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("agentic_workflow")

# Directory of this script, so the spec file is found no matter the working directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 1) Setup: API key and product specification
# ---------------------------------------------------------------------------
# TODO: 2 - Load the OpenAI key into a variable called openai_api_key
# Load .env from this folder first, then fall back to the default search (cwd / parents).
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# load the product spec
# TODO: 3 - Load the product spec document Product-Spec-Email-Router.txt into a variable called product_spec
with open(os.path.join(SCRIPT_DIR, "Product-Spec-Email-Router.txt"), "r", encoding="utf-8") as spec_file:
    product_spec = spec_file.read()

# Instantiate all the agents

# Maximum evaluation/refinement rounds per artifact.
MAX_EVALUATION_INTERACTIONS = 5

# ---------------------------------------------------------------------------
# 2) Agent instantiation
# ---------------------------------------------------------------------------
# Action Planning Agent
knowledge_action_planning = (
    "Stories are defined from a product spec by identifying a "
    "persona, an action, and a desired outcome for each story. "
    "Each story represents a specific functionality of the product "
    "described in the specification. \n"
    "Features are defined by grouping related user stories. \n"
    "Tasks are defined for each story and represent the engineering "
    "work required to develop the product. \n"
    "A development Plan for a product contains all these components"
)
# TODO: 4 - Instantiate an action_planning_agent using the 'knowledge_action_planning'
action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge_action_planning)

# Product Manager - Knowledge Augmented Prompt Agent
persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
knowledge_product_manager = (
    "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
    "The sentences always start with: As a "
    "Write several stories for the product spec below, where the personas are the different users of the product. "
    # TODO: 5 - Complete this knowledge string by appending the product_spec loaded in TODO 3
    + product_spec
)
# TODO: 6 - Instantiate a product_manager_knowledge_agent using 'persona_product_manager' and the completed 'knowledge_product_manager'
product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_product_manager, knowledge_product_manager
)

# Product Manager - Evaluation Agent
# TODO: 7 - Define the persona and evaluation criteria for a Product Manager evaluation agent and instantiate it as product_manager_evaluation_agent. This agent will evaluate the product_manager_knowledge_agent.
# The evaluation_criteria must be the full string:
#                      "The answer should be stories that follow the following structure: " \
#                      "As a [type of user], I want [an action or feature] so that [benefit/value]."
# Pass product_manager_knowledge_agent as the agent_to_evaluate parameter.
persona_product_manager_eval = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria_product_manager = (
    "The answer should be stories that follow the following structure: "
    "As a [type of user], I want [an action or feature] so that [benefit/value]."
)
product_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_product_manager_eval,
    evaluation_criteria_product_manager,
    product_manager_knowledge_agent,
    MAX_EVALUATION_INTERACTIONS,
)

# Program Manager - Knowledge Augmented Prompt Agent
persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = (
    "Features of a product are defined by organizing similar user stories into cohesive groups. "
    "Every product feature MUST be written with these four explicit labels, each at the start of its own line: "
    "'Feature Name:' (a clear, concise title), 'Description:', 'Key Functionality:' and 'User Benefit:'. "
    "The literal label 'Feature Name:' is mandatory for every feature; a numbered or bold heading "
    "without the 'Feature Name:' label is not acceptable."
)
# Instantiate a program_manager_knowledge_agent using 'persona_program_manager' and 'knowledge_program_manager'
# (This is a necessary step before TODO 8. Students should add the instantiation code here.)
program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_program_manager, knowledge_program_manager
)

# Program Manager - Evaluation Agent
persona_program_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."

# TODO: 8 - Instantiate a program_manager_evaluation_agent using 'persona_program_manager_eval' and the evaluation criteria below.
#                      "The answer should be product features that follow the following structure: " \
#                      "Feature Name: A clear, concise title that identifies the capability\n" \
#                      "Description: A brief explanation of what the feature does and its purpose\n" \
#                      "Key Functionality: The specific capabilities or actions the feature provides\n" \
#                      "User Benefit: How this feature creates value for the user"
# Pass program_manager_knowledge_agent as the agent_to_evaluate parameter.
evaluation_criteria_program_manager = (
    "The answer should be product features that follow the following structure: "
    "Feature Name: A clear, concise title that identifies the capability\n"
    "Description: A brief explanation of what the feature does and its purpose\n"
    "Key Functionality: The specific capabilities or actions the feature provides\n"
    "User Benefit: How this feature creates value for the user\n"
    "Strict requirement: EVERY product feature must explicitly start with the literal label "
    "'Feature Name:' followed by the feature title, alongside the literal labels 'Description:', "
    "'Key Functionality:' and 'User Benefit:'. If any feature is introduced by a numbered, bold or "
    "plain heading that does not carry the literal 'Feature Name:' label, or if any feature is "
    "missing one of the other three labels, the answer does NOT meet the criteria: respond 'No' "
    "and state that the missing 'Feature Name:' (or other) labels must be added."
)
program_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_program_manager_eval,
    evaluation_criteria_program_manager,
    program_manager_knowledge_agent,
    MAX_EVALUATION_INTERACTIONS,
)

# Development Engineer - Knowledge Augmented Prompt Agent
persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = "Development tasks are defined by identifying what needs to be built to implement each user story."
# Instantiate a development_engineer_knowledge_agent using 'persona_dev_engineer' and 'knowledge_dev_engineer'
# (This is a necessary step before TODO 9. Students should add the instantiation code here.)
development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_dev_engineer, knowledge_dev_engineer
)

# Development Engineer - Evaluation Agent
persona_dev_engineer_eval = "You are an evaluation agent that checks the answers of other worker agents."
# TODO: 9 - Instantiate a development_engineer_evaluation_agent using 'persona_dev_engineer_eval' and the evaluation criteria below.
#                      "The answer should be tasks following this exact structure: " \
#                      "Task ID: A unique identifier for tracking purposes\n" \
#                      "Task Title: Brief description of the specific development work\n" \
#                      "Related User Story: Reference to the parent user story\n" \
#                      "Description: Detailed explanation of the technical work required\n" \
#                      "Acceptance Criteria: Specific requirements that must be met for completion\n" \
#                      "Estimated Effort: Time or complexity estimation\n" \
#                      "Dependencies: Any tasks that must be completed first"
# Pass development_engineer_knowledge_agent as the agent_to_evaluate parameter.
evaluation_criteria_dev_engineer = (
    "The answer should be tasks following this exact structure: "
    "Task ID: A unique identifier for tracking purposes\n"
    "Task Title: Brief description of the specific development work\n"
    "Related User Story: Reference to the parent user story\n"
    "Description: Detailed explanation of the technical work required\n"
    "Acceptance Criteria: Specific requirements that must be met for completion\n"
    "Estimated Effort: Time or complexity estimation\n"
    "Dependencies: Any tasks that must be completed first"
)
development_engineer_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_dev_engineer_eval,
    evaluation_criteria_dev_engineer,
    development_engineer_knowledge_agent,
    MAX_EVALUATION_INTERACTIONS,
)


# ---------------------------------------------------------------------------
# 3) Support functions (defined before the routes that reference them)
# ---------------------------------------------------------------------------
# Artifacts produced earlier in the workflow, keyed by role. They let later roles
# (Program Manager, Development Engineer) build on the user stories / features
# produced before them. This context is added only inside the support functions;
# it is never fed back into routing_agent.route().
workflow_context = {
    "Product Manager": [],
    "Program Manager": [],
    "Development Engineer": [],
}
# Role that handled each completed step, in execution order (used for plan assembly).
completed_step_roles = []
# The original (short) text of the step currently being routed. Routing may use a
# role-description query, but the support functions must receive the step itself.
current_step = {"text": None}


def _build_query(query, context_sections):
    """Append earlier artifacts (label, text) to a step so the worker has context."""
    parts = [query]
    for label, texts in context_sections:
        if texts:
            parts.append(f"{label}:\n" + "\n\n".join(texts))
    return "\n\n".join(parts)


# Job function persona support functions
# TODO: 11 - Define the support functions for the routes of the routing agent (e.g., product_manager_support_function, program_manager_support_function, development_engineer_support_function).
# Each support function should:
#   1. Take the input query (e.g., a step from the action plan).
#   2. Get a response from the respective Knowledge Augmented Prompt Agent.
#   3. Have the response evaluated by the corresponding Evaluation Agent.
#   4. Return the final validated response.
#
# Per the Phase 2 instructions and rubric, each support function passes the query to
# the EvaluationAgent's evaluate() method; the EvaluationAgent invokes its own worker
# (Knowledge Augmented Prompt Agent) internally, so respond() is not called here.
def product_manager_support_function(query):
    """Define user stories: evaluate the Product Manager agent on the step."""
    evaluation_result = product_manager_evaluation_agent.evaluate(query)
    final_response = evaluation_result["final_response"]
    workflow_context["Product Manager"].append(final_response)
    return final_response


FEATURE_LABELS = ("Feature Name:", "Description:", "Key Functionality:", "User Benefit:")


def features_missing_labels(features_text):
    """Structural check: return the required feature labels that are absent from the artifact."""
    text = features_text or ""
    return [label for label in FEATURE_LABELS if label not in text]


def program_manager_support_function(query):
    """Define product features: evaluate the Program Manager agent, with the user stories as context."""
    format_instruction = (
        "Write every product feature in exactly this structure, with each label at the start of its line:\n"
        "Feature Name: <clear, concise title>\n"
        "Description: <brief explanation>\n"
        "Key Functionality: <specific capabilities>\n"
        "User Benefit: <value for the user>\n"
        "Every feature must start with the literal label 'Feature Name:'."
    )
    enriched_query = _build_query(
        f"{query}\n\n{format_instruction}",
        [("User stories defined earlier in this workflow", workflow_context["Product Manager"])],
    )
    evaluation_result = program_manager_evaluation_agent.evaluate(enriched_query)
    final_response = evaluation_result["final_response"]
    # Structural guard: if the evaluator accepted features without the required labels
    # (notably 'Feature Name:'), send the artifact back through evaluation with explicit
    # correction instructions so the final features carry every required label.
    missing = features_missing_labels(final_response)
    if missing:
        print(f"[Structure check] Product features are missing label(s): {', '.join(missing)}. Refining.")
        correction_query = (
            f"The original prompt was: {enriched_query}\n"
            f"The response to that prompt was: {final_response}\n"
            f"It has been evaluated as incorrect.\n"
            f"Make only these corrections, do not alter content validity: add the missing label(s) "
            f"{', '.join(missing)} so that EVERY product feature explicitly starts with "
            f"'Feature Name: <title>' and includes 'Description:', 'Key Functionality:' and 'User Benefit:'."
        )
        evaluation_result = program_manager_evaluation_agent.evaluate(correction_query)
        final_response = evaluation_result["final_response"]
        missing = features_missing_labels(final_response)
        if missing:
            logger.warning("Product features still missing label(s) after refinement: %s", ", ".join(missing))
    workflow_context["Program Manager"].append(final_response)
    return final_response


def development_engineer_support_function(query):
    """Define engineering tasks: evaluate the Development Engineer agent, with stories/features as context."""
    enriched_query = _build_query(
        query,
        [
            ("User stories defined earlier in this workflow", workflow_context["Product Manager"]),
            ("Product features defined earlier in this workflow", workflow_context["Program Manager"]),
        ],
    )
    evaluation_result = development_engineer_evaluation_agent.evaluate(enriched_query)
    final_response = evaluation_result["final_response"]
    workflow_context["Development Engineer"].append(final_response)
    return final_response


def _tracked(role_name, support_function):
    """Wrap a support function so the role that handled a routed step is recorded."""
    def route_handler(query):
        completed_step_roles.append(role_name)
        step_query = current_step["text"] if current_step["text"] is not None else query
        return support_function(step_query)
    return route_handler


# ---------------------------------------------------------------------------
# 4) Routing Agent
# ---------------------------------------------------------------------------
# Routing Agent
# TODO: 10 - Instantiate a routing_agent. You will need to define a list of agent dictionaries (routes) for Product Manager, Program Manager, and Development Engineer. Each dictionary should contain 'name', 'description', and 'func' (linking to a support function). Assign this list to the routing_agent's 'agents' attribute.
routes = [
    {
        "name": "Product Manager",
        # Route descriptions are semantically rich and distinct so that the embedding
        # cosine similarity alone routes each workflow step to the right role. The
        # steps are routed on their own text (no keyword rewriting).
        "description": (
            "Product Manager: define the user stories of the product and identify the personas "
            "(types of users) who will use or interact with it. User stories are written from the "
            "user's perspective as 'As a [persona], I want [action], so that [desired outcome]', "
            "capturing each persona's needs, goals and desired outcomes."
        ),
        "func": _tracked("Product Manager", product_manager_support_function),
    },
    {
        "name": "Program Manager",
        "description": (
            "Program Manager: define the product features by grouping related user stories into "
            "distinct product features and capabilities. Each feature is described with a feature "
            "name, a description, its key functionality and the user benefit it provides."
        ),
        "func": _tracked("Program Manager", program_manager_support_function),
    },
    {
        "name": "Development Engineer",
        "description": (
            "Development Engineer: define and break down the engineering development tasks and "
            "technical work items needed to build and implement each user story, with task IDs, "
            "technical descriptions, acceptance criteria, estimated effort and dependencies; also "
            "compile the user stories, product features and engineering tasks into a comprehensive "
            "development plan and implementation schedule."
        ),
        "func": _tracked("Development Engineer", development_engineer_support_function),
    },
]
routing_agent = RoutingAgent(openai_api_key, routes)
routing_agent.agents = routes


# ---------------------------------------------------------------------------
# 5) Plan assembly helpers
# ---------------------------------------------------------------------------
PLAN_SECTIONS = [
    ("User Stories", "Product Manager"),
    ("Product Features", "Program Manager"),
    ("Engineering Tasks", "Development Engineer"),
]


def infer_role_from_content(text):
    """Fallback classification of an artifact by its required structure markers."""
    text = text or ""
    if "Task ID:" in text:
        return "Development Engineer"
    if "Feature Name:" in text:
        return "Program Manager"
    if "As a " in text:
        return "Product Manager"
    return None


def assemble_project_plan(completed_steps, step_roles):
    """Group completed artifacts by the role that produced them, in plan-section order."""
    grouped = {role: [] for _, role in PLAN_SECTIONS}
    unassigned = []
    for index, artifact in enumerate(completed_steps):
        role = step_roles[index] if index < len(step_roles) else None
        # Prefer the structural markers when they clearly identify the artifact type.
        role = infer_role_from_content(artifact) or role
        if role in grouped:
            grouped[role].append(artifact)
        else:
            unassigned.append(artifact)
    return grouped, unassigned


def print_project_plan(completed_steps, step_roles):
    """Print one consolidated project plan with labelled sections."""
    grouped, unassigned = assemble_project_plan(completed_steps, step_roles)
    # TODO: 13 - Implement the assembly step used by TODO 12 step 4.
    print("\n" + "=" * 70)
    print("*** Consolidated Project Plan: Email Router ***")
    print("=" * 70)
    for section, role in PLAN_SECTIONS:
        print(f"\n--- {section} ({role}) ---")
        if grouped[role]:
            for artifact in grouped[role]:
                print(artifact)
                print()
        else:
            print("(No output was produced for this section.)")
    if unassigned:
        print("\n--- Additional Notes ---")
        for artifact in unassigned:
            print(artifact)
    print("=" * 70)
    print("*** End of Consolidated Project Plan ***")
    print("=" * 70)


# ---------------------------------------------------------------------------
# 6) Workflow execution
# ---------------------------------------------------------------------------
# Run the workflow

print("\n*** Workflow execution started ***\n")
# Workflow Prompt
# ****
workflow_prompt = "Produce a complete project plan for the Email Router product, including user stories, product features, and engineering tasks."
# ****
print(f"Task to complete in this workflow, workflow prompt = {workflow_prompt}")

print("\nDefining workflow steps from the workflow prompt")
# TODO: 12 - Implement the workflow.
#   1. Use the 'action_planning_agent' to extract steps from the 'workflow_prompt'.
#   2. Initialize an empty list to store 'completed_steps'.
#   3. Loop through the extracted workflow steps:
#      a. For each step, use the 'routing_agent' to route the step to the appropriate support function.
#      b. Append the result to 'completed_steps'.
#      c. Print information about the step being executed and its result.
#   4. After the loop, assemble the completed steps into a single consolidated project plan with
#      clearly labelled sections for user stories, product features, and engineering tasks, and
#      print that plan. Do not print only the last completed step.
#
# TODO: 13 - Implement the assembly step used by TODO 12 step 4.
#   Group the entries in 'completed_steps' by the role that produced them and print one plan, e.g.:
#
#       print("\n*** Consolidated Project Plan ***\n")
#       for section in ("User Stories", "Product Features", "Engineering Tasks"):
#           print(f"--- {section} ---")
#           # print the completed_steps belonging to this section
#
#   Keep the routing input separate from this assembly: route on the short step text only, and do
#   not feed accumulated context back into 'routing_agent.route()'.


def ensure_plan_coverage(workflow_steps):
    """Make sure the plan covers user stories, features and tasks.

    The Action Planning Agent normally returns the three steps. If it returns nothing,
    or misses one of the three artifact types, add the missing canonical step(s) so the
    consolidated plan is complete.
    """
    canonical_steps = {
        "stories": "Define the user stories for the Email Router product",
        "features": "Define the product features for the Email Router product by grouping related user stories",
        "tasks": "Define the engineering development tasks for each user story of the Email Router product",
    }
    steps = list(workflow_steps or [])
    if not steps:
        logger.warning("Action Planning Agent returned no steps; using the default plan steps.")
    joined = " ".join(steps).lower()
    for keyword, default_step in canonical_steps.items():
        singular = keyword[:-1]  # story / feature / task
        if singular not in joined:
            logger.info("Adding missing workflow step: %s", default_step)
            steps.append(default_step)
    # Keep the natural order: stories -> features -> tasks.
    order = {"stor": 0, "feat": 1, "task": 2}
    def sort_key(step):
        lowered = step.lower()
        for key, value in order.items():
            if key in lowered:
                return value
        return 3
    return sorted(steps, key=sort_key)


def main():
    """Run the agentic workflow and print the consolidated project plan."""
    try:
        workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
    except Exception as error:  # network/API failure: fall back to default steps
        logger.error("Action planning failed (%s); using default plan steps.", error)
        workflow_steps = []
    workflow_steps = ensure_plan_coverage(workflow_steps)

    print("\nWorkflow steps defined by the Action Planning Agent:")
    for index, step in enumerate(workflow_steps, start=1):
        print(f"  {index}. {step}")

    completed_steps = []
    for index, step in enumerate(workflow_steps, start=1):
        print("\n" + "-" * 70)
        print(f"Executing workflow step {index}/{len(workflow_steps)}: {step}")
        print("-" * 70)
        try:
            # Route on the short step text only (no accumulated context, no keyword
            # rewriting): the RoutingAgent's embedding cosine similarity against the
            # route descriptions selects the role.
            current_step["text"] = step
            step_result = routing_agent.route(step)
        except Exception as error:
            logger.error("Step %d failed: %s", index, error)
            step_result = f"(Step failed: {error})"
            completed_step_roles.append(None)
        completed_steps.append(step_result)
        print(f"\nResult of workflow step {index}:\n{step_result}")

    # Assemble and print ONE consolidated plan containing every completed step.
    print_project_plan(completed_steps, completed_step_roles)
    print("\n*** Workflow execution completed ***", flush=True)
    sys.stdout.flush()
    return completed_steps


if __name__ == "__main__":
    main()
