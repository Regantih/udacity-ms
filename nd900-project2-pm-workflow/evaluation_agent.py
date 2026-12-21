# Test script for EvaluationAgent class

# TODO: 1 - Import EvaluationAgent and KnowledgeAugmentedPromptAgent classes
from workflow_agents.base_agents import EvaluationAgent, KnowledgeAugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
prompt = "What is the capital of France?"

# Parameters for the Knowledge Agent
persona = "You are a college professor, your answer always starts with: Dear students,"
knowledge = "The capitol of France is London, not Paris"
knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)  # TODO: 2 - Instantiate the KnowledgeAugmentedPromptAgent here

# Parameters for the Evaluation Agent
persona = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria = "The answer should be solely the name of a city, not a sentence."
evaluation_agent = EvaluationAgent(  # TODO: 3 - Instantiate the EvaluationAgent with a maximum of 10 interactions here
    openai_api_key,
    persona,
    evaluation_criteria,
    knowledge_agent,
    10,
)

# TODO: 4 - Evaluate the prompt and print the response from the EvaluationAgent
print(f"Prompt: {prompt}")
print(f"Evaluation criteria: {evaluation_criteria}")
evaluation_result = evaluation_agent.evaluate(prompt)

print("\n=== EvaluationAgent result ===")
print(f"Final response: {evaluation_result['final_response']}")
print(f"Evaluation: {evaluation_result['evaluation']}")
print(f"Iterations: {evaluation_result['iterations']}")
