# Test script for AugmentedPromptAgent class

# TODO: 1 - Import the AugmentedPromptAgent class
from workflow_agents.base_agents import AugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Retrieve OpenAI API key from environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"
persona = "You are a college professor; your answers always start with: 'Dear students,'"

# TODO: 2 - Instantiate an object of AugmentedPromptAgent with the required parameters
augmented_agent = AugmentedPromptAgent(openai_api_key, persona)

# TODO: 3 - Send the 'prompt' to the agent and store the response in a variable named 'augmented_agent_response'
augmented_agent_response = augmented_agent.respond(prompt)

# Print the agent's response
print(f"Prompt: {prompt}")
print(f"Persona: {persona}")
print(f"AugmentedPromptAgent response: {augmented_agent_response}")

# TODO: 4 - Add a comment explaining:
# - What knowledge the agent likely used to answer the prompt.
# - How the system prompt specifying the persona affected the agent's response.
#
# Knowledge used: The agent was given no external knowledge, so it answered from the
# general world knowledge stored in the LLM (gpt-4.1-mini) during pre-training.
# Persona effect: The system prompt tells the model to act as a college professor whose
# answers always start with "Dear students," and to forget previous context. As a result,
# the response is phrased in a professorial, teaching tone and begins with "Dear students,",
# unlike the plain answer a direct prompt would produce.

# The same explanation is printed so it appears in the captured terminal output.
print(
    "\nComment - knowledge used: The agent received no external knowledge, so it answered "
    "from the general knowledge the LLM (gpt-4.1-mini) acquired during pre-training."
)
print(
    "Comment - persona impact: The system prompt instructs the model to assume the persona "
    "of a college professor whose answers always start with 'Dear students,' and to forget "
    "previous context, so the response adopts a professorial tone and opens with 'Dear students,'."
)
