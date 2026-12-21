# Test script for DirectPromptAgent class

# TODO: 1 - Import the DirectPromptAgent class from workflow_agents.base_agents
from workflow_agents.base_agents import DirectPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# TODO: 2 - Load the OpenAI API key from the environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the Capital of France?"

# TODO: 3 - Instantiate the DirectPromptAgent as direct_agent
direct_agent = DirectPromptAgent(openai_api_key)
# TODO: 4 - Use direct_agent to send the prompt defined above and store the response
direct_agent_response = direct_agent.respond(prompt)

# Print the response from the agent
print(f"Prompt: {prompt}")
print(f"DirectPromptAgent response: {direct_agent_response}")

# TODO: 5 - Print an explanatory message describing the knowledge source used by the agent to generate the response
print(
    "Knowledge source: The DirectPromptAgent sends the prompt to the LLM (gpt-4.1-mini) "
    "without any system prompt, persona, or external knowledge, so the answer comes solely "
    "from the general knowledge the selected LLM learned during its pre-training."
)
