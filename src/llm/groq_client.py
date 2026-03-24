import os
from groq import Groq
from dotenv import load_dotenv

#load environment variables from .env file to securely get the api key
load_dotenv()

def read_prompt_file(filepath: str) -> str:
    """
    reads the content of a text file to be used as a prompt.

    args:
        filepath (str): the absolute or relative path to the text file.

    returns:
        str: the content of the file as a string.
    """
    with open(filepath, "r", encoding="utf-8") as file:
        return file.read()

def generate_with_groq(query: str, category: str, kb_response: str) -> str:
    """
    uses the groq api (llama-3.1-8b-instant) to generate a human-like response
    based on the user query, predicted category, and retrieved knowledge base text.

    args:
        query (str): the original user query.
        category (str): the predicted category from the text classifier.
        kb_response (str): the retrieved official response from the vector db.

    returns:
        str: the generated response from the large language model.
    """
    #initialize groq client (it automatically looks for GROQ_API_KEY in the environment)
    client = Groq()

    #resolve paths to the prompt files dynamically based on folder structure
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    system_prompt_path = os.path.join(base_dir, "prompts", "system_prompt.txt")
    user_prompt_path = os.path.join(base_dir, "prompts", "user_prompt.txt")

    #read the prompt templates from disk
    system_prompt = read_prompt_file(system_prompt_path)
    user_prompt_template = read_prompt_file(user_prompt_path)

    #inject the real data into the user prompt template using python formatting
    user_prompt = user_prompt_template.format(
        query=query,
        category=category,
        kb_response=kb_response
    )

    #call the groq api using the lightweight llama 3.1 8b instant model
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3, #low temperature keeps the response professional and grounded
        max_tokens=200
    )

    #extract and return the generated text
    return completion.choices[0].message.content.strip()