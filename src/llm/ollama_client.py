import os
import ollama

def read_prompt_file(filepath: str) -> str:
    """
    reads the content of a text file to be used as a prompt.

    args:
        filepath (str): the absolute or relative path to the text file.

    returns:
        str: the content of the file as a string.
    """
    #open and read the file contents securely
    with open(filepath, "r", encoding="utf-8") as file:
        return file.read()

def generate_with_ollama(query: str, category: str, kb_response: str) -> str:
    """
    uses a local ollama instance (gemma model) to generate a human-like response
    based on the user query, predicted category, and retrieved knowledge base text.

    args:
        query (str): the original user query.
        category (str): the predicted category from the text classifier.
        kb_response (str): the retrieved official response from the vector db.

    returns:
        str: the generated response from the local large language model.
    """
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

    #call the local ollama service using the gemma model
    #ensure you have run 'ollama run gemma' in your terminal previously
    response = ollama.chat(
        model='gemma',
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}
        ]
    )

    #extract and return the generated text from the response dictionary
    return response['message']['content'].strip()