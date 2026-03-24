import os
import json
import torch
from transformers import BertTokenizer, BertForSequenceClassification

def load_text_classifier(model_dir: str) -> dict:
    """
    loads the trained tinybert model, tokenizer, and label mapping from disk.
    
    args:
        model_dir (str): the directory path where the model artifacts are saved.
        
    returns:
        dict: a dictionary containing the loaded model, tokenizer, and id2label mapping.
    """
    #ensure the directory exists before trying to load
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"model directory not found: {model_dir}")
        
    #load tokenizer and model
    #we explicitly set use_safetensors=false to match the training configuration
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    
    #set model to evaluation mode (disables dropout layers for consistent predictions)
    model.eval()
    
    #load the label mapping we saved during training
    mapping_path = os.path.join(model_dir, "label_mapping.json")
    with open(mapping_path, "r") as f:
        mapping_data = json.load(f)
        #json keys are always strings, so we convert them back to integers
        id2label = {int(k): v for k, v in mapping_data["id2label"].items()}
        
    return {
        "model": model,
        "tokenizer": tokenizer,
        "id2label": id2label
    }

def predict_category(classifier_dict: dict, query: str) -> str:
    """
    takes a user query, processes it through the loaded tinybert model,
    and returns the predicted category label.
    
    args:
        classifier_dict (dict): the dictionary containing model, tokenizer, and mapping.
        query (str): the raw text input from the user.
        
    returns:
        str: the predicted category string.
    """
    model = classifier_dict["model"]
    tokenizer = classifier_dict["tokenizer"]
    id2label = classifier_dict["id2label"]
    
    #tokenize the input text to convert it into tensors
    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    #extract the logits (raw scores for each category)
    logits = outputs.logits
    
    #find the index of the highest score
    predicted_class_id = torch.argmax(logits, dim=-1).item()
    
    #map the index back to the category name (e.g., 'billing')
    predicted_category = id2label[predicted_class_id]
    
    return predicted_category