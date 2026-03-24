import os
import json
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from torch.utils.data import Dataset

class TextDataset(Dataset):
    """
    custom pytorch dataset to handle tokenized queries and their integer labels.
    """
    def __init__(self, encodings: dict, labels: list):
        #initialize with tokenized inputs and mapped labels
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx: int) -> dict:
        #returns a single dictionary item for the trainer
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self) -> int:
        #returns total number of samples
        return len(self.labels)

def train_and_save_classifier(data_path: str, model_save_dir: str) -> None:
    """
    loads the dataset, tokenizes queries, fine-tunes a micro transformer (tinybert),
    and saves the model artifacts for cpu inference.

    args:
        data_path (str): path to the input csv dataset.
        model_save_dir (str): directory to save the trained model.
    """
    #create directory if it does not exist
    os.makedirs(model_save_dir, exist_ok=True)

    #load data
    print(f"loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    #extract unique categories and create a mapping to integers
    categories = df['Category'].unique().tolist()
    label2id = {category: idx for idx, category in enumerate(categories)}
    id2label = {idx: category for category, idx in label2id.items()}
    print(f"category mapping created: {label2id}")

    #apply mapping to create a new label column
    df['label'] = df['Category'].map(label2id)

    #split data into training and validation sets
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['Query'].tolist(),
        df['label'].tolist(),
        test_size=0.2,
        random_state=42
    )

    #use tinybert: incredibly lightweight (17mb) and perfect for cpu training
    model_name = "prajjwal1/bert-tiny"
    print(f"loading tokenizer and model ({model_name})...")
    
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(categories),
        id2label=id2label,
        label2id=label2id,
        use_safetensors=False 
    )

    #tokenize texts
    print("tokenizing datasets...")
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

    #create dataset objects
    train_dataset = TextDataset(train_encodings, train_labels)
    val_dataset = TextDataset(val_encodings, val_labels)

    #define training arguments optimized for a fast cpu run
    training_args = TrainingArguments(
        output_dir=os.path.join(model_save_dir, "checkpoints"),
        num_train_epochs=5, #increased to 5 because the model is so fast
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir=os.path.join(model_save_dir, "logs"),
        logging_steps=10,
        use_cpu=True,
        load_best_model_at_end=True
    )

    #initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer
    )

    #train the model
    print("starting tinybert model training...")
    trainer.train()

    #save the best model and tokenizer
    print(f"saving model and tokenizer to {model_save_dir}...")
    model.save_pretrained(model_save_dir)
    tokenizer.save_pretrained(model_save_dir)

    #save the label mapping
    mapping_path = os.path.join(model_save_dir, "label_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump({"id2label": id2label, "label2id": label2id}, f)
        
    print("training complete and transformer artifacts saved successfully.")

if __name__ == "__main__":
    #dynamically resolve absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_file = os.path.abspath(os.path.join(script_dir, "..", "data", "data.csv"))
    save_directory = os.path.abspath(os.path.join(script_dir, "..", "models", "text_classifier"))
    
    #execute the training pipeline
    train_and_save_classifier(dataset_file, save_directory)