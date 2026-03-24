import os
import pickle
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

def build_and_save_vector_db(data_path: str, index_save_dir: str) -> None:
    """
    reads the knowledge base responses from a csv dataset, converts them into
    vector embeddings using a lightweight cpu-friendly transformer model,
    and saves the faiss index and response mapping to disk.

    args:
        data_path (str): path to the input csv dataset.
        index_save_dir (str): directory to save the faiss index and mapping.
    """
    #create directory if it does not exist
    os.makedirs(index_save_dir, exist_ok=True)

    #load the dataset
    print(f"loading data from {data_path}...")
    df = pd.read_csv(data_path)

    #extract unique responses to form the knowledge base
    unique_responses = df['Response'].dropna().unique().tolist()
    print(f"found {len(unique_responses)} unique responses to embed.")

    #load a lightweight, cpu-optimized sentence transformer model
    print("loading embedding model (all-minilm-l6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    #generate embeddings for all unique responses
    print("generating vector embeddings...")
    embeddings = model.encode(unique_responses, convert_to_numpy=True)

    #get the dimension of the embeddings to initialize faiss
    dimension = embeddings.shape[1]

    #initialize faiss index using l2 (euclidean) distance
    print("building faiss index...")
    index = faiss.IndexFlatL2(dimension)
    
    #add embeddings to the index
    index.add(embeddings)

    #save the faiss index to disk
    index_path = os.path.join(index_save_dir, 'faiss.index')
    faiss.write_index(index, index_path)

    #save the mapping of index to the actual text responses
    mapping_path = os.path.join(index_save_dir, 'mapping.pkl')
    with open(mapping_path, 'wb') as f:
        pickle.dump(unique_responses, f)

    print(f"vector database successfully built and saved to {index_save_dir}")

if __name__ == "__main__":
    #get the absolute path of the directory containing this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    
    #this ensures it works regardless of the terminal's current working directory
    dataset_file = os.path.abspath(os.path.join(script_dir, "..", "data", "data.csv"))
    save_directory = os.path.abspath(os.path.join(script_dir, "..", "data", "faiss_index"))
    
    #execute the build process
    build_and_save_vector_db(dataset_file, save_directory)