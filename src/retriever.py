import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def load_vector_retriever(faiss_dir: str) -> dict:
    """
    loads the faiss index, the response mapping, and the embedding model into memory.
    
    args:
        faiss_dir (str): directory containing faiss.index and mapping.pkl.
        
    returns:
        dict: a dictionary containing the loaded index, mapping, and embedding model.
    """
    #define file paths
    index_path = os.path.join(faiss_dir, 'faiss.index')
    mapping_path = os.path.join(faiss_dir, 'mapping.pkl')
    
    #ensure files exist before loading
    if not os.path.exists(index_path) or not os.path.exists(mapping_path):
        raise FileNotFoundError(f"faiss index or mapping not found in {faiss_dir}")
        
    #load the faiss index from disk
    index = faiss.read_index(index_path)
    
    #load the list of knowledge base responses that maps to the faiss indices
    with open(mapping_path, 'rb') as f:
        mapping = pickle.load(f)
        
    #load the exact same lightweight embedding model used to build the database
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    return {
        "index": index,
        "mapping": mapping,
        "model": model
    }

def retrieve_knowledge(retriever_dict: dict, query: str) -> str:
    """
    embeds the user query and performs a nearest-neighbor similarity search 
    in the faiss index to retrieve the most relevant official response.
    
    args:
        retriever_dict (dict): dictionary containing the loaded index, mapping, and model.
        query (str): the raw user query text.
        
    returns:
        str: the most relevant response string from the knowledge base.
    """
    index = retriever_dict["index"]
    mapping = retriever_dict["mapping"]
    model = retriever_dict["model"]
    
    #convert the user query into a 1d mathematical vector
    #wrap in a list to process as a batch of 1, outputting a 2d array for faiss
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    #perform similarity search to find the top 1 closest match (k=1)
    k = 1
    distances, indices = index.search(query_embedding, k)
    
    #extract the integer index of the absolute best match
    best_match_index = indices[0][0]
    
    #safety check to ensure a valid index was returned, then retrieve the string
    if best_match_index != -1 and best_match_index < len(mapping):
        best_response = mapping[best_match_index]
    else:
        best_response = "no relevant information found in the knowledge base."
        
    return best_response