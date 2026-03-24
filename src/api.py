import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

#importing the processing modules that we will build next
from classifier import load_text_classifier, predict_category
from retriever import load_vector_retriever, retrieve_knowledge
from llm.groq_client import generate_with_groq
from llm.ollama_client import generate_with_ollama

#global dictionary to hold loaded models in memory
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    manages the startup and shutdown lifecycle of the fastapi server.
    loads the tinybert classifier and faiss index into memory exactly once.
    """
    #dynamically resolve paths to the models folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    classifier_path = os.path.join(base_dir, "models", "text_classifier")
    faiss_path = os.path.join(base_dir, "data", "faiss_index")
    
    print("loading ml models into memory...")
    try:
        #these loading functions will be defined in classifier.py and retriever.py
        ml_models["classifier"] = load_text_classifier(classifier_path)
        ml_models["retriever"] = load_vector_retriever(faiss_path)
        print("models loaded successfully! api is ready.")
    except Exception as e:
        print(f"failed to load models: {str(e)}")
        
    yield #server is now running and accepting traffic
    
    #clear memory gracefully on shutdown
    print("shutting down, clearing memory...")
    ml_models.clear()

#initialize the fastapi application
app = FastAPI(
    title="ites ai assistant api",
    description="mini ai-powered ites assistant with classification and rag",
    version="1.0.0",
    lifespan=lifespan
)

class QueryRequest(BaseModel):
    """
    pydantic schema for the incoming post request body.
    """
    query: str
    use_local_llm: bool = False #set to true to use ollama instead of groq

class QueryResponse(BaseModel):
    """
    pydantic schema for the structured api response.
    """
    category: str
    response: str

@app.post("/predict", response_model=QueryResponse)
async def predict_endpoint(request: QueryRequest):
    """
    main endpoint that orchestrates the classification, retrieval, and llm generation.
    """
    #safety check to ensure models are loaded
    if "classifier" not in ml_models or "retriever" not in ml_models:
        raise HTTPException(status_code=500, detail="ml models are not loaded into memory.")
        
    user_query = request.query
    
    #classify the query using tinybert
    category = predict_category(ml_models["classifier"], user_query)
    
    #retrieve the best matching knowledge base response using faiss
    kb_response = retrieve_knowledge(ml_models["retriever"], user_query)
    
    #generate a human-like response using the chosen llm
    try:
        if request.use_local_llm:
            final_response = generate_with_ollama(user_query, category, kb_response)
        else:
            final_response = generate_with_groq(user_query, category, kb_response)
    except Exception as e:
        #if the llm fails (e.g., api key issue), fallback to the raw knowledge base text
        print(f"llm generation failed: {str(e)}")
        final_response = kb_response
        
    return QueryResponse(
        category=category,
        response=final_response
    )

if __name__ == "__main__":
    import uvicorn
    #run the server locally
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)