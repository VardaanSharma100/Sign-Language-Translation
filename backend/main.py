from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import tempfile
import os
from dotenv import load_dotenv

from pipelines.inference import get_translation_from_video

# Initialize FastAPI app
app = FastAPI(
    title="Sign Language Translation API",
    description="API for translating sign language videos to text",
    version="1.0.0"
)

# CORS configuration for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],  # Adjust for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load environment variables
load_dotenv()

# Create temp directory for uploads
TEMP_DIR = Path("temp_uploads")
TEMP_DIR.mkdir(exist_ok=True)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "active",
        "message": "Sign Language Translation API is running",
        "endpoints": {
            "translate": "/api/translate",
            "health": "/"
        }
    }


@app.post("/api/translate")
async def translate_video(file: UploadFile = File(...)):
    """
    Translate sign language video to text
    
    Args:
        file: Video file (mp4, mov, avi, mkv)
    
    Returns:
        {
            "status": "success",
            "translation": "The translated sentence",
            "filename": "original_filename"
        }
    """
    
    # Validate file type
    allowed_types = {".mp4", ".mov", ".avi", ".mkv"}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed types: {', '.join(allowed_types)}"
        )
    
    # Save uploaded file temporarily
    temp_path = TEMP_DIR / file.filename
    
    try:
        # Write file to disk
        contents = await file.read()
        with open(temp_path, "wb") as f:
            f.write(contents)
        
        # Process video
        print(f"Processing video: {file.filename}")
        result = get_translation_from_video(temp_path)
        
        return {
            "status": "success",
            "translation": result,
            "filename": file.filename
        }
    
    except Exception as e:
        print(f"Error processing video: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing video: {str(e)}"
        )
    
    finally:
        # Clean up temp file
        if temp_path.exists():
            os.remove(temp_path)


@app.get("/api/models")
async def get_models():
    """Get information about available models"""
    return {
        "encoder": {
            "type": "MediaPipe Holistic",
            "version": "0.10.10"
        },
        "decoder": {
            "type": "Transformer",
            "vocab_size": 11922
        },
        "groq_model": "llama-3.1-8b-instant"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
