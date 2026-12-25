import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
import logging
from typing import Literal
from pydantic import BaseModel, Field
from src.chat_service import ChatService
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
chat_service = ChatService()
logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)
class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str = "ytrag-api"

class CreateChatResponse(BaseModel):
    chat_id : str  # UUID string

class UploadDocumentResponse(BaseModel):
    chat_id: str
    message: str                 # e.g. "Successfully indexed N new files." / "No new files to upload."
    indexed_files: int | None = None

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    documnet_id: str |None = None

class Source(BaseModel):
    file_name: str | None = None
    page: int | str | None = None  # match actual metadata type emitted by loaders/store

class AskResponse(BaseModel):
    chat_id: str
    question: str
    answer: str
    sources: list[Source]

@app.get("/health", response_model=HealthResponse, status_code=200)
def health_check() -> HealthResponse:
    return HealthResponse(status="ok")

@app.post("/chats", response_model=CreateChatResponse, status_code=201)
def create_chat()-> CreateChatResponse:
    try:
        chat_id = chat_service.create_chat()
        return CreateChatResponse(chat_id=chat_id
            )
    except Exception:
        logger.exception("Unexpected error while creating chat")
        raise HTTPException(status_code=500, detail="Failed to create chat")

@app.post("/chats/{chat_id}/documents", response_model=UploadDocumentResponse)
async def upload_documents(chat_id: str, files: list[UploadFile] = File(...)) -> UploadDocumentResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir_path = Path(temp_dir)
            temp_files: list[tuple[Path, str]] = []
            counter = 1
            for idx, upload in enumerate(files):
                original_filename = Path(upload.filename or "unknown").name
                file_temp_dir = temp_dir_path / str(idx)
                file_temp_dir.mkdir(parents=True, exist_ok=True)

                destination = file_temp_dir / original_filename
                with destination.open("wb") as buffer:
                    shutil.copyfileobj(upload.file, buffer)

                temp_files.append((destination, original_filename))
            indexed_files = chat_service.upload_documents(chat_id, temp_files)
            message = (
                f"Successfully indexed {indexed_files} new files."
                if indexed_files
                else "No new files to upload."
            )
            return UploadDocumentResponse(
                chat_id=chat_id,
                message=message,
                indexed_files=indexed_files,
            )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception:
        logger.exception("Unexpected error while uploading documents for chat %s", chat_id)
        raise HTTPException(status_code=500, detail="Failed to upload documents")
    

@app.post("/chats/{chat_id}/ask", response_model = AskResponse)
def Ask_question(chat_id: str, body:AskRequest)-> AskResponse:
    question = body.question.strip()
    doc_id = body.documnet_id
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        response = chat_service.ask(chat_id, question, doc_id)
        print("[DEBUG] API response:", response)
        print("[DEBUG] API response type:", type(response))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409,detail=str(e))
    except RuntimeError as e:
        # e.g. missing GROQ_API_KEY in RAGSearch init
        raise HTTPException(status_code=503, detail="Answer generation unavailable")
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unexpected error while processing /ask")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your question."
        )
    return AskResponse(chat_id=chat_id,
                       question=question,
                       answer=response.get("answer", ""),
                       sources=response.get("sources", []))
