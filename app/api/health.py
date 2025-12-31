\
from fastapi import APIRouter
from app.schemas.response import success_response

router = APIRouter(prefix="/api", tags=["health"])

@router.get("/health")
def health():
    return success_response(message="Service running", data={"service":"brain-tumor-rag"})
