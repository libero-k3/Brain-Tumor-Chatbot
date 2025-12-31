\
from typing import Any, List, Optional
from pydantic import BaseModel

class ErrorItem(BaseModel):
    field: str
    message: str

class APIResponse(BaseModel):
    statusCode: int
    success: bool
    message: str
    data: Any = None
    errors: Optional[List[ErrorItem]] = None

def success_response(message: str="OK", data: Any=None, status_code: int=200) -> dict:
    return APIResponse(statusCode=status_code, success=True, message=message, data=data).model_dump()

def error_response(message: str="Error", errors: Optional[List[ErrorItem]]=None, status_code: int=400) -> dict:
    return APIResponse(statusCode=status_code, success=False, message=message, data=None, errors=errors).model_dump()
