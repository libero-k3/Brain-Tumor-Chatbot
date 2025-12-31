\
from typing import Any, List, Optional
from pydantic import BaseModel, Field

class ChatTurn(BaseModel):
    user: str
    bot: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatTurn] = Field(default_factory=list)

class Hit(BaseModel):
    score: float
    file: str
    section: str
    chunk: int
    snippet: str
    language: str

class ChatResponse(BaseModel):
    answer: str
    confidence: str
    hits: List[Hit]
    history: List[ChatTurn]

class SearchRequest(BaseModel):
    query: str
    topk: int = 8

class SearchResponse(BaseModel):
    hits: List[Hit]
