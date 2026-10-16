"""Snapshot of notes-app-clean/src/db_sql/pdf_question_import.py ParsedDraft v1.

Used to verify parser HTTP payloads against the strict receiver contract.
"""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, StrictInt

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')

class Option(StrictModel):
    key: str = Field(pattern=r'^[A-H]$')
    text: str = Field(max_length=4000)

class Question(StrictModel):
    key: str = Field(pattern=r'^q\d+$')
    source_number: str = Field(max_length=64)
    title: str = Field(max_length=255)
    stem: str = Field(max_length=20000)
    kind: Literal['choice','free_response']
    option_mode: Literal['text','image'] = 'text'
    options: list[Option] = Field(max_length=8)
    asset_keys: list[str] = Field(max_length=30)
    group_key: str | None
    source_pages: list[StrictInt] = Field(min_length=1,max_length=300)
    source_block_ids: list[str] = Field(max_length=1000)
    correct_answer: str = Field(max_length=20000)
    explanation: str = Field(max_length=20000)
    student_answer: str = Field(max_length=20000)
    warnings: list[str] = Field(max_length=30)
    answer_status: Literal['provided','missing']
    standalone_material_text: str = Field(default='', max_length=50000)
    standalone_asset_keys: list[str] = Field(default_factory=list,max_length=30)

class Group(StrictModel):
    key: str = Field(pattern=r'^g\d+$')
    title: str = Field(max_length=255)
    material_text: str = Field(max_length=50000)
    asset_keys: list[str] = Field(max_length=30)
    block_ids: list[str] = Field(max_length=1000)
    decision: Literal['suggested','candidate']
    question_keys: list[str] = Field(max_length=500)
    warnings: list[str] = Field(max_length=30)

class Asset(StrictModel):
    key: str = Field(pattern=r'^asset-[a-f0-9]{24}$')
    sha256: str = Field(pattern=r'^[a-f0-9]{64}$')
    mime: Literal['image/jpeg','image/png']
    width: StrictInt = Field(ge=1,le=10000)
    height: StrictInt = Field(ge=1,le=10000)
    page_number: StrictInt = Field(ge=1,le=300)
    bbox: list[float] = Field(min_length=4,max_length=4)
    content_base64: str = Field(max_length=8*1024*1024)

class ParsedDraft(StrictModel):
    schema_version: Literal['pdf-question-draft-v1']
    filename: str = Field(max_length=255)
    source_sha256: str = Field(pattern=r'^[a-f0-9]{64}$')
    page_count: StrictInt = Field(ge=1,le=300)
    mineru_version: str = Field(max_length=40)
    groups: list[Group] = Field(max_length=500)
    questions: list[Question] = Field(min_length=1,max_length=500)
    assets: list[Asset] = Field(max_length=500)
    notices: list[str] = Field(max_length=30)
