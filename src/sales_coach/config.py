"""Application configuration and YAML checklist/pricing loaders."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    sarvam_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = ""

    asr_provider: str = "faster_whisper"  # faster_whisper | groq | gemini | sarvam | auto
    whisper_model_size: str = "base"
    whisper_compute_type: str = "int8"
    intelligence_provider: str = "auto"  # auto | gemini | openai | local_hybrid

    asr_min_logprob: float = -1.15
    asr_max_no_speech_prob: float = 0.65
    unclear_snr_threshold_db: float = 6.0
    grounding_fuzzy_threshold: float = 0.72

    db_path: str = str(DATA_DIR / "sales_coach.db")
    default_checklist_path: str = str(CONFIGS_DIR / "checklist_pharma.yaml")
    pricing_config_path: str = str(CONFIGS_DIR / "pricing_models.yaml")

    def model_post_init(self, __context: Any) -> None:
        if not self.openai_api_key and self.groq_api_key:
            self.openai_api_key = self.groq_api_key.strip()
        if self.openai_api_key.strip().startswith("gsk_") and not self.openai_base_url:
            self.openai_base_url = "https://api.groq.com/openai/v1"
        if not self.openai_model and "groq.com" in self.openai_base_url.lower():
            self.openai_model = "openai/gpt-oss-120b"

        is_render = os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}
        asr = self.asr_provider.strip().lower()
        if asr == "auto" or (is_render and asr == "faster_whisper"):
            if self.openai_api_key and "groq.com" in self.openai_base_url.lower():
                self.asr_provider = "groq"
            elif self.gemini_api_key:
                self.asr_provider = "gemini"
            else:
                self.asr_provider = "faster_whisper"


class ChecklistItemConfig(BaseModel):
    id: str
    name: str
    priority: str
    weight: float = 1.0
    description: str
    completion_criteria: str
    expected_keywords: list[str] = Field(default_factory=list)
    suggested_question: str


class ChecklistConfig(BaseModel):
    template_id: str
    template_name: str
    domain: str
    description: str = ""
    scoring: dict[str, Optional[float]]
    items: list[ChecklistItemConfig]


def load_checklist_config(path: str | Path | None = None) -> ChecklistConfig:
    target = Path(path) if path else CONFIGS_DIR / "checklist_pharma.yaml"
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    with target.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return ChecklistConfig(**data)


def list_checklist_templates() -> list[dict[str, str]]:
    templates = []
    # Prefer pharma template first as primary default
    paths = sorted(CONFIGS_DIR.glob("checklist_*.yaml"), key=lambda p: (0 if "pharma" in p.name else 1, p.name))
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        templates.append(
            {
                "filename": p.name,
                "path": str(p),
                "template_id": raw.get("template_id", p.stem),
                "template_name": raw.get("template_name", p.stem),
                "domain": raw.get("domain", ""),
            }
        )
    return templates


def load_pricing_config(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else CONFIGS_DIR / "pricing_models.yaml"
    with target.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
