"""
全局配置系统（支持多模型路由与自动环境变量探测）。

设计亮点（对应学习笔记第 1 层 & 工程层）：
1. 文本推理模型（Text LLM）与视觉感知模型（Vision LLM）解耦：
   - 你可以用性价比极高的 DeepSeek-Chat 驱动「翻译/校对/术语/审校 Agent」，
   - 同时用 Qwen-VL / Gemini / GPT-4o / 本地 manga-ocr（RTX 5060）处理图像识别。
2. 自动向上查找父目录的 `.env`（无需重复复制 API Key）。
3. 所有超参数（步数熔断、Token 预算、风险确认策略、字号上下限）统一收口，杜绝魔法数字。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_env_files() -> None:
    """按优先级加载项目目录与父目录的 .env 文件（不覆盖已设置的系统环境变量）。"""
    candidates = [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT.parent / ".env",
    ]
    for env_path in candidates:
        if env_path.exists():
            load_dotenv(env_path, override=False)


_load_env_files()


class ModelEndpointConfig(BaseModel):
    """单个模型端点配置（兼容 OpenAI 协议与 Anthropic 原生协议）。"""

    provider: Literal["openai_compatible", "anthropic", "mock"] = "openai_compatible"
    model: str = "deepseek-chat"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com/v1"
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout_seconds: float = 90.0
    max_retries: int = 3
    # 估算成本（美元 / 1M tokens），用于可观测性报表统计
    input_cost_per_million: float = 0.27
    output_cost_per_million: float = 1.10

    @property
    def is_configured(self) -> bool:
        if self.provider == "mock":
            return True
        return bool(self.api_key and self.api_key.strip() and not self.api_key.startswith("your-"))


class AgentControlConfig(BaseModel):
    """第 2 层：Agent 控制层超参数与熔断保护配置。"""

    max_steps: int = 12
    max_total_tokens: int = 60_000
    max_consecutive_tool_errors: int = 3
    context_token_limit: int = 24_000
    context_keep_recent_turns: int = 4
    tool_output_max_chars: int = 3_500
    # 审校 Evaluator-Optimizer 最大修订轮次（显式终止条件，防止无限打回）
    max_proofread_rounds: int = 2
    proofread_pass_score: float = 8.0
    # 风险控制与 HITL（人工确认）
    require_approval_for_high_risk: bool = True
    dry_run: bool = False


class MangaStyleConfig(BaseModel):
    """日本漫画汉化风格与排版偏好。"""

    target_language: str = "简体中文"
    # 敬称策略：
    # - keep_light: 适度保留（前辈、酱、桑、大人视语境自然处理，最符合国内汉化组主流习惯）
    # - localize: 完全本土化（尽量转为中文称呼，如“学长”“小姐”）
    # - otaku_faithful: 忠实保留日式称谓（桑、君、酱、前辈、大人）
    honorific_policy: Literal["keep_light", "localize", "otaku_faithful"] = "keep_light"
    # 是否保留拟声词注释或直接嵌字翻译
    translate_sfx: bool = True
    # 排版方向偏好：auto（根据气泡宽高比与原文方向自动决策）/ vertical / horizontal
    orientation_mode: Literal["auto", "vertical", "horizontal"] = "auto"
    min_font_size: int = 13
    max_font_size: int = 42
    default_font_path: str = ""
    narration_font_path: str = ""
    sfx_font_path: str = ""
    # 气泡内文字安全留白比例
    bubble_padding_ratio: float = 0.12
    # 允许的最严苛溢出阈值（若最小字号仍溢出，Agent 将触发精简重译）
    enable_overflow_feedback: bool = True


class VisionPipelineConfig(BaseModel):
    """检测、OCR 与修图后端选择。"""

    detector_backend: Literal["auto", "vlm", "opencv", "hybrid", "mock"] = "auto"
    ocr_backend: Literal["auto", "vlm", "manga_ocr", "rapidocr", "mock"] = "auto"
    inpaint_backend: Literal["auto", "opencv_telea", "opencv_ns", "solid_fill", "lama"] = "auto"
    # VLM 读图时缩放上限，平衡识别精度与视觉 Token 消耗
    vlm_max_image_dim: int = 1600


class Settings(BaseModel):
    """应用总配置。"""

    workspace_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "workspace")
    traces_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "workspace" / "traces")
    checkpoints_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "workspace" / "checkpoints")
    memory_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "workspace" / "memory")
    demo_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "demo_manga")

    text_llm: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)
    vision_llm: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)
    agent: AgentControlConfig = Field(default_factory=AgentControlConfig)
    manga: MangaStyleConfig = Field(default_factory=MangaStyleConfig)
    vision: VisionPipelineConfig = Field(default_factory=VisionPipelineConfig)

    def ensure_dirs(self) -> None:
        for directory in (
            self.workspace_dir,
            self.traces_dir,
            self.checkpoints_dir,
            self.memory_dir,
            self.demo_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def _normalize_openai_base_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if not url:
        return "https://api.deepseek.com/v1"
    # 如果用户配的是 https://api.deepseek.com，自动兼容 /v1
    if url.endswith("/v1") or url.endswith("/v1beta/openai"):
        return url
    if "deepseek" in url and "/anthropic" not in url:
        return f"{url}/v1"
    return url


def _build_text_llm_from_env() -> ModelEndpointConfig:
    provider = os.getenv("TEXT_LLM_PROVIDER", "").strip().lower()
    if provider == "mock":
        return ModelEndpointConfig(provider="mock", model="mock-manga-translator")

    api_key = (
        os.getenv("TEXT_LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or ""
    ).strip()

    if not provider:
        if os.getenv("ANTHROPIC_API_KEY") and not (
            os.getenv("TEXT_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        ):
            provider = "anthropic"
        else:
            provider = "openai_compatible"

    raw_base = (
        os.getenv("TEXT_LLM_BASE_URL")
        or os.getenv("DEEPSEEK_API_BASE")
        or os.getenv("DEEPSEEK_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or ("https://api.anthropic.com" if provider == "anthropic" else "https://api.deepseek.com/v1")
    )

    if provider == "openai_compatible":
        base_url = _normalize_openai_base_url(raw_base)
    else:
        base_url = raw_base.strip().rstrip("/")

    default_model = "claude-sonnet-4-20250514" if provider == "anthropic" else "deepseek-chat"
    model = os.getenv("TEXT_LLM_MODEL", default_model).strip() or default_model

    return ModelEndpointConfig(
        provider=provider,  # type: ignore[arg-type]
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=float(os.getenv("TEXT_LLM_TEMPERATURE", "0.2")),
        max_tokens=int(os.getenv("TEXT_LLM_MAX_TOKENS", "4096")),
        timeout_seconds=float(os.getenv("TEXT_LLM_TIMEOUT", "90")),
    )


def _build_vision_llm_from_env() -> ModelEndpointConfig:
    provider = os.getenv("VISION_LLM_PROVIDER", "").strip().lower()
    if provider == "mock":
        return ModelEndpointConfig(provider="mock", model="mock-vision-vlm")

    api_key = (
        os.getenv("VISION_LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or ""
    ).strip()

    if not provider:
        if os.getenv("ANTHROPIC_API_KEY") and not (
            os.getenv("VISION_LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("DASHSCOPE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        ):
            provider = "anthropic"
        else:
            provider = "openai_compatible"

    if os.getenv("VISION_LLM_BASE_URL"):
        base_url = os.getenv("VISION_LLM_BASE_URL", "").strip().rstrip("/")
    elif os.getenv("DASHSCOPE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    elif os.getenv("GEMINI_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    elif provider == "anthropic":
        base_url = "https://api.anthropic.com"
    else:
        base_url = "https://api.openai.com/v1"

    if os.getenv("VISION_LLM_MODEL"):
        model = os.getenv("VISION_LLM_MODEL", "").strip()
    elif "dashscope" in base_url:
        model = "qwen-vl-max"
    elif "generativelanguage" in base_url:
        model = "gemini-2.5-flash"
    elif provider == "anthropic":
        model = "claude-sonnet-4-20250514"
    else:
        model = "gpt-4o"

    return ModelEndpointConfig(
        provider=provider,  # type: ignore[arg-type]
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=float(os.getenv("VISION_LLM_TEMPERATURE", "0.1")),
        max_tokens=int(os.getenv("VISION_LLM_MAX_TOKENS", "4096")),
        timeout_seconds=float(os.getenv("VISION_LLM_TIMEOUT", "120")),
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
    )


def build_settings(mock: bool = False) -> Settings:
    """构建配置对象。传入 mock=True 时强制使用离线确定性模拟后端（零 API 费用，适合学习与测试）。"""
    _load_env_files()
    text_llm = (
        ModelEndpointConfig(provider="mock", model="mock-manga-translator")
        if mock
        else _build_text_llm_from_env()
    )
    vision_llm = (
        ModelEndpointConfig(provider="mock", model="mock-vision-vlm")
        if mock
        else _build_vision_llm_from_env()
    )

    vision_cfg = VisionPipelineConfig(
        detector_backend="mock" if mock else os.getenv("DETECTOR_BACKEND", "auto"),  # type: ignore[arg-type]
        ocr_backend="mock" if mock else os.getenv("OCR_BACKEND", "auto"),  # type: ignore[arg-type]
        inpaint_backend=os.getenv("INPAINT_BACKEND", "auto"),  # type: ignore[arg-type]
    )

    manga_cfg = MangaStyleConfig(
        honorific_policy=os.getenv("MANGA_HONORIFIC_POLICY", "keep_light"),  # type: ignore[arg-type]
        orientation_mode=os.getenv("MANGA_ORIENTATION_MODE", "auto"),  # type: ignore[arg-type]
        default_font_path=os.getenv("MANGA_FONT_PATH", ""),
        narration_font_path=os.getenv("MANGA_NARRATION_FONT_PATH", ""),
        sfx_font_path=os.getenv("MANGA_SFX_FONT_PATH", ""),
    )

    agent_cfg = AgentControlConfig(
        max_steps=int(os.getenv("AGENT_MAX_STEPS", "12")),
        max_total_tokens=int(os.getenv("AGENT_MAX_TOKENS", "60000")),
        max_proofread_rounds=int(os.getenv("AGENT_MAX_PROOFREAD_ROUNDS", "2")),
        proofread_pass_score=float(os.getenv("AGENT_PROOFREAD_PASS_SCORE", "8.0")),
        require_approval_for_high_risk=os.getenv("AGENT_REQUIRE_HITL", "true").lower() == "true",
    )

    settings = Settings(
        text_llm=text_llm,
        vision_llm=vision_llm,
        agent=agent_cfg,
        manga=manga_cfg,
        vision=vision_cfg,
    )
    settings.ensure_dirs()
    return settings


@lru_cache(maxsize=4)
def get_settings(mock: bool = False) -> Settings:
    return build_settings(mock=mock)
