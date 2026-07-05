from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields, asdict
from typing import Optional
from config import agent_config



@dataclass
class ModelConfig:
    provider: str = agent_config.model["provider"]
    name: str = agent_config.model["name"]
    base_url: str = agent_config.model["base_url"]
    api_key_value: str = agent_config.model["api_key_value"]
    name_of_env_apikey: str = agent_config.model["name_of_env_apikey"]
    max_tokens: int = agent_config.model["max_tokens"]
    temperature: float = agent_config.model["temperature"]
    streaming: bool = True
    pricing: dict = field(default_factory=lambda: {
        "input_cache_hit": agent_config.model["pricing"]["input_cache_hit"],    # ¥ per 1M tokens
        "input_cache_miss": agent_config.model["pricing"]["input_cache_miss"],    # ¥ per 1M tokens
        "output": agent_config.model["pricing"]["output"],              # ¥ per 1M tokens
    })


@dataclass
class SafetyConfig:
    mode: str = agent_config.safety["mode"]
    whitelist: list[dict] = field(default_factory=lambda: agent_config.safety["whitelist"])
    blacklist: list[dict] = field(default_factory=lambda: agent_config.safety["blacklist"])


@dataclass
class SessionConfig:
    # auto_save: bool = True  # 已移除：不再每轮自动保存，仅在 /exit 时保存
    max_context_tokens: int = agent_config.session["max_context_tokens"]
    summarize_keep_messages: int = agent_config.session["summarize_keep_messages"]



@dataclass
class WorkspaceConfig:
    work_dir: str = agent_config.workspace["work_dir"]
    memory_dir: str = agent_config.workspace["memory_dir"]
    sessions_dir: str = agent_config.workspace["sessions_dir"]


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)


NESTED_CONFIGS: dict[str, type] = {
    "model": ModelConfig,
    "safety": SafetyConfig,
    "session": SessionConfig,
    "workspace": WorkspaceConfig,
}


def _from_dict(cls, data: dict):
    """Create a dataclass instance from a dict, ignoring unknown keys."""
    known = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in data.items() if k in known}
    return cls(**filtered)


class ConfigStore:
    """Load/save application configuration from a JSON file."""

    def __init__(self, config_path: str):
        self._path = config_path
        self._config: Optional[AppConfig] = None

    def _ensure_dir(self):
        # 确保某个文件路径所在的目录存在，如果不存在则自动创建
        os.makedirs(os.path.dirname(self._path), exist_ok=True)

    def load(self) -> AppConfig:
        self._ensure_dir()
        if not os.path.exists(self._path):
            self._config = AppConfig()
            self.save()
            return self._config

        with open(self._path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        parts = {}
        for section, cls in NESTED_CONFIGS.items():
            parts[section] = _from_dict(cls, raw.get(section, {}))
        self._config = AppConfig(**parts)
        return self._config

    def save(self):
        if self._config is None:
            return
        self._ensure_dir()
        raw = {}
        for section in NESTED_CONFIGS:
            raw[section] = asdict(getattr(self._config, section))
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2, ensure_ascii=False)

    def get(self) -> AppConfig:
        if self._config is None:
            return self.load()
        return self._config

    def set(self, key: str, value: object):
        self.get()
        parts = key.split(".", 1)
        if len(parts) == 1:
            setattr(self._config, key, value)
        else:
            section, field_name = parts
            if section in NESTED_CONFIGS:
                setattr(getattr(self._config, section), field_name, value)
        self.save()

    def update_safety(self, mode: str, whitelist: list[dict], blacklist: list[dict]):
        """从 SafetyController 同步安全配置到 config.json。

        由 persist_callback 触发，将运行时修改的 safety 状态写回磁盘。
        """
        self.get()
        self._config.safety.mode = mode
        self._config.safety.whitelist = whitelist
        self._config.safety.blacklist = blacklist
        self.save()
