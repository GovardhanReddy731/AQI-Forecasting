"""
Configuration Loader Module
Provides centralized access to project settings defined in configs/config.yaml.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


class ConfigManager:
    """Manages loading, validation, and querying of project configuration."""

    _instance: Optional["ConfigManager"] = None
    _config: Dict[str, Any] = {}

    def __new__(cls, config_path: Optional[str] = None) -> "ConfigManager":
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
            cls._instance._load_config(config_path)
        return cls._instance

    def _load_config(self, config_path: Optional[str] = None) -> None:
        if config_path is None:
            # Default to configs/config.yaml relative to project root
            base_dir = Path(__file__).resolve().parent.parent.parent
            config_path = str(base_dir / "configs" / "config.yaml")

        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")

        with open(path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f)

    @property
    def config(self) -> Dict[str, Any]:
        """Returns the full raw configuration dictionary."""
        return self._config

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Retrieves a nested configuration value using dot notation (e.g. 'forecasting.horizons').
        """
        keys = key_path.split(".")
        val = self._config
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val

    @property
    def horizons(self) -> List[int]:
        """Returns the list of forecasting horizons in hours."""
        return self.get("forecasting.horizons", [1, 3, 6, 12, 24, 48, 72, 168])

    @property
    def candidate_stations(self) -> List[Dict[str, str]]:
        """Returns candidate CAAQMS monitoring stations in Bengaluru."""
        return self.get("candidate_stations", [])

    @property
    def cpcb_breakpoints(self) -> Dict[str, List[List[float]]]:
        """Returns the official CPCB breakpoint tables."""
        return self.get("cpcb_standards.breakpoints", {})

    @property
    def cpcb_averaging_hours(self) -> Dict[str, int]:
        """Returns pollutant-specific averaging durations in hours."""
        return self.get("cpcb_standards.averaging_hours", {})

    @property
    def health_categories(self) -> List[Dict[str, Any]]:
        """Returns official CPCB health categories and public guidance."""
        return self.get("health_categories", [])


def get_config(config_path: Optional[str] = None) -> ConfigManager:
    """Helper factory function to get the ConfigManager singleton."""
    return ConfigManager(config_path)
