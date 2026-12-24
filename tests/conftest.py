"""Обычные тесты приложения используют явный режим без локальных весов."""

import os

os.environ.setdefault("AGENT_SAFETY_MODE", "rules_only")
