"""
Ontology Engine — the memory of the Personal Sandbox.

Knows who you are: your risk profile, what you value, what domains you
navigate, and how your preferences have evolved across past decisions.
Every decision updates the ontology; every future decision is enriched by it.
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional


@dataclass
class UserKnowledge:
    # Core identity
    risk_profile: str = "balanced"           # conservative / balanced / aggressive

    # What the user cares about, learned from decision factor weights
    # key: factor name, value: exponential moving average of weight
    value_weights: Dict[str, float] = field(default_factory=dict)

    # Domains the user has made decisions in and their frequency
    domain_frequency: Dict[str, int] = field(default_factory=dict)

    # Stable preferences inferred from user_profile fields
    preferences: Dict[str, Any] = field(default_factory=dict)

    # Named entities (schools, companies, people) encountered across decisions
    # key: entity name, value: {type, attributes, last_seen}
    known_entities: Dict[str, Dict] = field(default_factory=dict)

    decision_count: int = 0
    last_updated: float = field(default_factory=time.time)


class OntologyEngine:
    """
    Persistent user-knowledge store.
    Enriches incoming questions with what it knows about the user,
    and updates itself after each decision.
    """

    def __init__(self, storage_path: str = "./data/ontology.json"):
        self.storage_path = storage_path
        os.makedirs(os.path.dirname(storage_path), exist_ok=True)
        self.knowledge = self._load()

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def enrich_question(self, question: str) -> str:
        """
        Prepend relevant user context to the raw question so that every
        downstream LLM call benefits from accumulated self-knowledge.
        Returns the original question unchanged if the ontology is empty.
        """
        if not self.knowledge.decision_count:
            return question

        parts: List[str] = []

        if self.knowledge.risk_profile != "balanced":
            parts.append(f"用户风险偏好：{self.knowledge.risk_profile}")

        if self.knowledge.value_weights:
            top = sorted(
                self.knowledge.value_weights.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:4]
            parts.append("用户历史上最重视：" + "、".join(f"{k}({v:.2f})" for k, v in top))

        if self.knowledge.preferences:
            relevant = {
                k: v for k, v in self.knowledge.preferences.items()
                if isinstance(v, str) and k != "risk_preference"
            }
            if relevant:
                parts.append("用户偏好：" + json.dumps(relevant, ensure_ascii=False))

        if not parts:
            return question

        return question + "\n\n[沙盘记忆 · 用户背景]\n" + "\n".join(parts)

    def update_from_decision(
        self,
        domain: str,
        user_profile: Dict[str, Any],
        decision_weights: Dict[str, float],
        known_entities: Optional[List[str]] = None,
    ):
        """
        Called after each decision to update the ontology.
        Uses an exponential moving average so recent decisions matter more.
        """
        self.knowledge.decision_count += 1

        # Risk profile: take the latest signal
        risk = user_profile.get("risk_preference", "balanced").lower()
        if risk in ("conservative", "balanced", "aggressive"):
            self.knowledge.risk_profile = risk

        # Value weights: EMA with α = 0.35
        alpha = 0.35
        for factor, w in decision_weights.items():
            old = self.knowledge.value_weights.get(factor, 0.0)
            self.knowledge.value_weights[factor] = round(
                alpha * w + (1 - alpha) * old, 4
            )

        # Domain frequency
        self.knowledge.domain_frequency[domain] = (
            self.knowledge.domain_frequency.get(domain, 0) + 1
        )

        # Stable preferences (non-risk fields)
        for k, v in user_profile.items():
            if k != "risk_preference":
                self.knowledge.preferences[k] = v

        # Named entities
        for entity in (known_entities or []):
            if entity and entity not in self.knowledge.known_entities:
                self.knowledge.known_entities[entity] = {
                    "first_seen": time.strftime("%Y-%m-%d"),
                    "count": 0,
                }
            if entity:
                self.knowledge.known_entities[entity]["count"] = (
                    self.knowledge.known_entities.get(entity, {}).get("count", 0) + 1
                )

        self.knowledge.last_updated = time.time()
        self._save()

    def get_summary(self) -> str:
        """Human-readable summary of what the ontology currently knows."""
        k = self.knowledge
        if not k.decision_count:
            return "沙盘尚未积累任何记忆。"

        lines = [f"**决策记忆**：已记录 {k.decision_count} 次决策"]
        lines.append(f"**风险偏好**：{k.risk_profile}")

        if k.value_weights:
            top = sorted(k.value_weights.items(), key=lambda x: x[1], reverse=True)[:5]
            lines.append("**核心价值观**：" + "、".join(f"{n}" for n, _ in top))

        if k.domain_frequency:
            top_d = sorted(k.domain_frequency.items(), key=lambda x: x[1], reverse=True)[:3]
            lines.append("**常见决策域**：" + "、".join(f"{d}({c}次)" for d, c in top_d))

        if k.known_entities:
            entities = list(k.known_entities.keys())[:5]
            lines.append("**已知实体**：" + "、".join(entities))

        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def _load(self) -> UserKnowledge:
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return UserKnowledge(**data)
            except Exception:
                pass
        return UserKnowledge()

    def _save(self):
        try:
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(asdict(self.knowledge), f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Ontology] 保存失败: {e}")
