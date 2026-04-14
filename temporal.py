"""
Temporal Engine — the continuity of the Personal Sandbox.

Maintains a decision timeline across sessions.
Finds past decisions relevant to the current question and injects them
as context, so each new rehearsal builds on what came before.
"""

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


@dataclass
class DecisionRecord:
    id: str
    timestamp: float
    question: str                    # truncated to 300 chars
    domain: str
    options_considered: List[str]
    best_choice: str
    confidence: str                  # very_high / high / medium / low
    decision_type: str               # static / dynamic
    outcome: Optional[str] = None    # filled in retrospectively by user
    related_to: List[str] = field(default_factory=list)  # IDs of linked decisions


class TemporalEngine:
    """
    Persists and queries the user's decision history.
    Provides two main services:
      1. generate_continuity_context() — enriches a new question with echoes
         from past decisions that are topically related.
      2. record_decision() — stores a completed decision for future recall.
    """

    MAX_RECORDS = 300

    def __init__(self, storage_path: str = "./data/temporal.json"):
        self.storage_path = storage_path
        os.makedirs(os.path.dirname(storage_path), exist_ok=True)
        self.records: List[DecisionRecord] = self._load()

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def record_decision(
        self,
        question: str,
        all_results: List[Dict],
        best_choice: str,
        confidence: str,
        decision_type: str,
        domain: str,
    ) -> str:
        """Store a completed decision. Returns the assigned record ID."""
        related = self._find_related_ids(question)
        rec = DecisionRecord(
            id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            question=question[:300],
            domain=domain,
            options_considered=[r.get("option", "") for r in all_results],
            best_choice=best_choice,
            confidence=confidence,
            decision_type=decision_type,
            related_to=related,
        )
        self.records.append(rec)
        if len(self.records) > self.MAX_RECORDS:
            self.records = self.records[-self.MAX_RECORDS :]
        self._save()
        return rec.id

    def generate_continuity_context(self, question: str, top_k: int = 3) -> str:
        """
        Find past decisions topically related to the current question and
        return a context block that can be prepended to LLM prompts.
        Returns an empty string if no relevant history exists.
        """
        related = self._find_related(question, top_k=top_k)
        if not related:
            return ""

        lines = ["[沙盘记忆 · 历史决策参考]"]
        for rec in related:
            date = time.strftime("%Y-%m-%d", time.localtime(rec.timestamp))
            outcome_note = f" → 实际结果：{rec.outcome}" if rec.outcome else ""
            lines.append(
                f"- {date} [{rec.domain}] {rec.question[:80]}…\n"
                f"  → 当时选择了「{rec.best_choice}」（信心：{rec.confidence}）{outcome_note}"
            )
        return "\n".join(lines)

    def record_outcome(self, decision_id: str, outcome: str) -> bool:
        """Retrospectively record what actually happened after a past decision."""
        for rec in self.records:
            if rec.id == decision_id:
                rec.outcome = outcome
                self._save()
                return True
        return False

    def get_timeline(self) -> List[Dict[str, Any]]:
        """Return all records as dicts, newest first, for UI display."""
        return [
            {
                "id": r.id,
                "日期": time.strftime("%Y-%m-%d %H:%M", time.localtime(r.timestamp)),
                "领域": r.domain,
                "问题摘要": r.question[:70] + ("…" if len(r.question) > 70 else ""),
                "最佳选择": r.best_choice,
                "信心": r.confidence,
                "类型": r.decision_type,
                "实际结果": r.outcome or "—",
            }
            for r in reversed(self.records)
        ]

    def get_stats(self) -> Dict[str, Any]:
        if not self.records:
            return {"total": 0, "domains": {}, "recent": None}
        domains: Dict[str, int] = {}
        for r in self.records:
            domains[r.domain] = domains.get(r.domain, 0) + 1
        return {
            "total": len(self.records),
            "domains": domains,
            "recent": self.records[-1].question[:60] if self.records else None,
        }

    # ------------------------------------------------------------------ #
    #  Similarity & domain inference                                       #
    # ------------------------------------------------------------------ #

    def _find_related(self, question: str, top_k: int = 3) -> List[DecisionRecord]:
        if not self.records:
            return []
        q_words = set(self._tokenize(question))
        scored: List[tuple] = []
        for rec in self.records:
            r_words = set(self._tokenize(rec.question))
            overlap = len(q_words & r_words)
            if overlap >= 2:
                scored.append((overlap, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [rec for _, rec in scored[:top_k]]

    def _find_related_ids(self, question: str) -> List[str]:
        return [r.id for r in self._find_related(question, top_k=2)]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Minimal tokenisation: split on whitespace and punctuation."""
        import re
        return re.findall(r"[\w\u4e00-\u9fff]+", text.lower())

    @staticmethod
    def infer_domain(question: str) -> str:
        q = question.lower()
        if any(w in q for w in ["学校", "教育", "大学", "录取", "高考", "小学"]):
            return "教育"
        if any(w in q for w in ["投资", "股票", "金融", "理财", "基金", "债券"]):
            return "金融"
        if any(w in q for w in ["供应商", "采购", "合同", "谈判", "招标"]):
            return "商业"
        if any(w in q for w in ["游戏", "策略", "对手", "博弈", "竞争", "金币"]):
            return "博弈"
        if any(w in q for w in ["职业", "工作", "跳槽", "晋升", "薪资", "offer"]):
            return "职业"
        if any(w in q for w in ["医疗", "健康", "治疗", "手术", "药"]):
            return "医疗"
        return "综合"

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def _load(self) -> List[DecisionRecord]:
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return [DecisionRecord(**r) for r in data]
            except Exception:
                pass
        return []

    def _save(self):
        try:
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(
                    [asdict(r) for r in self.records],
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception as e:
            print(f"[Temporal] 保存失败: {e}")
