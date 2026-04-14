"""
MiroFish Engine — the imagination of the Personal Sandbox.

"Miro" = mirror: reflects reality from others' perspectives.
"Fish" = fluid: swims freely through the space of possible futures.

Two capabilities:
  1. OpponentModeling  — who is on the other side, and what are they thinking?
  2. ScenarioImagination — what alternative futures could flip this decision?
"""

import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class OpponentModel:
    name: str
    likely_priorities: Dict[str, float]   # what they care about most
    behavioral_patterns: List[str]         # how they typically act
    estimated_strategy: str               # their probable overall play
    vulnerability: Optional[str] = None   # where they are exposed


@dataclass
class Scenario:
    name: str
    description: str
    probability: float                    # 0–1 subjective likelihood
    key_difference: str                   # core change vs. base case
    implications: Dict[str, str] = field(default_factory=dict)  # option → impact


@dataclass
class MiroFishResult:
    has_opponent: bool
    opponent: Optional[OpponentModel]
    scenarios: List[Scenario]
    imagination_summary: str              # one-paragraph synthesis


class MiroFishEngine:
    """
    Uses an LLM to:
      - detect whether adversarial / counterparty dynamics are present
      - model the opponent's priorities and strategy
      - generate plausible alternative scenarios that could shift the outcome
    """

    def __init__(self, llm_client, model_name: str):
        self.client = llm_client
        self.model = model_name

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def imagine(
        self,
        context: str,
        options: List[str],
        progress_callback=None,
    ) -> MiroFishResult:
        """
        Entry point: given the decision context and candidate options,
        return a full MiroFish analysis.
        """
        if progress_callback:
            progress_callback(None, "MiroFish：正在检测对手动态…")

        opponent = self._model_opponent(context, options)

        if progress_callback:
            progress_callback(None, "MiroFish：正在想象替代场景…")

        scenarios = self._generate_scenarios(context, options, n=3)

        summary = self._synthesize(context, opponent, scenarios)

        return MiroFishResult(
            has_opponent=opponent is not None,
            opponent=opponent,
            scenarios=scenarios,
            imagination_summary=summary,
        )

    def simulate_reaction(
        self, opponent: OpponentModel, our_action: str, context: str
    ) -> str:
        """
        Given our chosen action and the opponent model,
        predict their most likely reaction.
        """
        prompt = f"""对手信息：
- 名称：{opponent.name}
- 优先级：{json.dumps(opponent.likely_priorities, ensure_ascii=False)}
- 行为模式：{'; '.join(opponent.behavioral_patterns)}
- 整体策略：{opponent.estimated_strategy}

我方行动：{our_action}
决策背景（摘要）：{context[:400]}

请预测对手最可能的反应，返回JSON：
{{
    "immediate_reaction": "即时反应",
    "counter_strategy": "反制策略",
    "cooperation_probability": 0.0,
    "key_risk_for_us": "我方面临的主要风险"
}}"""

        try:
            data = self._call_llm(
                prompt,
                system="你是博弈论专家，根据对手模型预测其对我方行动的反应。简洁、具体。",
            )
            return (
                f"**即时反应**：{data.get('immediate_reaction', '未知')}\n"
                f"**反制策略**：{data.get('counter_strategy', '未知')}\n"
                f"**合作概率**：{data.get('cooperation_probability', 0):.0%}\n"
                f"**我方主要风险**：{data.get('key_risk_for_us', '未知')}"
            )
        except Exception as e:
            return f"反应模拟失败: {e}"

    # ------------------------------------------------------------------ #
    #  Internal imagination steps                                          #
    # ------------------------------------------------------------------ #

    def _model_opponent(
        self, context: str, options: List[str]
    ) -> Optional[OpponentModel]:
        prompt = f"""分析以下决策场景，判断是否存在对手、竞争方或利益相关的第三方：

{context}

我方可选行动：{', '.join(options)}

返回JSON（如不存在对手则 has_opponent 为 false）：
{{
    "has_opponent": true,
    "opponent_name": "名称",
    "likely_priorities": {{"目标A": 0.0, "目标B": 0.0}},
    "behavioral_patterns": ["模式1", "模式2"],
    "estimated_strategy": "对手最可能采取的整体策略",
    "vulnerability": "对手的弱点或盲区（无则 null）"
}}"""

        try:
            data = self._call_llm(
                prompt,
                system=(
                    "你是博弈论和竞争分析专家。"
                    "判断场景中是否有需要建模的对手或对立方，并推断其行为意图。"
                ),
            )
            if not data.get("has_opponent"):
                return None
            return OpponentModel(
                name=data.get("opponent_name", "未知对手"),
                likely_priorities=data.get("likely_priorities", {}),
                behavioral_patterns=data.get("behavioral_patterns", []),
                estimated_strategy=data.get("estimated_strategy", ""),
                vulnerability=data.get("vulnerability"),
            )
        except Exception as e:
            print(f"[MiroFish] 对手建模失败: {e}")
            return None

    def _generate_scenarios(
        self, context: str, options: List[str], n: int = 3
    ) -> List[Scenario]:
        prompt = f"""基于以下决策场景，生成 {n} 个最有可能改变决策结果的替代场景。
每个场景代表一种"如果现实有所不同"的情况。

场景摘要：{context[:500]}
可选方案：{', '.join(options)}

返回JSON：
{{
    "scenarios": [
        {{
            "name": "场景名称",
            "description": "什么发生了变化",
            "probability": 0.0,
            "key_difference": "与基础情况的核心区别",
            "implications": {{
                "{options[0] if options else '方案A'}": "在此场景下的影响"
            }}
        }}
    ]
}}"""

        try:
            data = self._call_llm(
                prompt,
                system=(
                    "你是场景规划专家，擅长想象'如果…则…'的未来。"
                    "生成具体、有区分度的替代场景，覆盖乐观、中性、悲观三种基调。"
                ),
            )
            result = []
            for s in data.get("scenarios", []):
                result.append(
                    Scenario(
                        name=s.get("name", "未命名场景"),
                        description=s.get("description", ""),
                        probability=float(s.get("probability", 0.3)),
                        key_difference=s.get("key_difference", ""),
                        implications=s.get("implications", {}),
                    )
                )
            return result
        except Exception as e:
            print(f"[MiroFish] 场景生成失败: {e}")
            return []

    def _synthesize(
        self,
        context: str,
        opponent: Optional[OpponentModel],
        scenarios: List[Scenario],
    ) -> str:
        if not opponent and not scenarios:
            return "未发现明显对手动态；场景空间较为收敛。"

        parts = []
        if opponent:
            parts.append(
                f"场景中存在对手「{opponent.name}」，"
                f"其核心策略为：{opponent.estimated_strategy}"
            )
            if opponent.vulnerability:
                parts.append(f"对手弱点：{opponent.vulnerability}")

        if scenarios:
            high = max(scenarios, key=lambda s: s.probability)
            parts.append(
                f"最可能的替代场景是「{high.name}」（概率 {high.probability:.0%}）：{high.description}"
            )

        return "。".join(parts) + "。"

    # ------------------------------------------------------------------ #
    #  LLM helper                                                          #
    # ------------------------------------------------------------------ #

    def _call_llm(self, prompt: str, system: str) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1200,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        return json.loads(raw)
