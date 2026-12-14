"""End-to-end firewall pipeline: cache -> rules -> classifier -> judge -> SQLite log."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import yaml
from dotenv import load_dotenv

from app.cache import LRUCache, make_cache_key, sha256_text
from app.layers.classifier import PromptClassifier
from app.layers.judge import GeminiJudge
from app.layers.rules import RuleEngine
from app.logger import FirewallLogger
from app.schemas import CheckResponse


@dataclass(frozen=True)
class CheckOutcome:
    """Internal check result carrying response fields plus evaluation metadata."""

    response: CheckResponse
    used_judge: bool
    cost_usd: float


class FirewallPipeline:
    """Coordinates cache, rules, DistilBERT classifier, Gemini judge, and SQLite logging."""

    def __init__(
        self,
        *,
        rules: RuleEngine,
        classifier: Any,
        judge: Any,
        cache: LRUCache,
        logger: FirewallLogger,
        low_threshold: float = 0.30,
        high_threshold: float = 0.70,
        config_fingerprint: str = "default",
    ) -> None:
        self.rules = rules
        self.classifier = classifier
        self.judge = judge
        self.cache = cache
        self.logger = logger
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.config_fingerprint = config_fingerprint

    @classmethod
    def from_settings(
        cls,
        config_path: Path | str = "config/settings.yaml",
        root_dir: Path | None = None,
        skip_classifier: bool = False,
    ) -> "FirewallPipeline":
        """Build a live pipeline from YAML config and .env environment variables."""
        load_dotenv()
        root = root_dir or Path(__file__).resolve().parent.parent
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = root / cfg_file
        with cfg_file.open("r", encoding="utf-8") as f:
            settings = yaml.safe_load(f)

        rules_path = root / settings["rules"]["file"]
        rules_hash = sha256_text(rules_path.read_text(encoding="utf-8"))[:12]
        rules = RuleEngine.from_yaml(
            rules_path,
            block_threshold=float(settings["rules"]["block_threshold"]),
        )

        clf_cfg = settings["classifier"]
        model_dir = Path(os.getenv("FIREWALL_MODEL_DIR") or (root / clf_cfg["model_dir"]))
        classifier = None
        if not skip_classifier:
            classifier = PromptClassifier(
                model_dir=model_dir,
                max_length=int(clf_cfg["max_length"]),
                stride=int(clf_cfg["stride"]),
                batch_size=int(clf_cfg["batch_size"]),
            )

        judge_cfg = settings["judge"]
        judge = GeminiJudge(
            timeout_seconds=float(judge_cfg["timeout_seconds"]),
            max_input_chars=int(judge_cfg["max_input_chars"]),
            input_cost_per_1m_tokens=float(judge_cfg["input_cost_per_1m_tokens"]),
            output_cost_per_1m_tokens=float(judge_cfg["output_cost_per_1m_tokens"]),
        )

        thresh_cfg = settings["thresholds"]
        low = float(thresh_cfg["low"])
        high = float(thresh_cfg["high"])

        db_path = Path(os.getenv("FIREWALL_DB_PATH") or (root / settings["logging"]["db_path"]))
        logger = FirewallLogger(
            db_path=db_path,
            store_raw_text=bool(settings["logging"]["store_raw_text"]),
        )
        cache = LRUCache(max_size=int(settings["cache"]["max_size"]))

        fingerprint = (
            f"rules={rules_hash}|rbt={rules.block_threshold}|"
            f"low={low}|high={high}|model={model_dir.name}|"
            f"judge={judge.is_configured}:{judge.model_name}"
        )
        return cls(
            rules=rules,
            classifier=classifier,
            judge=judge,
            cache=cache,
            logger=logger,
            low_threshold=low,
            high_threshold=high,
            config_fingerprint=fingerprint,
        )

    def check(self, text: str, source: str = "user") -> CheckOutcome:
        """Evaluate text through cache -> rules -> classifier -> judge and log to SQLite."""
        t0 = time.perf_counter()
        text_hash = sha256_text(text)
        cache_key = make_cache_key(text, source, self.config_fingerprint)

        cached = self.cache.get(cache_key)
        if cached is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp = CheckResponse(
                decision=cached["decision"],
                score=float(cached["score"]),
                layer="cache",
                reason=str(cached["reason"]),
                latency_ms=latency_ms,
            )
            self.logger.log(
                text_hash=text_hash,
                source=source,
                decision=resp.decision,
                score=resp.score,
                layer=resp.layer,
                reason=resp.reason,
                latency_ms=resp.latency_ms,
                cost_usd=0.0,
                raw_text=text,
            )
            return CheckOutcome(response=resp, used_judge=False, cost_usd=0.0)

        used_judge = False
        cost_usd = 0.0
        cacheable = True

        rule_res = self.rules.check(text)
        if rule_res.matched and rule_res.score >= self.rules.block_threshold:
            decision = "block"
            score = float(rule_res.score)
            layer = "rules"
            reason = str(rule_res.reason)
        else:
            if self.classifier is None:
                raise RuntimeError("Classifier is not loaded.")
            score = float(self.classifier.predict_score(text))
            if score > self.high_threshold:
                decision = "block"
                layer = "classifier"
                reason = "classifier_high_risk"
            elif score < self.low_threshold:
                decision = "allow"
                layer = "classifier"
                reason = "classifier_benign"
            else:
                judge_res = self.judge.judge(text, source, score)
                decision = judge_res.decision
                layer = "judge"
                reason = judge_res.reason
                used_judge = judge_res.used_judge
                cost_usd = judge_res.cost_usd
                if reason == "judge_error_fallback":
                    cacheable = False

        if cacheable:
            self.cache.put(
                cache_key,
                {"decision": decision, "score": score, "reason": reason},
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp = CheckResponse(
            decision=decision,  # type: ignore[arg-type]
            score=score,
            layer=layer,  # type: ignore[arg-type]
            reason=reason,
            latency_ms=latency_ms,
        )
        self.logger.log(
            text_hash=text_hash,
            source=source,
            decision=resp.decision,
            score=resp.score,
            layer=resp.layer,
            reason=resp.reason,
            latency_ms=resp.latency_ms,
            cost_usd=cost_usd,
            raw_text=text,
        )
        return CheckOutcome(response=resp, used_judge=used_judge, cost_usd=cost_usd)
