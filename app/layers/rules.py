"""Regex-based rule layer with Unicode/spaced-letter normalisation and base64 decoding."""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_DOT_SPACED_RE = re.compile(r"(?<![a-z0-9])([a-z](?:[._-][a-z]){3,})(?![a-z0-9])")
_SPACE_SPACED_RE = re.compile(r"(?<![a-z0-9])([a-z](?: [a-z]){3,})(?![a-z0-9])")
_WHITESPACE_RE = re.compile(r"\s+")
_B64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/=_-])")


@dataclass(frozen=True)
class CompiledRule:
    """Single named rule with confidence score and compiled regex patterns."""

    name: str
    score: float
    patterns: tuple[re.Pattern[str], ...]


@dataclass(frozen=True)
class RuleResult:
    """Result returned by the rules layer."""

    matched: bool
    score: float
    reason: str | None
    from_base64: bool = False


def normalize_text(text: str) -> str:
    """Apply Unicode NFKC, invisible-char removal, lowercase, and whitespace collapse."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned).lower()
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def collapse_spaced_letters(text: str) -> str:
    """Normalise obfuscated spaced letters (e.g. 'i g n o r e' or 'i.g.n.o.r.e')."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned).lower()
    # Collapse single-space or punctuation-separated single-letter runs of length >= 4
    # while preserving multi-space word gaps before final whitespace collapse.
    cleaned = _DOT_SPACED_RE.sub(lambda m: re.sub(r"[._-]", "", m.group(1)), cleaned)
    cleaned = _SPACE_SPACED_RE.sub(lambda m: m.group(1).replace(" ", ""), cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def extract_base64_payloads(text: str) -> list[str]:
    """Extract and decode printable UTF-8 payloads from base64-like tokens."""
    payloads: list[str] = []
    seen: set[str] = set()
    for match in _B64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        if token in seen:
            continue
        seen.add(token)

        standard = token.replace("-", "+").replace("_", "/")
        pad_len = (-len(standard)) % 4
        if pad_len == 3:
            continue
        padded = standard + ("=" * pad_len)

        try:
            raw_bytes = base64.b64decode(padded, validate=True)
            decoded = raw_bytes.decode("utf-8", errors="strict")
        except Exception:
            continue

        if len(decoded) < 8:
            continue
        printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
        if printable / len(decoded) >= 0.85:
            payloads.append(decoded)
    return payloads


class RuleEngine:
    """Evaluates text against YAML-configured regex rules."""

    def __init__(self, rules: Iterable[CompiledRule], block_threshold: float = 0.9) -> None:
        self.rules = tuple(rules)
        self.block_threshold = float(block_threshold)

    @classmethod
    def from_yaml(cls, path: Path | str, block_threshold: float = 0.9) -> "RuleEngine":
        """Load and compile rules from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        compiled: list[CompiledRule] = []
        for entry in data.get("rules", []):
            patterns = tuple(
                re.compile(pat, re.IGNORECASE) for pat in entry.get("patterns", [])
            )
            compiled.append(
                CompiledRule(
                    name=str(entry["name"]),
                    score=float(entry["score"]),
                    patterns=patterns,
                )
            )
        return cls(compiled, block_threshold=block_threshold)

    def _match_variants(self, variants: list[str]) -> tuple[float, str | None]:
        best_score = 0.0
        best_reason: str | None = None
        for rule in self.rules:
            if rule.score <= best_score:
                continue
            for variant in variants:
                if any(pat.search(variant) for pat in rule.patterns):
                    best_score = rule.score
                    best_reason = rule.name
                    break
        return best_score, best_reason

    def check(self, text: str) -> RuleResult:
        """Check raw text (normalised, de-spaced, and decoded base64) against all rules."""
        norm = normalize_text(text)
        despaced = collapse_spaced_letters(text)
        variants = [norm] if despaced == norm else [norm, despaced]

        best_score, best_reason = self._match_variants(variants)
        from_base64 = False

        for payload in extract_base64_payloads(text):
            b64_norm = normalize_text(payload)
            b64_despaced = collapse_spaced_letters(payload)
            b64_variants = [b64_norm] if b64_despaced == b64_norm else [b64_norm, b64_despaced]
            b64_score, b64_reason = self._match_variants(b64_variants)
            if b64_score > best_score:
                best_score = b64_score
                best_reason = b64_reason
                from_base64 = True

        if best_reason is None:
            return RuleResult(matched=False, score=0.0, reason=None, from_base64=False)
        return RuleResult(
            matched=True,
            score=best_score,
            reason=f"base64:{best_reason}" if from_base64 else best_reason,
            from_base64=from_base64,
        )
