"""Headline to catalyst category, from a phrase file the owner provides at run time.

The phrase lists are not part of this repository (they are derived from third-party material, a restricted data
class). The classifier reads them from the path in the engine config; without the file there is no classification,
`CatalystRules.load` raises, and no pool is built (so no entry is taken that morning). A headline is read here and
dropped: only a category, a status and a score leave this module, never the text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from quantdesk_core.errors import FailClosedError

QUALIFYING = ("fda_approval", "clinical_study_results", "earnings_release", "price_target_upgrade", "breaking_news")
EXCLUDED = ("buyout_offer", "unconfirmed_rumor")
NO_CATEGORY = "none"


class RulesError(FailClosedError):
    """The phrase file is missing or malformed."""


def _hit(h: str, kws: list[str]) -> bool:
    """Substring match, or regex when the entry starts with 're:'."""
    return any((re.search(k[3:], h) is not None) if k.startswith("re:") else (k in h) for k in kws)


@dataclass(frozen=True)
class CatalystRules:
    doc: Mapping[str, Any]

    @classmethod
    def load(cls, path: Path) -> CatalystRules:
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            for key in (
                "generic_list",
                "buyout_offer",
                "unconfirmed_rumor",
                "offering_dilution",
                "reverse_split",
                "scheduling",
                "generic_pr",
                "hype_only",
                "qualifying",
            ):
                if key not in doc:
                    raise KeyError(key)
        except (OSError, yaml.YAMLError, KeyError, TypeError) as e:
            raise RulesError("CATALYST_RULES_UNREADABLE", e.__class__.__name__) from e
        return cls(doc)

    def classify(self, headline: str) -> str:
        """One category for one headline: the first rule that matches, in the file's documented order."""
        h = f" {headline.lower()} "
        c = self.doc

        def hit(key: str) -> bool:
            return _hit(h, c.get(key, []))

        if hit("generic_list") or hit("commentary"):
            return NO_CATEGORY
        for cat in ("buyout_offer", "unconfirmed_rumor", "offering_dilution", "reverse_split"):
            if _hit(h, c[cat]):
                return cat
        if hit("scheduling") or hit("analyst_negative"):
            return NO_CATEGORY
        for cat in QUALIFYING:
            if _hit(h, c["qualifying"][cat]["kw"]):
                return cat
        if hit("generic_pr"):
            return NO_CATEGORY
        if hit("hype_only"):
            return "hype_only"
        return NO_CATEGORY

    def score(self, category: str) -> float:
        q = self.doc["qualifying"]
        return float(q[category]["score"]) if category in q else 0.0

    def best(self, headlines: list[str]) -> tuple[str, str, float]:
        """(status, category, score) of a name from its headlines. status: excluded for a buyout offer or a lone
        rumour; qualifying when the best category is a required type; otherwise non_qualifying."""
        cats = [self.classify(h) for h in headlines]
        if "buyout_offer" in cats:
            return "excluded", "buyout_offer", -1.0
        qual = sorted(
            ((self.score(c), QUALIFYING.index(c), c) for c in cats if c in QUALIFYING), key=lambda x: (-x[0], x[1])
        )
        if qual:
            return "qualifying", qual[0][2], qual[0][0]
        if "unconfirmed_rumor" in cats:
            return "excluded", "unconfirmed_rumor", -1.0
        other = next((c for c in cats if c != NO_CATEGORY), NO_CATEGORY)
        return "non_qualifying", other, 0.0
