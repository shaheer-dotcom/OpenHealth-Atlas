"""
jurisdiction_registry.py — Multi-Country Public Health Registry (OpenHealth Atlas)
================================================================================
Central source of truth for supported health guidance scopes.
Provides:
  • JurisdictionConfig — per-country topic patterns, doc-type routing, vocab hints
  • JURISDICTION_REGISTRY — Pakistan, Canada, WHO Global
  • normalize_jurisdiction()  — canonical name resolution
  • get_jurisdiction_config() — safe config lookup
  • build_routing_regexes()   — dynamic regex compilation per country

Field names retain legacy attributes used by the retriever:
  case_*        → Guideline routing (protocols / clinical guidance)
  legislation_* → Factsheet routing (advisories / schedules / FAQs)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class JurisdictionConfig:
    """Complete configuration for one health guidance scope (country or WHO)."""

    canonical_name: str
    aliases: list[str] = field(default_factory=list)

    # Guideline routing signals (disease codes, protocol IDs, etc.)
    case_citation_codes: list[str] = field(default_factory=list)

    # Factsheet / advisory keywords
    legislation_keywords: list[str] = field(default_factory=list)

    # Payload key for structured guideline/factsheet identifiers
    legislation_id_key: str = "act_number"
    legislation_id_pattern: str = r"\b(?:guideline|protocol|advisory)\s*(?:no\.?\s*)?(\d+[\w-]*)\b"
    legislation_label_prefixes: list[str] = field(default_factory=list)
    extra_legislation_keys: list[str] = field(default_factory=list)

    # Vocabulary hints for Gemini query expansion
    legal_vocab_hints: list[str] = field(default_factory=list)

    languages: list[str] = field(default_factory=list)

    # Reused as agency / programme hierarchy in health prompts
    court_hierarchy: list[str] = field(default_factory=list)


JURISDICTION_REGISTRY: dict[str, JurisdictionConfig] = {

    # ── Pakistan ─────────────────────────────────────────────────────────────
    "pakistan": JurisdictionConfig(
        canonical_name="Pakistan",
        aliases=[
            "pakistan", "pak", "islamic republic of pakistan",
            "ministry of health pakistan", "nih pakistan",
        ],
        case_citation_codes=[
            "EPI", "EMR", "NISP", "NIH", "PHRC", "LHW",
            "MNCH", "CMW", "BHU", "RHC", "DHQ", "THQ",
        ],
        legislation_keywords=[
            "guideline", "protocol", "factsheet", "advisory",
            "vaccination", "immunization", "epi", "outbreak",
            "maternal", "neonatal", "dengue", "malaria", "tb",
            "polio", "measles", "heatwave", "nutrition",
        ],
        legislation_id_key="guideline_id",
        legislation_id_pattern=(
            r"\b(?:guideline|protocol|advisory|circular)\s*(?:no\.?\s*)?([A-Za-z0-9][\w-]*)\b"
            r"|\bEPI\b|\bNIH\b"
        ),
        legislation_label_prefixes=["Guideline", "Protocol", "Advisory", "Circular"],
        extra_legislation_keys=["document_id", "topic_code"],
        legal_vocab_hints=[
            "Ministry of National Health Services", "NIH Islamabad",
            "EPI Pakistan", "Lady Health Worker", "BHU", "DHQ",
            "dengue advisory", "polio eradication", "MNCH",
            "expanded programme on immunization",
        ],
        languages=["en", "ur"],
        court_hierarchy=[
            "Ministry of National Health Services, Regulations & Coordination",
            "National Institute of Health (NIH)",
            "Expanded Programme on Immunization (EPI)",
            "Provincial Health Departments",
            "District Health Offices",
        ],
    ),

    # ── Canada ───────────────────────────────────────────────────────────────
    "canada": JurisdictionConfig(
        canonical_name="Canada",
        aliases=[
            "canada", "can", "canadian", "phac",
            "public health agency of canada",
            "health canada", "ontario", "british columbia", "quebec",
        ],
        case_citation_codes=[
            "PHAC", "NACI", "CCDR", "CIG", "CATMAT",
            "FNIHB", "HC", "CPHO",
        ],
        legislation_keywords=[
            "guideline", "advisory", "factsheet", "recommendation",
            "immunization", "vaccine", "outbreak", "surveillance",
            "heat", "cold", "opioid", "mental health", "travel health",
            "naci", "ccdr",
        ],
        legislation_id_key="guideline_id",
        legislation_id_pattern=(
            r"\b(?:NACI|CCDR|PHAC)\b"
            r"|\b(?:guideline|advisory|statement)\s*(?:no\.?\s*)?([A-Za-z0-9][\w-]*)\b"
        ),
        legislation_label_prefixes=["Guideline", "Advisory", "Statement", "NACI"],
        extra_legislation_keys=["document_id", "topic_code"],
        legal_vocab_hints=[
            "Public Health Agency of Canada", "Health Canada",
            "NACI", "Canadian Immunization Guide", "CCDR",
            "Chief Public Health Officer", "travel health notice",
            "immunization schedule",
        ],
        languages=["en", "fr"],
        court_hierarchy=[
            "Health Canada",
            "Public Health Agency of Canada (PHAC)",
            "National Advisory Committee on Immunization (NACI)",
            "Provincial / Territorial Public Health",
            "Local Public Health Units",
        ],
    ),

    # ── WHO Global ───────────────────────────────────────────────────────────
    "who_global": JurisdictionConfig(
        canonical_name="WHO Global",
        aliases=[
            "who global", "who", "world health organization",
            "who international", "global who", "who hq",
            "who geneva",
        ],
        case_citation_codes=[
            "WHO", "IMCI", "EPI", "GMP", "IHR", "ICD",
            "ORS", "PMTCT", "ART", "TB", "NTD",
        ],
        legislation_keywords=[
            "guideline", "factsheet", "recommendation", "protocol",
            "technical guidance", "position paper", "handbook",
            "immunization", "maternal", "newborn", "child health",
            "outbreak", "pandemic", "essential medicines", "water",
            "sanitation", "nutrition", "ncd",
        ],
        legislation_id_key="guideline_id",
        legislation_id_pattern=(
            r"\bWHO(?:[/\s-]*([A-Za-z0-9][\w.-]*))?\b"
            r"|\b(?:guideline|fact\s*sheet|technical\s+guidance)\s*(?:no\.?\s*)?([A-Za-z0-9][\w.-]*)\b"
        ),
        legislation_label_prefixes=["WHO", "Guideline", "Fact sheet", "Technical guidance"],
        extra_legislation_keys=["document_id", "who_code", "isbn"],
        legal_vocab_hints=[
            "World Health Organization", "WHO guideline", "WHO fact sheet",
            "International Health Regulations", "IMCI", "essential medicines",
            "ORS", "immunization agenda", "primary health care",
            "universal health coverage",
        ],
        languages=["en"],
        court_hierarchy=[
            "World Health Organization (Headquarters)",
            "WHO Regional Offices",
            "WHO Country Offices",
            "Technical Advisory Groups",
            "Member State Health Ministries (implementing)",
        ],
    ),
}


_ALIAS_TO_KEY: dict[str, str] = {}
for _jkey, _jcfg in JURISDICTION_REGISTRY.items():
    for _alias in _jcfg.aliases:
        _ALIAS_TO_KEY[_alias.lower().strip()] = _jkey
    _ALIAS_TO_KEY[_jcfg.canonical_name.lower().strip()] = _jkey
    _ALIAS_TO_KEY[_jkey.lower().strip()] = _jkey


def normalize_jurisdiction(value: str) -> str:
    """Convert any alias to the canonical display name."""
    key = (value or "").strip().lower()
    registry_key = _ALIAS_TO_KEY.get(key)
    if registry_key:
        return JURISDICTION_REGISTRY[registry_key].canonical_name
    return value.strip() if value else ""


def get_jurisdiction_key(canonical_or_alias: str) -> Optional[str]:
    key = (canonical_or_alias or "").strip().lower()
    return _ALIAS_TO_KEY.get(key)


def get_jurisdiction_config(canonical_or_alias: str) -> Optional[JurisdictionConfig]:
    jkey = get_jurisdiction_key(canonical_or_alias)
    return JURISDICTION_REGISTRY.get(jkey) if jkey else None


def list_canonical_names() -> list[str]:
    return [cfg.canonical_name for cfg in JURISDICTION_REGISTRY.values()]


def build_case_routing_regex(jurisdiction_key: str) -> Optional[re.Pattern]:
    """Guideline / protocol routing regex for a country scope."""
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg or not cfg.case_citation_codes:
        return None
    patterns = [rf"\b{re.escape(code)}\b" for code in cfg.case_citation_codes]
    patterns += [
        r"\bguideline\b", r"\bprotocol\b", r"\bclinical\s+guidance\b",
        r"\btreatment\s+protocol\b", r"\bstandard\s+operating\s+procedure\b",
        r"\bsop\b", r"\btechnical\s+guidance\b",
    ]
    return re.compile("|".join(patterns), re.IGNORECASE)


def build_legislation_routing_regex(jurisdiction_key: str) -> Optional[re.Pattern]:
    """Factsheet / advisory routing regex for a country scope."""
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg:
        return None
    kws = cfg.legislation_keywords or []
    patterns = [rf"\b{re.escape(kw)}\b" for kw in kws]
    if cfg.legislation_id_pattern:
        patterns.append(cfg.legislation_id_pattern)
    patterns += [
        r"\bfact\s*sheet\b", r"\badvisory\b", r"\bschedule\b",
        r"\brecommendation\b", r"\bpublic\s+notice\b",
    ]
    return re.compile("|".join(patterns), re.IGNORECASE)


def extract_legislation_id(query: str, jurisdiction_key: str) -> Optional[str]:
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg or not cfg.legislation_id_pattern:
        return None
    match = re.search(cfg.legislation_id_pattern, query or "", re.IGNORECASE)
    if not match:
        return None
    for g in match.groups():
        if g:
            return g.upper().strip()
    return None


def get_legislation_qdrant_conditions(
    query: str,
    jurisdiction_key: str,
) -> list[dict]:
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg:
        return []

    leg_id = extract_legislation_id(query, jurisdiction_key)
    if not leg_id:
        return []

    conditions: list[dict] = [
        {"key": cfg.legislation_id_key, "value": leg_id}
    ]
    for prefix in cfg.legislation_label_prefixes:
        conditions.append({"key": cfg.legislation_id_key, "value": f"{prefix} {leg_id}"})
        conditions.append({"key": cfg.legislation_id_key, "value": f"{prefix}. {leg_id}"})
    for extra_key in cfg.extra_legislation_keys:
        conditions.append({"key": extra_key, "value": leg_id})
        for prefix in cfg.legislation_label_prefixes:
            conditions.append({"key": extra_key, "value": f"{prefix} {leg_id}"})
    return conditions


def get_vocab_hint_block(jurisdiction_key: str) -> str:
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg or not cfg.legal_vocab_hints:
        return ""
    hints = ", ".join(cfg.legal_vocab_hints)
    return (
        f"Country/agency-specific public-health vocabulary for {cfg.canonical_name}:\n"
        f"  {hints}\n"
        f"Use these terms naturally in sub-query expansions when relevant."
    )
