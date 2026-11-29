"""
jurisdiction_registry.py — Multi-scope public health registry (OpenHealth Atlas)
================================================================================
Central source of truth for supported health guidance scopes.
Provides:
  • JurisdictionConfig — per-scope topic patterns, doc-type routing, vocab hints
  • JURISDICTION_REGISTRY — Pakistan, Canada, WHO Global
  • normalize_jurisdiction()  — canonical name resolution
  • get_jurisdiction_config() — safe config lookup
  • build_*_routing_regex()   — dynamic regex compilation per scope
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
    guideline_codes: list[str] = field(default_factory=list)

    # Factsheet / advisory keywords
    factsheet_keywords: list[str] = field(default_factory=list)

    # Payload key for structured guideline/factsheet identifiers
    factsheet_id_key: str = "document_id"
    factsheet_id_pattern: str = r"\b(?:guideline|protocol|advisory)\s*(?:no\.?\s*)?(\d+[\w-]*)\b"
    factsheet_label_prefixes: list[str] = field(default_factory=list)
    extra_factsheet_keys: list[str] = field(default_factory=list)

    # Vocabulary hints for Gemini query expansion
    health_vocab_hints: list[str] = field(default_factory=list)

    languages: list[str] = field(default_factory=list)

    # Agency / programme hierarchy used in health prompts
    agency_hierarchy: list[str] = field(default_factory=list)


JURISDICTION_REGISTRY: dict[str, JurisdictionConfig] = {

    "pakistan": JurisdictionConfig(
        canonical_name="Pakistan",
        aliases=[
            "pakistan", "pak", "islamic republic of pakistan",
            "ministry of health pakistan", "nih pakistan",
        ],
        guideline_codes=[
            "EPI", "EMR", "NISP", "NIH", "PHRC", "LHW",
            "MNCH", "CMW", "BHU", "RHC", "DHQ", "THQ",
        ],
        factsheet_keywords=[
            "guideline", "protocol", "factsheet", "advisory",
            "vaccination", "immunization", "epi", "outbreak",
            "maternal", "neonatal", "dengue", "malaria", "tb",
            "polio", "measles", "heatwave", "nutrition",
        ],
        factsheet_id_key="document_id",
        factsheet_id_pattern=(
            r"\b(?:guideline|protocol|advisory|circular)\s*(?:no\.?\s*)?([A-Za-z0-9][\w-]*)\b"
            r"|\bEPI\b|\bNIH\b"
        ),
        factsheet_label_prefixes=["Guideline", "Protocol", "Advisory", "Circular"],
        extra_factsheet_keys=["guideline_id", "topic_code"],
        health_vocab_hints=[
            "Ministry of National Health Services", "NIH Islamabad",
            "EPI Pakistan", "Lady Health Worker", "BHU", "DHQ",
            "dengue advisory", "polio eradication", "MNCH",
            "expanded programme on immunization",
        ],
        languages=["en", "ur"],
        agency_hierarchy=[
            "Ministry of National Health Services, Regulations & Coordination",
            "National Institute of Health (NIH)",
            "Expanded Programme on Immunization (EPI)",
            "Provincial Health Departments",
            "District Health Offices",
        ],
    ),

    "canada": JurisdictionConfig(
        canonical_name="Canada",
        aliases=[
            "canada", "can", "canadian", "phac",
            "public health agency of canada",
            "health canada", "ontario", "british columbia", "quebec",
        ],
        guideline_codes=[
            "PHAC", "NACI", "CCDR", "CIG", "CATMAT",
            "FNIHB", "HC", "CPHO",
        ],
        factsheet_keywords=[
            "guideline", "advisory", "factsheet", "recommendation",
            "immunization", "vaccine", "outbreak", "surveillance",
            "heat", "cold", "opioid", "mental health", "travel health",
            "naci", "ccdr",
        ],
        factsheet_id_key="document_id",
        factsheet_id_pattern=(
            r"\b(?:NACI|CCDR|PHAC)\b"
            r"|\b(?:guideline|advisory|statement)\s*(?:no\.?\s*)?([A-Za-z0-9][\w-]*)\b"
        ),
        factsheet_label_prefixes=["Guideline", "Advisory", "Statement", "NACI"],
        extra_factsheet_keys=["guideline_id", "topic_code"],
        health_vocab_hints=[
            "Public Health Agency of Canada", "Health Canada",
            "NACI", "Canadian Immunization Guide", "CCDR",
            "Chief Public Health Officer", "travel health notice",
            "immunization schedule",
        ],
        languages=["en", "fr"],
        agency_hierarchy=[
            "Health Canada",
            "Public Health Agency of Canada (PHAC)",
            "National Advisory Committee on Immunization (NACI)",
            "Provincial / Territorial Public Health",
            "Local Public Health Units",
        ],
    ),

    "who_global": JurisdictionConfig(
        canonical_name="WHO Global",
        aliases=[
            "who global", "who", "world health organization",
            "who international", "global who", "who hq",
            "who geneva",
        ],
        guideline_codes=[
            "WHO", "IMCI", "EPI", "GMP", "IHR", "ICD",
            "ORS", "PMTCT", "ART", "TB", "NTD",
        ],
        factsheet_keywords=[
            "guideline", "factsheet", "recommendation", "protocol",
            "technical guidance", "position paper", "handbook",
            "immunization", "maternal", "newborn", "child health",
            "outbreak", "pandemic", "essential medicines", "water",
            "sanitation", "nutrition", "ncd",
        ],
        factsheet_id_key="document_id",
        factsheet_id_pattern=(
            r"\bWHO(?:[/\s-]*([A-Za-z0-9][\w.-]*))?\b"
            r"|\b(?:guideline|fact\s*sheet|technical\s+guidance)\s*(?:no\.?\s*)?([A-Za-z0-9][\w.-]*)\b"
        ),
        factsheet_label_prefixes=["WHO", "Guideline", "Fact sheet", "Technical guidance"],
        extra_factsheet_keys=["guideline_id", "who_code", "isbn"],
        health_vocab_hints=[
            "World Health Organization", "WHO guideline", "WHO fact sheet",
            "International Health Regulations", "IMCI", "essential medicines",
            "ORS", "immunization agenda", "primary health care",
            "universal health coverage",
        ],
        languages=["en"],
        agency_hierarchy=[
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


def build_guideline_routing_regex(jurisdiction_key: str) -> Optional[re.Pattern]:
    """Guideline / protocol routing regex for a country scope."""
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg or not cfg.guideline_codes:
        return None
    patterns = [rf"\b{re.escape(code)}\b" for code in cfg.guideline_codes]
    patterns += [
        r"\bguideline\b", r"\bprotocol\b", r"\bclinical\s+guidance\b",
        r"\btreatment\s+protocol\b", r"\bstandard\s+operating\s+procedure\b",
        r"\bsop\b", r"\btechnical\s+guidance\b",
    ]
    return re.compile("|".join(patterns), re.IGNORECASE)


def build_factsheet_routing_regex(jurisdiction_key: str) -> Optional[re.Pattern]:
    """Factsheet / advisory routing regex for a country scope."""
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg:
        return None
    kws = cfg.factsheet_keywords or []
    patterns = [rf"\b{re.escape(kw)}\b" for kw in kws]
    if cfg.factsheet_id_pattern:
        patterns.append(cfg.factsheet_id_pattern)
    patterns += [
        r"\bfact\s*sheet\b", r"\badvisory\b", r"\bschedule\b",
        r"\brecommendation\b", r"\bpublic\s+notice\b",
    ]
    return re.compile("|".join(patterns), re.IGNORECASE)


def extract_factsheet_id(query: str, jurisdiction_key: str) -> Optional[str]:
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg or not cfg.factsheet_id_pattern:
        return None
    match = re.search(cfg.factsheet_id_pattern, query or "", re.IGNORECASE)
    if not match:
        return None
    for g in match.groups():
        if g:
            return g.upper().strip()
    return None


def get_factsheet_qdrant_conditions(
    query: str,
    jurisdiction_key: str,
) -> list[dict]:
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg:
        return []

    fs_id = extract_factsheet_id(query, jurisdiction_key)
    if not fs_id:
        return []

    conditions: list[dict] = [
        {"key": cfg.factsheet_id_key, "value": fs_id}
    ]
    for prefix in cfg.factsheet_label_prefixes:
        conditions.append({"key": cfg.factsheet_id_key, "value": f"{prefix} {fs_id}"})
        conditions.append({"key": cfg.factsheet_id_key, "value": f"{prefix}. {fs_id}"})
    for extra_key in cfg.extra_factsheet_keys:
        conditions.append({"key": extra_key, "value": fs_id})
        for prefix in cfg.factsheet_label_prefixes:
            conditions.append({"key": extra_key, "value": f"{prefix} {fs_id}"})
    return conditions


def get_vocab_hint_block(jurisdiction_key: str) -> str:
    cfg = JURISDICTION_REGISTRY.get(jurisdiction_key)
    if not cfg or not cfg.health_vocab_hints:
        return ""
    hints = ", ".join(cfg.health_vocab_hints)
    return (
        f"Country/agency-specific public-health vocabulary for {cfg.canonical_name}:\n"
        f"  {hints}\n"
        f"Use these terms naturally in sub-query expansions when relevant."
    )

