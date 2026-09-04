"""Language Modernization Engine with offline IndicTrans/rule-based synthesis and Bhashini NMT support."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple, Optional
import httpx
from loguru import logger

from kaithi_drishyam.config import settings
from kaithi_drishyam.transliteration.glossary import LegalGlossary


class ModernizationEngine:
    """Modernizes archaic Hindi phrasing into standardized, grammatically modern Hindi.

    Features:
    1. Proper Noun & Entity Preservation:
       - Preserves village names, plot numbers, personal names, and locations unchanged.
    2. Historical Legal Phrasing Modernization:
       - Rephrases archaic 19th-century revenue syntax (e.g., "बनाम", "हस्बुल हुक्म", "दरमियान").
    3. Ambiguous Term Alternative Handling:
       - Provides alternative legal readings for ambiguous terminology.
    4. Dual Execution Modes:
       - Offline Engine: Rule-based transformation and semantic patterns (no external network required).
       - Cloud Engine: Bhashini NMT API (when `use_bhashini=True` and API key is present).
    """

    # Common Persian/Urdu/Archaic administrative terms in old Bihar/UP records
    ARCHAIC_PHRASE_MAPPINGS: dict[str, str] = {
        "बनाम": "विरुद्ध / के नाम",
        "हस्बुल हुक्म": "आदेशानुसार",
        "दरमियान": "के मध्य / बीच में",
        "बमुजिब": "के अनुसार",
        "अलाहादा": "पृथक / अलग",
        "वाके": "स्थित",
        "हसुल": "प्राप्ति",
        "समीप": "निकट",
        "सदर": "मुख्यालय",
        "बजाय": "के स्थान पर",
        "बशर्ते": "इस शर्त पर कि",
        "तामीली": "आदेश का पालन",
    }

    # Patterns indicating proper nouns and entities that must remain untouched
    ENTITY_PATTERNS = [
        r"(?:श्री|श्रीमती|स्व०|पिता|पुत्र|वल्द|साकिन)\s+[\u0900-\u097F]+",  # Person references
        r"(?:थाना|जिला|परगना|मौजा|तौजी|खेसरा|खाता)\s*(?:नंबर|नं०|सं०)?\s*[0-9०-९]+",  # Plot / ID numbers
    ]

    def __init__(
        self,
        use_bhashini: bool = False,
        api_key: str | None = None,
        glossary: LegalGlossary | None = None,
    ):
        self.use_bhashini = use_bhashini
        self.api_key = api_key or settings.bhashini_api_key
        self.glossary = glossary or LegalGlossary()

    def extract_proper_nouns(self, text: str) -> list[str]:
        """Detect and extract proper nouns (names, plot numbers, locations) to preserve."""
        preserved: list[str] = []
        for pattern in self.ENTITY_PATTERNS:
            matches = re.findall(pattern, text)
            preserved.extend(matches)
        return list(set(preserved))

    def modernize_text(
        self,
        devanagari_text: str,
        preserve_nouns: bool = True,
    ) -> tuple[str, dict[str, str], dict[str, list[str]], list[str]]:
        """Modernize Devanagari text into modern Hindi.

        Args:
            devanagari_text: Clean Devanagari string.
            preserve_nouns: Whether to strictly preserve proper nouns and plot IDs.

        Returns:
            Tuple of:
            - modernized_hindi_text
            - legal_mappings_applied {archaic: modern}
            - alternative_interpretations {term: [alts]}
            - preserved_entities [entities]
        """
        if not devanagari_text.strip():
            return devanagari_text, {}, {}, []

        # 1. Identify and protect entities
        preserved_entities = self.extract_proper_nouns(devanagari_text) if preserve_nouns else []
        masked_text = devanagari_text
        placeholders: dict[str, str] = {}

        for i, entity in enumerate(preserved_entities):
            placeholder = f"__ENTITY_{i}__"
            placeholders[placeholder] = entity
            masked_text = masked_text.replace(entity, placeholder)

        # 2. Apply Legal Glossary
        modernized, legal_mappings, alternatives = self.glossary.apply_glossary(masked_text)

        # 3. Modernize archaic administrative phrases
        for archaic, modern in self.ARCHAIC_PHRASE_MAPPINGS.items():
            pattern = re.compile(r"(?<![^\s,./()\-।॥])" + re.escape(archaic) + r"(?![^\s,./()\-।॥])")
            if pattern.search(modernized):
                legal_mappings[archaic] = modern
                modernized = pattern.sub(modern, modernized)

        # 4. Optional Bhashini NMT API call if enabled
        if self.use_bhashini and self.api_key:
            try:
                modernized = self._call_bhashini_nmt(modernized)
            except Exception as e:
                logger.warning(f"Bhashini NMT API call failed ({e}), using offline modernized output.")

        # 5. Restore preserved entities
        for placeholder, original_entity in placeholders.items():
            modernized = modernized.replace(placeholder, original_entity)

        return modernized, legal_mappings, alternatives, preserved_entities

    def _call_bhashini_nmt(self, text: str) -> str:
        """Call Bhashini NMT API for modernization."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "pipelineTasks": [
                {
                    "taskType": "translation",
                    "config": {
                        "language": {
                            "sourceLanguage": "hi",
                            "targetLanguage": "hi",
                        }
                    },
                }
            ],
            "inputData": {"input": [{"source": text}]},
        }
        with httpx.Client(timeout=10) as client:
            resp = client.post(f"{settings.bhashini_api_url}/v1/pipeline", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            return data["pipelineResponse"][0]["output"][0]["target"]
