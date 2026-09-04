"""Historical legal terminology dictionary and glossary mapping system."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class GlossaryEntry:
    """Historical legal term entry.

    Attributes:
        historical_term: Archaic term in Devanagari (e.g. मौजा).
        modern_equivalent: Standard modern Hindi/English legal equivalent (e.g. ग्राम/गाँव).
        legal_meaning: Exact legal definition in land revenue contexts.
        context: Context of usage (e.g., "Land Identification", "Tenure", "Measurement").
        usage_frequency: Relative frequency in historical records (1-100).
        alternative_meanings: Alternative interpretations if ambiguous.
    """

    historical_term: str
    modern_equivalent: str
    legal_meaning: str
    context: str = "General Revenue"
    usage_frequency: int = 50
    alternative_meanings: list[str] = None

    def __post_init__(self):
        if self.alternative_meanings is None:
            self.alternative_meanings = []


# Comprehensive Historical Revenue & Land Records Glossary for Bihar & UP
DEFAULT_GLOSSARY: dict[str, GlossaryEntry] = {
    "मौजा": GlossaryEntry(
        historical_term="मौजा",
        modern_equivalent="ग्राम (गाँव)",
        legal_meaning="राजस्व ग्राम अथवा निश्चित सीमाओं वाला गाँव क्षेत्र",
        context="Land Identification",
        usage_frequency=98,
        alternative_meanings=["ग्राम इकाई", "बस्ती"],
    ),
    "खेसरा": GlossaryEntry(
        historical_term="खेसरा",
        modern_equivalent="भूखंड संख्या (प्लॉट नंबर)",
        legal_meaning="सर्वेक्षण में प्रत्येक भूमि के टुकड़े को दी गई विशिष्ट क्रम संख्या",
        context="Survey & Settlement",
        usage_frequency=99,
        alternative_meanings=["प्लॉट संख्या", "सर्वे नंबर"],
    ),
    "जमीन": GlossaryEntry(
        historical_term="जमीन",
        modern_equivalent="भूमि (भू-सम्पत्ति)",
        legal_meaning="कृषि, आवासीय अथवा गैर-मजरूआ भूभाग",
        context="Property",
        usage_frequency=95,
    ),
    "खाता": GlossaryEntry(
        historical_term="खाता",
        modern_equivalent="जमाबंदी खाता संख्या (अधिकार अभिलेख)",
        legal_meaning="एक ही रैयत अथवा रैयतों के समूह की जोतों का संयुक्त विवरण",
        context="Tenure & Title",
        usage_frequency=95,
        alternative_meanings=["खतियान संख्या", "खाता पंजी"],
    ),
    "रैयत": GlossaryEntry(
        historical_term="रैयत",
        modern_equivalent="काश्तकार (भूमि धारक / कृषक)",
        legal_meaning="वह व्यक्ति जिसने खेती करने के उद्देश्य से भूमि धारण करने का अधिकार प्राप्त किया हो",
        context="Tenure",
        usage_frequency=90,
        alternative_meanings=["कृषक", "काश्तकार"],
    ),
    "जमाबंदी": GlossaryEntry(
        historical_term="जमाबंदी",
        modern_equivalent="राजस्व अभिलेख पंजी (वार्षिक रजिस्टर)",
        legal_meaning="तहसीलदार के पास रखी जाने वाली वार्षिक लगान व अधिकारों की आधिकारिक पंजी",
        context="Revenue Administration",
        usage_frequency=88,
    ),
    "तौजी": GlossaryEntry(
        historical_term="तौजी",
        modern_equivalent="ज़मींदारी राजस्व क्रम संख्या",
        legal_meaning="कलेक्ट्रेट में दर्ज ज़मींदारी अथवा एस्टेट का आधिकारिक नंबर",
        context="Taxation",
        usage_frequency=75,
    ),
    "रकबा": GlossaryEntry(
        historical_term="रकबा",
        modern_equivalent="क्षेत्रफल (भूमि का माप)",
        legal_meaning="बीघा, कट्ठा, धूर अथवा एकड़-डिसमिल में व्यक्त भूखंड का कुल क्षेत्रफल",
        context="Measurement",
        usage_frequency=92,
        alternative_meanings=["क्षेत्रफल", "विस्तार"],
    ),
    "दखल": GlossaryEntry(
        historical_term="दखल",
        modern_equivalent="कब्ज़ा (आधिपत्य)",
        legal_meaning="भूमि पर वास्तविक भौतिक अथवा वैधानिक आधिपत्य",
        context="Possession",
        usage_frequency=85,
        alternative_meanings=["आधिपत्य", "स्वामित्व उपयोग"],
    ),
    "चौहद्दी": GlossaryEntry(
        historical_term="चौहद्दी",
        modern_equivalent="चारों दिशाओं की सीमाएँ (चौहद्दी)",
        legal_meaning="भूखंड के उत्तर, दक्षिण, पूर्व और पश्चिम में स्थित पड़ोसी भूखंड अथवा मार्ग",
        context="Boundary Specification",
        usage_frequency=90,
    ),
    "काश्तकार": GlossaryEntry(
        historical_term="काश्तकार",
        modern_equivalent="कृषक / पट्टेदार",
        legal_meaning="भूमि पर खेती करने वाला वैध जोतदार",
        context="Tenure",
        usage_frequency=80,
    ),
    "लगान": GlossaryEntry(
        historical_term="लगान",
        modern_equivalent="भू-राजस्व (मालगुज़ारी / टैक्स)",
        legal_meaning="भूमि के उपयोग के एवज में सरकार या ज़मींदार को देय वार्षिक राजस्व",
        context="Revenue",
        usage_frequency=88,
    ),
    "मालगुजारी": GlossaryEntry(
        historical_term="मालगुजारी",
        modern_equivalent="भू-राजस्व कर",
        legal_meaning="भूमि पर देय राज्य कर",
        context="Revenue",
        usage_frequency=70,
    ),
    "गैरमजरूआ": GlossaryEntry(
        historical_term="गैरमजरूआ",
        modern_equivalent="अकृषित / सरकारी सार्वजनिक भूमि",
        legal_meaning="अकृषि योग्य अथवा आम उपयोग की सरकारी भूमि (जैसे रास्ता, पोखरा, परती)",
        context="Land Classification",
        usage_frequency=82,
        alternative_meanings=["सरकारी परती", "सार्वजनिक भूमि"],
    ),
    "बटाईदार": GlossaryEntry(
        historical_term="बटाईदार",
        modern_equivalent="साझेदार कृषक (अधिया बटाईदार)",
        legal_meaning="उपज के आधे या निश्चित हिस्से पर खेती करने वाला किसान",
        context="Tenure",
        usage_frequency=65,
    ),
    "खतियान": GlossaryEntry(
        historical_term="खतियान",
        modern_equivalent="अधिकार अभिलेख (Record of Rights)",
        legal_meaning="सर्वेक्षण के उपरांत तैयार किया गया भूमि स्वामित्व और अधिकार का विस्तृत ब्योरा",
        context="Survey & Settlement",
        usage_frequency=92,
    ),
    "दाखिल": GlossaryEntry(
        historical_term="दाखिल",
        modern_equivalent="प्रवेश / नामांतरण",
        legal_meaning="राजस्व रिकॉर्ड में नया नाम दर्ज करने की प्रक्रिया",
        context="Mutation",
        usage_frequency=80,
    ),
    "खारिज": GlossaryEntry(
        historical_term="खारिज",
        modern_equivalent="निरस्तीकरण / पुराना नाम हटाना",
        legal_meaning="राजस्व रिकॉर्ड से पुराने विक्रेता का नाम विलोपित करना",
        context="Mutation",
        usage_frequency=80,
    ),
    "वारिसान": GlossaryEntry(
        historical_term="वारिसान",
        modern_equivalent="उत्तराधिकारी (क़ानूनी वारिस)",
        legal_meaning="मृतक संपत्ति धारक के वैध उत्तराधिकारी",
        context="Succession",
        usage_frequency=72,
    ),
}


class LegalGlossary:
    """Manages legal vocabulary translations, context, and usage frequency tracking."""

    def __init__(self, custom_entries: dict[str, GlossaryEntry] | None = None):
        self.entries: dict[str, GlossaryEntry] = dict(DEFAULT_GLOSSARY)
        if custom_entries:
            self.entries.update(custom_entries)

        # Usage tracking dictionary: term -> call count
        self.usage_counter: dict[str, int] = {k: 0 for k in self.entries}

    def map_term(self, term: str) -> Optional[GlossaryEntry]:
        """Lookup a legal term with exact or normalized match."""
        normalized = term.strip()
        if normalized in self.entries:
            self.usage_counter[normalized] = self.usage_counter.get(normalized, 0) + 1
            return self.entries[normalized]
        return None

    def apply_glossary(self, text: str) -> tuple[str, dict[str, str], dict[str, list[str]]]:
        """Map historical terms in a text to modern legal equivalents.

        Args:
            text: Devanagari text containing archaic terms.

        Returns:
            Tuple of:
            - Updated text with modernized legal terminology
            - Dictionary of mappings applied {historical: modern}
            - Dictionary of alternative interpretations for ambiguous terms
        """
        mappings_applied: dict[str, str] = {}
        alternatives: dict[str, list[str]] = {}

        # Sort terms by length descending to prevent sub-word partial collisions
        sorted_terms = sorted(self.entries.keys(), key=len, reverse=True)

        updated_text = text
        for term in sorted_terms:
            pattern = re.compile(r"(?<![^\s,./()\-।॥])" + re.escape(term) + r"(?![^\s,./()\-।॥])")
            if pattern.search(updated_text):
                entry = self.entries[term]
                self.usage_counter[term] = self.usage_counter.get(term, 0) + 1
                mappings_applied[term] = entry.modern_equivalent
                if entry.alternative_meanings:
                    alternatives[term] = entry.alternative_meanings
                updated_text = pattern.sub(entry.modern_equivalent, updated_text)

        return updated_text, mappings_applied, alternatives
