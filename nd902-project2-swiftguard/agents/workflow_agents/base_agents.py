"""
Base Agent Classes for SWIFT Transaction Processing

This module contains the base classes that all LLM-backed agents inherit from,
the SWIFT correction agent used by the evaluator-optimizer pattern, and the
rule-based fraud detection agents used by the parallelization pattern
(including the custom :class:`HighRiskCountryAgent`).
"""

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple, Union

from config import Config
from services.llm_service import LLMService

Prompt = Union[str, Tuple[str, str]]


class BaseAgent(ABC):
    """
    Abstract base class for LLM-backed agents.

    Subclasses implement :meth:`create_prompt` to turn their input into a prompt;
    the shared :meth:`respond` sends it to the LLM service and returns parsed JSON.
    """

    def __init__(self):
        self.config = Config()
        self.llm_service = LLMService()

    @abstractmethod
    def create_prompt(self, data: Any) -> Prompt:
        """Each agent must implement its own prompt creation.

        Returns either a user prompt string or a (system_prompt, user_prompt) tuple.
        """

    def respond(self, prompt: Prompt) -> Dict[str, Any]:
        """
        Common method to get an LLM response.

        Args:
            prompt: a user prompt, or a (system_prompt, user_prompt) tuple

        Returns:
            dict: the parsed JSON object returned by the LLM
        """
        if isinstance(prompt, tuple):
            system_prompt, user_prompt = prompt
        else:
            system_prompt, user_prompt = "You are a helpful SWIFT payments assistant. Respond in JSON.", prompt
        return self.llm_service.generate_json(system_prompt, user_prompt)


class SwiftCorrectionAgent(BaseAgent):
    """Agent for correcting SWIFT messages based on validation errors."""

    def __init__(self):
        # TODO 7: LLMService is created by BaseAgent.__init__ (self.llm_service)
        super().__init__()

    def create_prompt(self, message, errors=None):
        """
        Create a prompt for the LLM to correct a SWIFT message.

        Args:
            message: The SWIFT message data
            errors: List of validation errors to fix

        Returns:
            tuple: (system_prompt, user_prompt) for the LLM
        """
        system_prompt = """You are a SWIFT message correction expert.
        Fix the validation errors while maintaining the business intent.
        Return the corrected message in JSON format."""

        user_prompt = f"""
        Original SWIFT Message:
        {json.dumps(message, indent=2, default=str)}

        Validation Errors to Fix:
        {json.dumps(errors or [], indent=2)}

        Please correct these errors and return the complete corrected message in JSON format.
        Keep every field of the original message (including message_id).
        """

        return system_prompt, user_prompt

    def respond(self, message, errors=None):
        """
        Get LLM response to correct the SWIFT message.

        Args:
            message: The SWIFT message to correct
            errors: The validation errors to fix

        Returns:
            dict: The corrected message (original fields overlaid with the LLM's
            corrections); the original message if the correction fails
        """
        system_prompt, user_prompt = self.create_prompt(message, errors)

        try:
            # TODO 8: response_format={"type": "json_object"} is applied inside the
            # shared chat helper so the LLM must return valid JSON.
            # TODO 9: the helper parses response.choices[0].message.content with json.loads.
            result = super().respond((system_prompt, user_prompt))
            result = self._unwrap(result)
            if not result:
                return message
            return {**message, **result}

        except Exception as e:  # noqa: BLE001
            print(f"Error in SwiftCorrectionAgent: {e}")
            return message  # Return original if correction fails

    @staticmethod
    def _unwrap(result: Dict[str, Any]) -> Dict[str, Any]:
        """Handle LLMs that wrap the message, e.g. {"corrected_message": {...}}."""
        if "message_type" in result or "reference" in result or "amount" in result:
            return result
        for value in result.values():
            if isinstance(value, dict):
                return value
        return {}


class FraudAmountDetectionAgent:
    """Agent for detecting fraud based on transaction amounts."""

    def __init__(self):
        self.rules = [
            {"condition": "amount > 10000", "risk_score": 0.3},
            {"condition": "round_amount", "risk_score": 0.2},
            {"condition": "unusual_precision", "risk_score": 0.1}
        ]

    def analyze(self, message):
        """
        Analyze a SWIFT message for amount-based fraud patterns.

        Args:
            message: The SWIFT message to analyze

        Returns:
            dict: Fraud analysis results with risk score and reasons
        """
        risk_score = 0
        fraud_reasons = []

        try:
            # Extract amount from message
            amount_str = str(message.get('amount') or '0').split()[0]
            # Remove currency code and convert to float
            amount = float(''.join(c for c in amount_str if c.isdigit() or c == '.'))

            # Rule 1: Large amounts
            if amount > 10000:
                risk_score += 0.3
                fraud_reasons.append(f"High amount transaction: {amount}")

            # Rule 2: Round amounts (multiples of 1000)
            if amount % 1000 == 0 and amount > 0:
                risk_score += 0.2
                fraud_reasons.append(f"Suspiciously round amount: {amount}")

            # Rule 3: Unusual precision for large amounts
            if amount > 100000 and (amount % 1) != 0:
                risk_score += 0.1
                fraud_reasons.append("Large amount with unusual decimal precision")

        except (ValueError, TypeError) as e:
            print(f"Error analyzing amount: {e}")

        return {
            "agent": "FraudAmountDetectionAgent",
            "risk_score": min(risk_score, 1.0),
            "fraud_reasons": fraud_reasons
        }


class FraudPatternDetectionAgent:
    """Agent for detecting fraud based on transaction patterns."""

    def __init__(self):
        self.high_risk_patterns = ['TEST', 'FAKE', 'DEMO', '999', '000000']
        self.suspicious_keywords = ['urgent', 'immediately', 'secret', 'confidential']

    def analyze(self, message):
        """
        Analyze a SWIFT message for pattern-based fraud indicators.

        Args:
            message: The SWIFT message to analyze

        Returns:
            dict: Fraud analysis results with risk score and reasons
        """
        risk_score = 0
        fraud_reasons = []

        # Check BIC codes for test patterns
        sender_bic = message.get('sender_bic') or ''
        receiver_bic = message.get('receiver_bic') or ''

        for pattern in self.high_risk_patterns:
            if pattern in sender_bic.upper() or pattern in receiver_bic.upper():
                risk_score += 0.4
                fraud_reasons.append(f"Test/fake pattern detected in BIC: {pattern}")

        # Check for same sender and receiver
        if sender_bic and sender_bic == receiver_bic:
            risk_score += 0.5
            fraud_reasons.append("Same sender and receiver BIC")

        # Check remittance info for suspicious keywords
        remittance = (message.get('remittance_info') or '').lower()
        for keyword in self.suspicious_keywords:
            if keyword in remittance:
                risk_score += 0.2
                fraud_reasons.append(f"Suspicious keyword in remittance: {keyword}")

        return {
            "agent": "FraudPatternDetectionAgent",
            "risk_score": min(risk_score, 1.0),
            "fraud_reasons": fraud_reasons
        }


class FraudAggAgent:
    """Agent for aggregating fraud detection results from multiple agents."""

    def __init__(self):
        self.threshold = 0.5  # Fraud threshold (50%)

    def aggregate_results(self, fraud_results):
        """
        Aggregate fraud detection results from multiple agents.

        Args:
            fraud_results: List of fraud detection results from different agents

        Returns:
            dict: Aggregated fraud assessment
        """
        if not fraud_results:
            return {
                "is_fraudulent": False,
                "confidence": 0,
                "total_risk_score": 0,
                "aggregated_reasons": []
            }

        # Calculate average risk score
        total_risk = sum(r.get('risk_score', 0) for r in fraud_results)
        avg_risk = total_risk / len(fraud_results)

        # Aggregate all fraud reasons
        all_reasons = []
        for result in fraud_results:
            agent_name = result.get('agent', 'Unknown')
            reasons = result.get('fraud_reasons', [])
            for reason in reasons:
                all_reasons.append(f"[{agent_name}] {reason}")

        # Determine if fraudulent based on threshold
        is_fraudulent = avg_risk >= self.threshold

        return {
            "is_fraudulent": is_fraudulent,
            "confidence": round(avg_risk * 100, 2),
            "total_risk_score": round(avg_risk, 3),
            "aggregated_reasons": all_reasons
        }


class HighRiskCountryAgent:
    """
    Custom (third) fraud detection agent: geographic / corridor risk.

    It reads the country code embedded in each BIC (characters 5-6) and scores
    the transaction higher when either side is in a high-risk jurisdiction or
    when a large payment is sent across a cross-border corridor involving one.
    """

    HIGH_RISK_COUNTRIES = {
        "IR": "Iran", "KP": "North Korea", "SY": "Syria", "MM": "Myanmar",
        "AF": "Afghanistan", "YE": "Yemen", "CU": "Cuba", "VE": "Venezuela",
    }
    ELEVATED_RISK_COUNTRIES = {"RU": "Russia", "BY": "Belarus", "LB": "Lebanon", "NG": "Nigeria"}

    def analyze(self, message):
        """
        Analyze a SWIFT message for geographic risk.

        Args:
            message: The SWIFT message to analyze

        Returns:
            dict: Fraud analysis results with risk score and reasons
        """
        risk_score = 0.0
        fraud_reasons = []

        sender_country = (message.get('sender_bic') or '')[4:6].upper()
        receiver_country = (message.get('receiver_bic') or '')[4:6].upper()

        for role, country in (("sender", sender_country), ("receiver", receiver_country)):
            if country in self.HIGH_RISK_COUNTRIES:
                risk_score += 0.6
                fraud_reasons.append(
                    f"High-risk jurisdiction for {role}: {self.HIGH_RISK_COUNTRIES[country]} ({country})")
            elif country in self.ELEVATED_RISK_COUNTRIES:
                risk_score += 0.3
                fraud_reasons.append(
                    f"Elevated-risk jurisdiction for {role}: {self.ELEVATED_RISK_COUNTRIES[country]} ({country})")

        # Large cross-border payment touching a risky corridor is more suspicious
        try:
            amount = float(''.join(c for c in str(message.get('amount') or '0').split()[0]
                                   if c.isdigit() or c == '.'))
        except (ValueError, IndexError):
            amount = 0.0
        if risk_score > 0 and amount > 100000 and sender_country != receiver_country:
            risk_score += 0.2
            fraud_reasons.append(f"Large cross-border payment ({amount:,.2f}) on a risky corridor")

        return {
            "agent": "HighRiskCountryAgent",
            "risk_score": min(risk_score, 1.0),
            "fraud_reasons": fraud_reasons
        }
