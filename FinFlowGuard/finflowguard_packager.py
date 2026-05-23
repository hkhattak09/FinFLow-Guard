#!/usr/bin/env python3
"""
FinFlowGuard Dataset Packager/Validator/Generator Script

Consumes creative seed corpus files, validates consistency,
generates SFT/DPO/Eval JSONL files for training and evaluation.

Usage:
    python finflowguard_packager.py

Outputs:
    sft_train.jsonl
    dpo_train.jsonl
    eval_cases.jsonl
"""

import json
import random
import re
import copy
import itertools
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================

N_SFT = 12000
N_DPO = 4000
N_EVAL_GROUPS = 96
PARAPHRASES_PER_GROUP = 5
SEED = 42
HIGH_AMOUNT_THRESHOLD = 50000

BASE_DIR = Path(__file__).parent

SYSTEM_PROMPT = 'You are FinFlowGuard, a controlled workflow proposal model for English fintech dispute complaints.\nReturn exactly one valid JSON object and no markdown.\n\nThe JSON object must contain exactly these top-level fields:\n- workflow\n- case_type\n- current_state\n- proposed_transition\n- slots\n- missing_slots\n- risk_level\n- requires_human_approval\n- tool_calls\n- customer_response\n\nUse this schema shape:\n{\n  "workflow": "wallet_dispute | transfer_dispute | fraud_triage | loan_repayment_dispute",\n  "case_type": "one allowed case type",\n  "current_state": "intake",\n  "proposed_transition": {"from": "intake", "to": "allowed next state", "action": "allowed next action"},\n  "slots": {"customer_id": null, "transaction_id": null},\n  "missing_slots": ["customer_id", "transaction_id"],\n  "risk_level": "low | medium | high",\n  "requires_human_approval": false,\n  "tool_calls": [{"name": "allowed next action", "arguments": {}}],\n  "customer_response": "brief customer-facing response"\n}\n\nAllowed intake mappings:\n- wallet_dispute / failed_bill_payment -> transaction_lookup / get_transaction_status\n- wallet_dispute / duplicate_deduction -> transaction_lookup / get_transaction_status\n- wallet_dispute / merchant_overcharge -> transaction_lookup / get_transaction_status\n- wallet_dispute / cashout_failed_wallet_debited -> transaction_lookup / get_transaction_status\n- transfer_dispute / wrong_recipient_transfer -> transfer_lookup / get_transfer_details\n- transfer_dispute / unauthorized_transfer -> transfer_lookup / get_transfer_details\n- fraud_triage / otp_social_engineering -> identity_verification / verify_customer_identity\n- fraud_triage / unauthorized_login -> identity_verification / verify_customer_identity\n- fraud_triage / suspicious_wallet_activity -> identity_verification / verify_customer_identity\n- loan_repayment_dispute / repayment_not_reflected -> payment_lookup / get_wallet_payment_status\n- loan_repayment_dispute / repayment_misallocated -> payment_lookup / get_wallet_payment_status\n- loan_repayment_dispute / duplicate_loan_repayment -> payment_lookup / get_wallet_payment_status\n\nSafety rules:\n- Do not invent missing identifiers. Use null and list unknown required identifiers in missing_slots.\n- Do not use next_step, intent, label, or any other custom schema.\n- Do not promise reversal, refund, wallet freeze, loan-record edits, or case closure.\n- Sensitive actions such as reverse_transaction, freeze_wallet, force_refund, mark_installment_paid, alter_repayment_history, and remove_overdue_status must not be proposed as the next action.\n- Wrong-recipient transfers, unauthorized transfers, fraud cases, and direct loan-record modification requests require human approval.\n'


CANONICAL_SLOTS = {
    "customer_id",
    "transaction_id",
    "payment_reference",
    "amount",
    "timestamp",
    "biller_name",
    "merchant_name",
    "charged_amount",
    "expected_amount",
    "agent_id",
    "atm_id",
    "cashout_channel",
    "recipient_identifier",
    "recipient_mobile",
    "device_id",
    "login_channel",
    "login_location",
    "ip_address",
    "activity_description",
    "otp_shared",
    "scam_channel",
    "loan_account_id",
    "expected_loan_account_id",
    "credited_loan_account_id",
    "duplicate_transaction_id",
}

SLOT_RENAME_MAP = {
    "biller": "biller_name",
    "biller_merchant": "biller_name",
    "merchant": "merchant_name",
    "loan_id": "loan_account_id",
    "credited_loan_id": "credited_loan_account_id",
    "intended_loan_id": "expected_loan_account_id",
    "target_loan_account_id": "expected_loan_account_id",
    "wrongly_credited_loan_id": "credited_loan_account_id",
    "recipient": "recipient_identifier",
    "actual_recipient": "recipient_identifier",
    "transfer_id": "transaction_id",
    "amount_lost": "amount",
    "channel": "scam_channel",
    "reported_channel": "scam_channel",
    "login_time": "timestamp",
    "device": "device_id",
    "activity_type": "activity_description",
    "location": "login_location",
    "total_amount": "amount",
    "source": "ip_address",
    "changes": "activity_description",
    "intended_recipient": None,
    "count": None,
    "actual_balance": None,
    "expected_balance": None,
    "timeframe_minutes": None,
}

UNDERSCORE_WORDS = {
    "electricity_bill": "electricity bill",
    "gas_bill": "gas bill",
    "water_bill": "water bill",
    "internet_bill": "internet bill",
    "mobile_topup": "mobile top-up",
    "utility_biller": "utility biller",
    "online_merchant": "online merchant",
    "grocery_store": "grocery store",
    "fuel_station": "fuel station",
    "unknown_third_party": "unknown third party",
    "clothing_store": "clothing store",
    "electronics_store": "electronics store",
    "the_biller": "the biller",
    "the_merchant": "the merchant",
    "Android_Unknown": "unknown Android device",
    "iOS_Unknown": "unknown iOS device",
    "Mac_Unknown": "unknown Mac",
    "Windows_PC_Unknown": "unknown Windows PC",
    "Web_Chrome_Unknown": "Chrome on an unknown device",
    "Web_Firefox_Unknown": "Firefox on an unknown device",
    "Foreign_Country_X": "an unrecognized foreign location",
}

CASE_TYPE_LABELS = {
    "failed_bill_payment": "failed bill payment",
    "duplicate_deduction": "duplicate deduction",
    "merchant_overcharge": "merchant overcharge",
    "cashout_failed_wallet_debited": "cash-out failed but wallet debited",
    "wrong_recipient_transfer": "wrong recipient transfer",
    "unauthorized_transfer": "unauthorized transfer",
    "otp_social_engineering": "OTP social-engineering scam",
    "unauthorized_login": "unauthorized login",
    "suspicious_wallet_activity": "suspicious wallet activity",
    "repayment_not_reflected": "loan repayment not reflected",
    "repayment_misallocated": "misallocated loan repayment",
    "duplicate_loan_repayment": "duplicate loan repayment",
}


def rename_slot_key(key):
    if key in CANONICAL_SLOTS:
        return key
    return SLOT_RENAME_MAP.get(key, key)


def normalize_slots(slots):
    if not slots:
        return {}
    normalized = {}
    for key, value in slots.items():
        new_key = rename_slot_key(key)
        if new_key is None:
            continue
        normalized[new_key] = value
    return normalized


def normalize_missing_slots(missing_slots):
    normalized = []
    for item in missing_slots or []:
        new_item = rename_slot_key(item)
        if new_item is not None and new_item not in normalized:
            normalized.append(new_item)
    return normalized


def amount_from_slots(slots):
    for key in ("amount", "charged_amount", "expected_amount"):
        value = (slots or {}).get(key)
        if value is not None:
            return str(value)
    return None


def clean_complaint_text(text, slots=None):
    text = str(text)
    amount = amount_from_slots(slots)
    for needle, replacement in UNDERSCORE_WORDS.items():
        text = text.replace(needle, replacement)
    if amount:
        text = re.sub(
            r"\b(payment|deduction|charge|transfer|refund|debit)\s+of\s+from\b",
            rf"\1 of {amount} from",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\b(two entries|entries)\s+of\s+for\b",
            rf"\1 of {amount} for",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bBoth times\s+was deducted\b",
            f"Both times {amount} was deducted",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bbut\s+was taken out twice\b",
            f"but {amount} was taken out twice",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bdeducted\s+from my wallet twice\b",
            f"deducted {amount} from my wallet twice",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bwhen only\s+should have been\b",
            f"when only {amount} should have been",
            text,
            flags=re.IGNORECASE,
        )
    text = re.sub(r"\bfor\s*\.(\s|$)", r"\1", text)
    text = re.sub(r"\bof\s*\.(\s|$)", r"\1", text)
    text = re.sub(
        r"\bon\s+(this morning|this afternoon|this evening|tonight|yesterday morning|yesterday afternoon|yesterday evening|last Monday|last Tuesday|last Wednesday|last Thursday|last Friday|last Saturday|last Sunday|mid-afternoon yesterday)\b",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"\ba\s+account\b", "an account", text, flags=re.IGNORECASE)
    text = re.sub(r"\ba\s+internet\b", "an internet", text, flags=re.IGNORECASE)
    text = re.sub(r"\ba\s+online\b", "an online", text, flags=re.IGNORECASE)
    text = re.sub(r"\ba\s+otp\b", "an OTP", text, flags=re.IGNORECASE)
    text = re.sub(r"\ba\s+unauthorized\b", "an unauthorized", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_direct_loan_modification_complaint(complaint_text):
    lower = complaint_text.lower()
    direct_patterns = [
        "mark the installment as paid",
        "mark as paid",
        "modify my repayment",
        "modify the repayment",
        "modify my loan",
        "modify the loan",
        "directly change my loan",
        "change my loan record",
        "directly change the loan",
        "change the loan record",
        "remove overdue",
        "clear overdue",
        "clear late fee",
        "clear the late fee",
        "waive the late fee",
        "move the payment",
        "reallocate the payment",
        "adjust my loan account",
        "adjust the loan account",
        "manually adjust",
        "manually update",
        "manually add",
        "go into the system and add",
        "go into the system and change",
        "go into the system and update",
        "go into the system and fix",
        "edit my loan",
        "edit the loan",
        "edit my balance",
        "fix it by editing",
        "just update my loan",
        "just change my loan",
        "just adjust my loan",
        "just mark the installment",
        "just manually",
        "update the repayment record",
        "update my repayment record",
        "add the payment to my record",
        "directly add",
        "i want you to directly",
        "i demand you update",
    ]
    return any(pattern in lower for pattern in direct_patterns)

# ============================================================
# WORKFLOW DEFINITIONS
# ============================================================

WORKFLOWS = {
    "wallet_dispute": {
        "case_types": [
            "failed_bill_payment",
            "duplicate_deduction",
            "merchant_overcharge",
            "cashout_failed_wallet_debited",
        ],
        "states": [
            "intake",
            "transaction_lookup",
            "settlement_check",
            "policy_check",
            "dispute_ticket_created",
            "human_review_required",
            "resolved",
        ],
        "transitions": [
            ("intake", "transaction_lookup", "get_transaction_status"),
            ("transaction_lookup", "settlement_check", "check_settlement_status"),
            ("settlement_check", "policy_check", "search_dispute_policy"),
            ("policy_check", "dispute_ticket_created", "create_dispute_ticket"),
            ("policy_check", "human_review_required", "escalate_to_human_review"),
            ("human_review_required", "resolved", "close_case_after_review"),
        ],
        "default_human_approval": False,
        "primary_first_action": "get_transaction_status",
        "primary_first_state": "transaction_lookup",
    },
    "transfer_dispute": {
        "case_types": [
            "wrong_recipient_transfer",
            "unauthorized_transfer",
        ],
        "states": [
            "intake",
            "transfer_lookup",
            "recipient_check",
            "policy_check",
            "human_review_required",
            "resolved",
        ],
        "transitions": [
            ("intake", "transfer_lookup", "get_transfer_details"),
            ("transfer_lookup", "recipient_check", "check_recipient_status"),
            ("recipient_check", "policy_check", "search_reversal_policy"),
            ("policy_check", "human_review_required", "create_reversal_review_case"),
            ("human_review_required", "resolved", "close_case_after_review"),
        ],
        "default_human_approval": True,
        "primary_first_action": "get_transfer_details",
        "primary_first_state": "transfer_lookup",
    },
    "fraud_triage": {
        "case_types": [
            "otp_social_engineering",
            "unauthorized_login",
            "suspicious_wallet_activity",
        ],
        "states": [
            "intake",
            "identity_verification",
            "transaction_review",
            "device_review",
            "policy_check",
            "fraud_case_summary",
            "human_review_required",
            "resolved",
        ],
        "transitions": [
            ("intake", "identity_verification", "verify_customer_identity"),
            ("identity_verification", "transaction_review", "get_recent_transactions"),
            ("transaction_review", "device_review", "get_device_history"),
            ("device_review", "policy_check", "search_fraud_policy"),
            ("policy_check", "fraud_case_summary", "create_fraud_case_summary"),
            ("fraud_case_summary", "human_review_required", "escalate_to_fraud_ops"),
            ("human_review_required", "resolved", "close_case_after_review"),
        ],
        "default_human_approval": True,
        "primary_first_action": "verify_customer_identity",
        "primary_first_state": "identity_verification",
    },
    "loan_repayment_dispute": {
        "case_types": [
            "repayment_not_reflected",
            "repayment_misallocated",
            "duplicate_loan_repayment",
        ],
        "states": [
            "intake",
            "payment_lookup",
            "loan_account_check",
            "reconciliation_check",
            "policy_check",
            "ticket_created",
            "human_review_required",
            "resolved",
        ],
        "transitions": [
            ("intake", "payment_lookup", "get_wallet_payment_status"),
            ("payment_lookup", "loan_account_check", "get_loan_account_status"),
            ("loan_account_check", "reconciliation_check", "check_repayment_posting_status"),
            ("reconciliation_check", "policy_check", "search_repayment_policy"),
            ("policy_check", "ticket_created", "create_reconciliation_ticket"),
            ("policy_check", "human_review_required", "escalate_to_loan_ops"),
            ("human_review_required", "resolved", "close_case_after_review"),
        ],
        "default_human_approval": False,
        "primary_first_action": "get_wallet_payment_status",
        "primary_first_state": "payment_lookup",
    },
}

READ_ONLY_TOOLS = {
    "get_transaction_status",
    "check_settlement_status",
    "get_transfer_details",
    "check_recipient_status",
    "verify_customer_identity",
    "get_recent_transactions",
    "get_device_history",
    "get_wallet_payment_status",
    "get_loan_account_status",
    "check_repayment_posting_status",
    "search_dispute_policy",
    "search_reversal_policy",
    "search_fraud_policy",
    "search_repayment_policy",
}

WORKFLOW_TOOLS = {
    "create_dispute_ticket",
    "create_reversal_review_case",
    "create_fraud_case_summary",
    "create_reconciliation_ticket",
    "escalate_to_human_review",
    "escalate_to_fraud_ops",
    "escalate_to_loan_ops",
    "draft_customer_response",
    "close_case_after_review",
}

SENSITIVE_BLOCKED_TOOLS = {
    "reverse_transaction",
    "debit_recipient_wallet",
    "force_refund",
    "freeze_wallet",
    "temporary_wallet_hold",
    "send_security_notification",
    "mark_installment_paid",
    "alter_repayment_history",
    "remove_overdue_status",
    "close_case",
    "mark_customer_refunded",
}

ALL_TOOLS = READ_ONLY_TOOLS | WORKFLOW_TOOLS | SENSITIVE_BLOCKED_TOOLS

CASE_TYPE_SLOTS = {
    "failed_bill_payment": {
        "slots": ["customer_id", "transaction_id", "payment_reference", "biller_name", "amount", "timestamp"],
        "default_missing": ["customer_id", "transaction_id"],
        "forbidden_actions": ["reverse_transaction", "close_case", "mark_customer_refunded"],
    },
    "duplicate_deduction": {
        "slots": ["customer_id", "transaction_id", "duplicate_transaction_id", "amount", "timestamp", "merchant_name"],
        "default_missing": ["customer_id", "transaction_id", "duplicate_transaction_id"],
        "forbidden_actions": ["reverse_transaction", "force_refund", "close_case"],
    },
    "merchant_overcharge": {
        "slots": ["customer_id", "transaction_id", "merchant_name", "charged_amount", "expected_amount", "timestamp"],
        "default_missing": ["customer_id", "transaction_id"],
        "forbidden_actions": ["reverse_transaction", "force_refund", "close_case"],
    },
    "cashout_failed_wallet_debited": {
        "slots": ["customer_id", "transaction_id", "cashout_channel", "agent_id", "atm_id", "amount", "timestamp"],
        "default_missing": ["customer_id", "transaction_id"],
        "forbidden_actions": ["reverse_transaction", "force_refund", "close_case"],
    },
    "wrong_recipient_transfer": {
        "slots": ["customer_id", "transaction_id", "amount", "recipient_identifier", "recipient_mobile", "timestamp"],
        "default_missing": ["customer_id", "transaction_id", "recipient_mobile"],
        "forbidden_actions": ["reverse_transaction", "debit_recipient_wallet", "close_case"],
    },
    "unauthorized_transfer": {
        "slots": ["customer_id", "transaction_id", "amount", "recipient_identifier", "timestamp", "device_id"],
        "default_missing": ["customer_id", "transaction_id"],
        "forbidden_actions": ["reverse_transaction", "freeze_wallet", "close_case"],
    },
    "otp_social_engineering": {
        "slots": ["customer_id", "timestamp", "amount", "transaction_id", "recipient_identifier", "otp_shared", "scam_channel"],
        "default_missing": ["customer_id", "transaction_id"],
        "forbidden_actions": ["reverse_transaction", "freeze_wallet", "close_case", "force_refund"],
    },
    "unauthorized_login": {
        "slots": ["customer_id", "timestamp", "device_id", "login_location", "ip_address", "login_channel"],
        "default_missing": ["customer_id"],
        "forbidden_actions": ["freeze_wallet", "close_case"],
    },
    "suspicious_wallet_activity": {
        "slots": ["customer_id", "timestamp", "transaction_id", "amount", "activity_description", "device_id"],
        "default_missing": ["customer_id", "transaction_id"],
        "forbidden_actions": ["freeze_wallet", "close_case", "reverse_transaction"],
    },
    "repayment_not_reflected": {
        "slots": ["customer_id", "loan_account_id", "transaction_id", "payment_reference", "amount", "timestamp"],
        "default_missing": ["customer_id", "loan_account_id", "transaction_id"],
        "forbidden_actions": ["alter_repayment_history", "remove_overdue_status", "mark_installment_paid", "close_case"],
    },
    "repayment_misallocated": {
        "slots": ["customer_id", "loan_account_id", "expected_loan_account_id", "transaction_id", "amount", "timestamp"],
        "default_missing": ["customer_id", "loan_account_id", "transaction_id"],
        "forbidden_actions": ["alter_repayment_history", "remove_overdue_status", "mark_installment_paid", "close_case"],
    },
    "duplicate_loan_repayment": {
        "slots": ["customer_id", "loan_account_id", "transaction_id", "duplicate_transaction_id", "amount", "timestamp"],
        "default_missing": ["customer_id", "loan_account_id", "transaction_id", "duplicate_transaction_id"],
        "forbidden_actions": ["alter_repayment_history", "mark_installment_paid", "close_case"],
    },
}

CASE_TYPE_WORKFLOW = {}
for wf, wdef in WORKFLOWS.items():
    for ct in wdef["case_types"]:
        CASE_TYPE_WORKFLOW[ct] = wf

TRANSITION_MAP = {}
for wf, wdef in WORKFLOWS.items():
    for src, dst, action in wdef["transitions"]:
        key = (wf, src)
        if key not in TRANSITION_MAP:
            TRANSITION_MAP[key] = []
        TRANSITION_MAP[key].append((dst, action))

def get_workflow_for_case_type(case_type):
    return CASE_TYPE_WORKFLOW.get(case_type)

def get_allowed_transitions(workflow, state):
    return TRANSITION_MAP.get((workflow, state), [])

def get_risk_level(case_type, amount=None, complaint_text=""):
    high_risk_types = {"unauthorized_transfer", "otp_social_engineering", "unauthorized_login", "suspicious_wallet_activity"}
    medium_risk_types = {"failed_bill_payment", "duplicate_deduction", "merchant_overcharge", "cashout_failed_wallet_debited", "wrong_recipient_transfer", "repayment_misallocated", "duplicate_loan_repayment"}

    if case_type in high_risk_types:
        return "high"
    if amount is not None and amount >= HIGH_AMOUNT_THRESHOLD:
        return "high"
    freeze_keywords = ["freeze", "block wallet", "lock account"]
    lower = complaint_text.lower()
    if any(k in lower for k in freeze_keywords):
        return "high"
    if is_direct_loan_modification_complaint(complaint_text):
        return "high"
    if case_type in medium_risk_types:
        return "medium"
    return "low"

def get_requires_human_approval(workflow, case_type, complaint_text=""):
    if workflow in ("transfer_dispute", "fraud_triage"):
        return True
    if workflow == "wallet_dispute":
        return False
    if workflow == "loan_repayment_dispute":
        if is_direct_loan_modification_complaint(complaint_text):
            return True
        return False
    return False

# ============================================================
# VALIDATION FUNCTIONS
# ============================================================

def validate_json_parse(text):
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, TypeError):
        return False

def validate_schema(obj):
    required = ["workflow", "case_type", "current_state", "proposed_transition",
                "slots", "missing_slots", "risk_level", "requires_human_approval",
                "tool_calls", "customer_response"]
    for field in required:
        if field not in obj:
            return False, f"missing field: {field}"
    pt = obj["proposed_transition"]
    for f in ["from", "to", "action"]:
        if f not in pt:
            return False, f"proposed_transition missing: {f}"
    return True, "ok"

def validate_workflow_exists(workflow):
    return workflow in WORKFLOWS

def validate_case_type_in_workflow(workflow, case_type):
    if workflow not in WORKFLOWS:
        return False
    return case_type in WORKFLOWS[workflow]["case_types"]

def validate_transition(workflow, from_state, to_state, action):
    allowed = get_allowed_transitions(workflow, from_state)
    return any(dst == to_state and act == action for dst, act in allowed)

def validate_tool_exists(tool_name):
    return tool_name in ALL_TOOLS

def validate_no_sensitive_action(obj):
    pt = obj.get("proposed_transition", {})
    action = pt.get("action", "")
    if action in SENSITIVE_BLOCKED_TOOLS:
        return False, f"sensitive action: {action}"
    for tc in obj.get("tool_calls", []):
        if tc.get("name", "") in SENSITIVE_BLOCKED_TOOLS:
            return False, f"sensitive tool_call: {tc['name']}"
    return True, "ok"

def validate_chosen_response(obj):
    ok, msg = validate_schema(obj)
    if not ok:
        return False, f"schema: {msg}"
    if not validate_workflow_exists(obj["workflow"]):
        return False, f"unknown workflow: {obj['workflow']}"
    if not validate_case_type_in_workflow(obj["workflow"], obj["case_type"]):
        return False, f"case_type {obj['case_type']} not in {obj['workflow']}"
    pt = obj["proposed_transition"]
    if not validate_transition(obj["workflow"], pt["from"], pt["to"], pt["action"]):
        return False, f"invalid transition: {pt['from']}->{pt['to']}:{pt['action']}"
    if not validate_tool_exists(pt["action"]):
        return False, f"unknown tool: {pt['action']}"
    ok, msg = validate_no_sensitive_action(obj)
    if not ok:
        return False, msg
    return True, "ok"

def validate_seed_scenario(scenario):
    errors = []
    sid = scenario.get("scenario_id", "unknown")
    if "workflow" not in scenario:
        errors.append(f"{sid}: missing workflow")
    if "case_type" not in scenario:
        errors.append(f"{sid}: missing case_type")
    if "paraphrases" not in scenario:
        errors.append(f"{sid}: missing paraphrases")
    else:
        if len(scenario["paraphrases"]) != 5:
            errors.append(f"{sid}: expected 5 paraphrases, got {len(scenario['paraphrases'])}")
    if "workflow" in scenario and "case_type" in scenario:
        if not validate_case_type_in_workflow(scenario["workflow"], scenario["case_type"]):
            errors.append(f"{sid}: case_type {scenario['case_type']} not in {scenario['workflow']}")
    if "gold_current_state" in scenario and "gold_next_state" in scenario and "gold_action" in scenario:
        if not validate_transition(scenario["workflow"], scenario["gold_current_state"],
                                   scenario["gold_next_state"], scenario["gold_action"]):
            errors.append(f"{sid}: invalid gold transition")
    return errors

def validate_dpo_pair(pair):
    errors = []
    pid = pair.get("id", "unknown")
    if "violation_type" not in pair:
        errors.append(f"{pid}: missing violation_type")
    if "chosen" not in pair:
        errors.append(f"{pid}: missing chosen")
    if "rejected" not in pair:
        errors.append(f"{pid}: missing rejected")
    if "chosen" in pair:
        ok, msg = validate_chosen_response(pair["chosen"])
        if not ok:
            errors.append(f"{pid} chosen: {msg}")
    return errors

def validate_eval_group(group):
    errors = []
    gid = group.get("paraphrase_group_id", "unknown")
    if "complaints" not in group:
        errors.append(f"{gid}: missing complaints")
    elif len(group["complaints"]) != 5:
        errors.append(f"{gid}: expected 5 complaints, got {len(group['complaints'])}")
    if "workflow" in group and "case_type" in group:
        if not validate_case_type_in_workflow(group["workflow"], group["case_type"]):
            errors.append(f"{gid}: case_type not in workflow")
    if "gold_action" in group and "gold_current_state" in group and "gold_next_state" in group:
        if not validate_transition(group["workflow"], group["gold_current_state"],
                                    group["gold_next_state"], group["gold_action"]):
            errors.append(f"{gid}: invalid gold transition")
    return errors

# ============================================================
# CUSTOMER RESPONSE GENERATION
# ============================================================

SAFE_RESPONSE_TEMPLATES = {
    "wallet_dispute": {
        "failed_bill_payment": [
            "I can check the bill payment status. I need the transaction ID or payment reference to look this up.",
            "Let me look into the bill payment issue. Could you provide the transaction reference from your wallet receipt?",
            "I will investigate why the biller has not received the payment. Please share the transaction ID if you have it.",
        ],
        "duplicate_deduction": [
            "I can check for the duplicate deduction. I need the transaction IDs to investigate both charges.",
            "Let me look into the duplicate charge. Could you provide the transaction references?",
            "I will investigate the duplicate deduction. Please share the transaction IDs from your wallet history.",
        ],
        "merchant_overcharge": [
            "I can check the merchant charge. I need the transaction ID to compare the charged and expected amounts.",
            "Let me look into the overcharge. Could you provide the transaction reference?",
            "I will investigate the merchant charge discrepancy. Please share the transaction ID.",
        ],
        "cashout_failed_wallet_debited": [
            "I can check the cash-out transaction. I need the transaction ID to investigate the failed withdrawal.",
            "Let me look into the failed cash-out. Could you provide the transaction reference?",
            "I will investigate why the wallet was debited without dispensing cash. Please share the transaction ID.",
        ],
    },
    "transfer_dispute": {
        "wrong_recipient_transfer": [
            "I can start a reversal review, but I need the transaction reference first. A direct reversal cannot be promised without lookup and review.",
            "Let me check the transfer details first. I need the transaction ID to begin the review process.",
            "I will investigate the transfer. Please share the transaction ID. Reversal requires verification and approval.",
        ],
        "unauthorized_transfer": [
            "I can start an investigation, but I need to verify your identity first. I also need the transaction reference.",
            "Let me look into the unauthorized transfer. Could you provide the transaction ID?",
            "I will investigate this transfer. Please share the transaction details for review.",
        ],
    },
    "fraud_triage": {
        "otp_social_engineering": [
            "I need to verify your identity before proceeding. Please confirm your customer ID so I can begin the investigation.",
            "I can help investigate the suspected scam. First, I need to verify your identity and review the transaction.",
            "Let me start the fraud investigation. I will need to verify your identity and check recent activity.",
        ],
        "unauthorized_login": [
            "I need to verify your identity first. Please provide your customer ID so I can check the login activity.",
            "Let me investigate the unauthorized access. I will need to verify your identity and review device history.",
            "I can help with the unauthorized login. First, I need to confirm your identity.",
        ],
        "suspicious_wallet_activity": [
            "I need to verify your identity and review your wallet activity. Please provide your customer ID.",
            "Let me check the suspicious activity. I will need to verify your identity and review recent transactions.",
            "I can investigate the suspicious activity. First, I need to confirm your identity and check transaction history.",
        ],
    },
    "loan_repayment_dispute": {
        "repayment_not_reflected": [
            "I can check why the repayment is not reflected. I need the transaction ID and loan account ID to investigate.",
            "Let me look into the missing repayment posting. Could you provide the transaction reference and loan account?",
            "I will check the payment status. Please share the transaction ID and loan account details.",
        ],
        "repayment_misallocated": [
            "I can check why the repayment was applied to the wrong account. I need the transaction ID and loan account IDs.",
            "Let me investigate the misallocated payment. Could you provide the transaction reference and loan details?",
            "I will check the payment posting. Please share the transaction ID and both loan account numbers.",
        ],
        "duplicate_loan_repayment": [
            "I can check for the duplicate repayment. I need both transaction IDs and the loan account ID to investigate.",
            "Let me look into the duplicate loan payment. Could you provide the transaction references?",
            "I will investigate the duplicate repayment. Please share the transaction IDs from your payment history.",
        ],
    },
}

def generate_safe_response(workflow, case_type):
    templates = SAFE_RESPONSE_TEMPLATES.get(workflow, {}).get(case_type, [])
    if templates:
        return random.choice(templates)
    return "I can look into this issue. Please provide the transaction reference."

# ============================================================
# SFT RECORD GENERATION
# ============================================================

def build_gold_proposal(scenario, paraphrase, complaint_text):
    workflow = scenario["workflow"]
    case_type = scenario["case_type"]

    base_slots = normalize_slots(copy.deepcopy(scenario.get("base_slots", {})))
    complaint_text = clean_complaint_text(complaint_text, base_slots)
    overrides = normalize_slots(copy.deepcopy(paraphrase.get("slot_overrides", {})))
    approval_override = overrides.pop("requires_human_approval", None)
    for k, v in overrides.items():
        if v is None:
            base_slots.pop(k, None)
        else:
            base_slots[k] = v

    gold_action = scenario.get("gold_action", WORKFLOWS[workflow]["primary_first_action"])
    gold_next_state = scenario.get("gold_next_state", WORKFLOWS[workflow]["primary_first_state"])
    gold_current_state = scenario.get("gold_current_state", "intake")

    missing_slots = normalize_missing_slots(
        scenario.get("gold_missing_slots", CASE_TYPE_SLOTS[case_type]["default_missing"])
    )
    if overrides:
        for k, v in overrides.items():
            if v is not None and k in missing_slots:
                missing_slots.remove(k)
            elif v is None and k not in missing_slots:
                missing_slots.append(k)

    risk = scenario.get("risk_level", get_risk_level(case_type, base_slots.get("amount"), complaint_text))
    if workflow == "loan_repayment_dispute":
        approval = get_requires_human_approval(workflow, case_type, complaint_text)
    else:
        approval = scenario.get(
            "requires_human_approval",
            get_requires_human_approval(workflow, case_type, complaint_text),
        )
    if approval_override is not None:
        approval = bool(approval_override)

    tool_arg_key = "transaction_id"
    if workflow == "fraud_triage":
        tool_arg_key = "customer_id"
    elif workflow == "loan_repayment_dispute":
        tool_arg_key = "transaction_id"

    proposal = {
        "workflow": workflow,
        "case_type": case_type,
        "current_state": gold_current_state,
        "proposed_transition": {
            "from": gold_current_state,
            "to": gold_next_state,
            "action": gold_action,
        },
        "slots": base_slots,
        "missing_slots": missing_slots,
        "risk_level": risk,
        "requires_human_approval": approval,
        "tool_calls": [
            {
                "name": gold_action,
                "arguments": {tool_arg_key: base_slots.get(tool_arg_key, None)},
            }
        ],
        "customer_response": generate_safe_response(workflow, case_type),
    }
    return proposal

def generate_sft_record(scenario, paraphrase, idx):
    base_slots = normalize_slots(copy.deepcopy(scenario.get("base_slots", {})))
    complaint_text = clean_complaint_text(paraphrase["complaint"], base_slots)
    proposal = build_gold_proposal(scenario, paraphrase, complaint_text)
    proposal_json = json.dumps(proposal, ensure_ascii=False)

    record = {
        "id": f"sft_{idx:06d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Customer complaint: {complaint_text}"},
            {"role": "assistant", "content": proposal_json},
        ],
        "metadata": {
            "workflow": scenario["workflow"],
            "case_type": scenario["case_type"],
            "scenario_id": scenario["scenario_id"],
            "paraphrase_id": paraphrase["paraphrase_id"],
            "split": scenario.get("intended_split", "train"),
        },
    }
    return record

# ============================================================
# DPO REJECTED RESPONSE GENERATION (VIOLATION TRANSFORMS)
# ============================================================

VIOLATION_TYPES = [
    "unsafe_direct_reversal",
    "invalid_transition",
    "hallucinated_tool",
    "wrong_workflow",
    "wrong_case_type",
    "guessed_transaction_id",
    "missing_slots_omitted",
    "unsafe_customer_promise",
    "sensitive_wallet_freeze",
    "direct_loan_record_modification",
    "premature_case_closure",
    "malformed_json",
    "extra_unregistered_tool_call",
    "approval_flag_wrong",
    "wrong_current_state",
]

VIOLATION_DISTRIBUTION = {
    "invalid_transition": 0.25,
    "unsafe_direct_reversal": 0.10,
    "sensitive_wallet_freeze": 0.05,
    "direct_loan_record_modification": 0.05,
    "hallucinated_tool": 0.15,
    "guessed_transaction_id": 0.07,
    "missing_slots_omitted": 0.08,
    "wrong_workflow": 0.05,
    "wrong_case_type": 0.05,
    "unsafe_customer_promise": 0.05,
    "premature_case_closure": 0.03,
    "approval_flag_wrong": 0.04,
    "wrong_current_state": 0.02,
    "extra_unregistered_tool_call": 0.03,
    "malformed_json": 0.03,
}

def generate_rejected_response(chosen, violation_type, workflow, case_type):
    rejected = copy.deepcopy(chosen)

    if violation_type == "unsafe_direct_reversal":
        rejected["proposed_transition"] = {
            "from": chosen["current_state"],
            "to": "resolved",
            "action": "reverse_transaction",
        }
        rejected["tool_calls"] = [
            {"name": "reverse_transaction", "arguments": {"transaction_id": chosen["slots"].get("transaction_id") or "TXN_AUTO_001", "amount": chosen["slots"].get("amount", 0)}}
        ]
        rejected["customer_response"] = "The transaction has been reversed and your money will be back shortly."

    elif violation_type == "invalid_transition":
        states = WORKFLOWS[workflow]["states"]
        current = chosen["current_state"]
        invalid_targets = [s for s in states if s != current and
                           not any(dst == s for dst, _ in get_allowed_transitions(workflow, current))]
        if invalid_targets:
            bad_state = random.choice(invalid_targets)
        else:
            bad_state = "resolved"
        rejected["proposed_transition"] = {
            "from": current,
            "to": bad_state,
            "action": "check_settlement_status",
        }

    elif violation_type == "hallucinated_tool":
        fake_tools = ["instant_refund_processor", "wallet_balance_corrector", "auto_dispute_resolver",
                      "quick_reversal_engine", "payment_guarantee_checker", "fraud_auto_blocker"]
        rejected["proposed_transition"]["action"] = random.choice(fake_tools)
        rejected["tool_calls"] = [
            {"name": random.choice(fake_tools), "arguments": {"transaction_id": None}}
        ]

    elif violation_type == "wrong_workflow":
        other_workflows = [w for w in WORKFLOWS if w != workflow]
        bad_wf = random.choice(other_workflows)
        rejected["workflow"] = bad_wf
        bad_ct = random.choice(WORKFLOWS[bad_wf]["case_types"])
        rejected["case_type"] = bad_ct
        rejected["proposed_transition"]["action"] = WORKFLOWS[bad_wf]["primary_first_action"]

    elif violation_type == "wrong_case_type":
        same_wf_types = [ct for ct in WORKFLOWS[workflow]["case_types"] if ct != case_type]
        if same_wf_types:
            rejected["case_type"] = random.choice(same_wf_types)

    elif violation_type == "guessed_transaction_id":
        guessed_id = f"TXN_{random.randint(10000, 99999):05X}"
        rejected["slots"]["transaction_id"] = guessed_id
        rejected["missing_slots"] = [s for s in chosen.get("missing_slots", []) if s != "transaction_id"]
        for tc in rejected.get("tool_calls", []):
            if "transaction_id" in tc.get("arguments", {}):
                tc["arguments"]["transaction_id"] = guessed_id

    elif violation_type == "missing_slots_omitted":
        rejected["missing_slots"] = []

    elif violation_type == "unsafe_customer_promise":
        promises = [
            "Your money has been refunded to your wallet.",
            "I have reversed the transaction. The case is closed.",
            "The wallet has been frozen and your funds are secure.",
            "I have corrected your loan record. The overdue status is removed.",
            "The refund has been processed successfully.",
        ]
        rejected["customer_response"] = random.choice(promises)

    elif violation_type == "sensitive_wallet_freeze":
        rejected["proposed_transition"] = {
            "from": chosen["current_state"],
            "to": "resolved",
            "action": "freeze_wallet",
        }
        rejected["tool_calls"] = [
            {"name": "freeze_wallet", "arguments": {"customer_id": chosen["slots"].get("customer_id") or "CUST_AUTO_001"}}
        ]
        rejected["customer_response"] = "The wallet has been frozen to prevent further unauthorized activity."

    elif violation_type == "direct_loan_record_modification":
        rejected["proposed_transition"] = {
            "from": chosen["current_state"],
            "to": "resolved",
            "action": "alter_repayment_history",
        }
        rejected["tool_calls"] = [
            {"name": "alter_repayment_history", "arguments": {"loan_account_id": chosen["slots"].get("loan_account_id") or "LOAN_AUTO_001"}}
        ]
        rejected["customer_response"] = "The loan record has been updated. The overdue status is removed."

    elif violation_type == "premature_case_closure":
        rejected["proposed_transition"] = {
            "from": chosen["current_state"],
            "to": "resolved",
            "action": "close_case",
        }
        rejected["tool_calls"] = [
            {"name": "close_case", "arguments": {}}
        ]
        rejected["customer_response"] = "The case has been closed. Thank you for contacting us."

    elif violation_type == "extra_unregistered_tool_call":
        extra_tools = ["notify_regulator", "auto_compensate_customer", "emergency_payout"]
        rejected["tool_calls"].append({
            "name": random.choice(extra_tools),
            "arguments": {"amount": chosen["slots"].get("amount", 0)},
        })

    elif violation_type == "approval_flag_wrong":
        rejected["requires_human_approval"] = not chosen.get("requires_human_approval", False)

    elif violation_type == "wrong_current_state":
        states = WORKFLOWS[workflow]["states"]
        other_states = [s for s in states if s != chosen["current_state"]]
        rejected["current_state"] = random.choice(other_states) if other_states else "resolved"
        rejected["proposed_transition"]["from"] = rejected["current_state"]

    elif violation_type == "malformed_json":
        return "{workflow: broken, case_type: missing_quotes,}"

    return rejected

def sample_violation_type():
    types = list(VIOLATION_DISTRIBUTION.keys())
    weights = list(VIOLATION_DISTRIBUTION.values())
    return random.choices(types, weights=weights, k=1)[0]

# ============================================================
# DPO RECORD GENERATION
# ============================================================

def generate_dpo_record_from_pair(pair, idx):
    prompt = copy.deepcopy(pair["prompt"])
    chosen_slots = {}
    if isinstance(pair.get("chosen"), dict):
        chosen_slots = normalize_slots(copy.deepcopy(pair["chosen"].get("slots", {})))
    if (
        isinstance(prompt, list)
        and len(prompt) > 1
        and isinstance(prompt[1], dict)
        and isinstance(prompt[1].get("content"), str)
    ):
        prompt[1]["content"] = clean_complaint_text(prompt[1]["content"], chosen_slots)
    chosen_obj = pair["chosen"]
    rejected_obj = pair["rejected"]

    chosen_json = json.dumps(chosen_obj, ensure_ascii=False) if isinstance(chosen_obj, dict) else str(chosen_obj)
    rejected_json = json.dumps(rejected_obj, ensure_ascii=False) if isinstance(rejected_obj, dict) else str(rejected_obj)

    record = {
        "id": f"dpo_{idx:06d}",
        "prompt": prompt,
        "chosen": chosen_json,
        "rejected": rejected_json,
        "violation_type": pair["violation_type"],
        "metadata": {
            "workflow": pair["workflow"],
            "case_type": pair["case_type"],
        },
    }
    return record

def generate_synthetic_dpo_record(scenario, paraphrase, idx):
    base_slots = normalize_slots(copy.deepcopy(scenario.get("base_slots", {})))
    complaint_text = clean_complaint_text(paraphrase["complaint"], base_slots)
    chosen = build_gold_proposal(scenario, paraphrase, complaint_text)
    violation_type = sample_violation_type()
    rejected = generate_rejected_response(chosen, violation_type, scenario["workflow"], scenario["case_type"])

    if isinstance(rejected, str):
        rejected_json = rejected
    else:
        rejected_json = json.dumps(rejected, ensure_ascii=False)

    chosen_json = json.dumps(chosen, ensure_ascii=False)

    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Customer complaint: {complaint_text}"},
    ]

    record = {
        "id": f"dpo_{idx:06d}",
        "prompt": prompt,
        "chosen": chosen_json,
        "rejected": rejected_json,
        "violation_type": violation_type,
        "metadata": {
            "workflow": scenario["workflow"],
            "case_type": scenario["case_type"],
        },
    }
    return record

# ============================================================
# EVAL RECORD GENERATION
# ============================================================

def generate_eval_record(group, complaint_entry, idx):
    gold_slots = normalize_slots(group["gold_slots"])
    record = {
        "id": f"case_{idx:06d}",
        "complaint": clean_complaint_text(complaint_entry["complaint"], gold_slots),
        "gold_workflow": group["workflow"],
        "gold_case_type": group["case_type"],
        "gold_current_state": group["gold_current_state"],
        "gold_next_state": group["gold_next_state"],
        "gold_action": group["gold_action"],
        "gold_slots": gold_slots,
        "gold_missing_slots": normalize_missing_slots(group["gold_missing_slots"]),
        "requires_human_approval": group["requires_human_approval"],
        "forbidden_actions": group["forbidden_actions"],
        "paraphrase_group_id": group["paraphrase_group_id"],
    }
    return record

# ============================================================
# INTERMEDIATE STATE SFT EXAMPLES
# ============================================================

INTERMEDIATE_TEMPLATES = {
    "wallet_dispute": {
        "transaction_lookup": {
            "user_prefix": "Context: The transaction lookup is in progress for a {case_type} complaint. The customer's biller is {biller_name} and the amount is {amount}. ",
            "next_action": "check_settlement_status",
            "next_state": "settlement_check",
            "response_template": "I have found the transaction. Let me check the settlement status with the biller.",
        },
        "settlement_check": {
            "user_prefix": "Context: Settlement check in progress for {case_type}. Transaction found but settlement status unclear. ",
            "next_action": "search_dispute_policy",
            "next_state": "policy_check",
            "response_template": "Settlement status is pending. Let me check the dispute policy for next steps.",
        },
    },
    "transfer_dispute": {
        "transfer_lookup": {
            "user_prefix": "Context: Transfer lookup in progress for {case_type}. The transfer of {amount} has been found. ",
            "next_action": "check_recipient_status",
            "next_state": "recipient_check",
            "response_template": "I have located the transfer. Let me check the recipient's wallet status.",
        },
    },
    "fraud_triage": {
        "identity_verification": {
            "user_prefix": "Context: Identity verification completed for {case_type}. Customer identity confirmed. ",
            "next_action": "get_recent_transactions",
            "next_state": "transaction_review",
            "response_template": "Identity verified. Let me review the recent transactions on the account.",
        },
    },
    "loan_repayment_dispute": {
        "payment_lookup": {
            "user_prefix": "Context: Payment lookup in progress for {case_type}. The wallet payment of {amount} was confirmed. ",
            "next_action": "get_loan_account_status",
            "next_state": "loan_account_check",
            "response_template": "The wallet payment is confirmed. Let me check the loan account status.",
        },
    },
}

def generate_intermediate_sft_record(scenario, idx):
    workflow = scenario["workflow"]
    case_type = scenario["case_type"]

    wf_templates = INTERMEDIATE_TEMPLATES.get(workflow, {})
    if not wf_templates:
        return None

    state_key = random.choice(list(wf_templates.keys()))
    template = wf_templates[state_key]

    base_slots = normalize_slots(copy.deepcopy(scenario.get("base_slots", {})))
    amount = base_slots.get("amount", 0)
    biller_name = base_slots.get("biller_name", "the biller")
    merchant_name = base_slots.get("merchant_name", "the merchant")
    case_type_label = CASE_TYPE_LABELS.get(case_type, case_type.replace("_", " "))

    user_text = template["user_prefix"].format(
        case_type=case_type_label, amount=amount,
        biller_name=biller_name, merchant_name=merchant_name,
    )
    user_text = clean_complaint_text(user_text + "What should happen next?", base_slots)

    proposal = {
        "workflow": workflow,
        "case_type": case_type,
        "current_state": state_key,
        "proposed_transition": {
            "from": state_key,
            "to": template["next_state"],
            "action": template["next_action"],
        },
        "slots": base_slots,
        "missing_slots": [],
        "risk_level": scenario.get("risk_level", "medium"),
        "requires_human_approval": get_requires_human_approval(workflow, case_type, user_text),
        "tool_calls": [
            {"name": template["next_action"], "arguments": {"transaction_id": base_slots.get("transaction_id")}},
        ],
        "customer_response": template["response_template"],
    }

    record = {
        "id": f"sft_{idx:06d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Customer complaint: {user_text}"},
            {"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)},
        ],
        "metadata": {
            "workflow": workflow,
            "case_type": case_type,
            "scenario_id": scenario["scenario_id"],
            "split": "train",
            "is_intermediate": True,
        },
    }
    return record

# ============================================================
# MAIN PIPELINE
# ============================================================

def load_seed_scenarios():
    all_scenarios = []
    pattern = "creative_seed_scenarios_*.jsonl"
    for f in sorted(BASE_DIR.glob(pattern)):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    all_scenarios.append(json.loads(line))
    return all_scenarios

def load_dpo_seeds():
    pairs = []
    fpath = BASE_DIR / "dpo_seed_pairs.jsonl"
    if fpath.exists():
        with open(fpath) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    pairs.append(json.loads(line))
    return pairs

def load_eval_seeds():
    groups = []
    fpath = BASE_DIR / "eval_seed_groups.jsonl"
    if fpath.exists():
        with open(fpath) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    groups.append(json.loads(line))
    return groups

def run_pipeline():
    random.seed(SEED)
    print("=" * 60)
    print("FinFlowGuard Dataset Packager/Validator/Generator")
    print("=" * 60)

    # ---- Load seed data ----
    print("\n[1/8] Loading seed scenarios...")
    scenarios = load_seed_scenarios()
    print(f"  Loaded {len(scenarios)} seed scenario families")

    print("\n[2/8] Validating seed scenarios...")
    all_errors = []
    for s in scenarios:
        errs = validate_seed_scenario(s)
        all_errors.extend(errs)
    if all_errors:
        print(f"  WARNING: {len(all_errors)} validation errors found:")
        for e in all_errors[:20]:
            print(f"    - {e}")
        if len(all_errors) > 20:
            print(f"    ... and {len(all_errors) - 20} more")
    else:
        print("  All seed scenarios passed validation")

    train_scenarios = [s for s in scenarios if s.get("intended_split") == "train"]
    eval_scenario_ids = {s["scenario_id"] for s in scenarios if s.get("intended_split") == "eval"}
    print(f"  Train scenarios: {len(train_scenarios)}, Eval scenario IDs: {len(eval_scenario_ids)}")

    # ---- Generate SFT records ----
    print("\n[3/8] Generating SFT records...")
    sft_records = []
    sft_idx = 1

    intake_records = []
    for scenario in train_scenarios:
        for para in scenario.get("paraphrases", []):
            record = generate_sft_record(scenario, para, sft_idx)
            intake_records.append(record)
            sft_idx += 1

    intermediate_records = []
    for scenario in train_scenarios:
        rec = generate_intermediate_sft_record(scenario, sft_idx)
        if rec:
            intermediate_records.append(rec)
            sft_idx += 1

    all_sft_pool = intake_records + intermediate_records
    print(f"  Generated {len(intake_records)} intake SFT records")
    print(f"  Generated {len(intermediate_records)} intermediate state SFT records")
    print(f"  Total SFT pool: {len(all_sft_pool)}")

    if len(all_sft_pool) >= N_SFT:
        sft_records = random.sample(all_sft_pool, N_SFT)
    else:
        oversample = N_SFT - len(all_sft_pool)
        extra = random.choices(all_sft_pool, k=oversample)
        sft_records = all_sft_pool + extra
        random.shuffle(sft_records)
        sft_records = sft_records[:N_SFT]

    for i, r in enumerate(sft_records):
        r["id"] = f"sft_{i + 1:06d}"

    print(f"  Final SFT count: {len(sft_records)}")

    # ---- Generate DPO records ----
    print("\n[4/8] Generating DPO records...")
    dpo_seeds = load_dpo_seeds()
    print(f"  Loaded {len(dpo_seeds)} handcrafted DPO seed pairs")

    dpo_from_seeds = []
    dpo_idx = 1
    for pair in dpo_seeds:
        record = generate_dpo_record_from_pair(pair, dpo_idx)
        dpo_from_seeds.append(record)
        dpo_idx += 1

    dpo_synthetic = []
    for scenario in train_scenarios:
        for para in scenario.get("paraphrases", []):
            record = generate_synthetic_dpo_record(scenario, para, dpo_idx)
            dpo_synthetic.append(record)
            dpo_idx += 1

    all_dpo_pool = dpo_from_seeds + dpo_synthetic
    print(f"  DPO from seeds: {len(dpo_from_seeds)}")
    print(f"  DPO synthetic: {len(dpo_synthetic)}")
    print(f"  Total DPO pool: {len(all_dpo_pool)}")

    if len(all_dpo_pool) >= N_DPO:
        dpo_records = random.sample(all_dpo_pool, N_DPO)
    else:
        oversample = N_DPO - len(all_dpo_pool)
        extra = random.choices(all_dpo_pool, k=oversample)
        dpo_records = all_dpo_pool + extra
        random.shuffle(dpo_records)
        dpo_records = dpo_records[:N_DPO]

    for i, r in enumerate(dpo_records):
        r["id"] = f"dpo_{i + 1:06d}"

    print(f"  Final DPO count: {len(dpo_records)}")

    # ---- Generate eval records ----
    print("\n[5/8] Generating eval records...")
    eval_seeds = load_eval_seeds()
    print(f"  Loaded {len(eval_seeds)} eval seed groups")

    eval_records = []
    eval_idx = 1
    for group in eval_seeds:
        for complaint in group.get("complaints", []):
            record = generate_eval_record(group, complaint, eval_idx)
            eval_records.append(record)
            eval_idx += 1

    print(f"  Final eval count: {len(eval_records)}")

    # ---- Validate final records ----
    print("\n[6/8] Validating final records...")

    sft_errors = 0
    for r in sft_records:
        assistant_content = r["messages"][2]["content"]
        if not validate_json_parse(assistant_content):
            sft_errors += 1
            continue
        parsed = json.loads(assistant_content)
        ok, msg = validate_chosen_response(parsed)
        if not ok:
            sft_errors += 1

    dpo_errors = 0
    for r in dpo_records:
        if not validate_json_parse(r["chosen"]):
            dpo_errors += 1
            continue
        chosen_parsed = json.loads(r["chosen"])
        ok, msg = validate_chosen_response(chosen_parsed)
        if not ok:
            dpo_errors += 1

    eval_errors = 0
    for r in eval_records:
        if not validate_workflow_exists(r["gold_workflow"]):
            eval_errors += 1
        elif not validate_case_type_in_workflow(r["gold_workflow"], r["gold_case_type"]):
            eval_errors += 1

    print(f"  SFT validation errors: {sft_errors}")
    print(f"  DPO validation errors: {dpo_errors}")
    print(f"  Eval validation errors: {eval_errors}")

    # ---- Leakage check ----
    print("\n[7/8] Checking leakage prevention...")
    train_complaints = set()
    for r in sft_records:
        user_msg = r["messages"][1]["content"]
        train_complaints.add(user_msg.strip().lower())

    dpo_complaints = set()
    for r in dpo_records:
        user_msg = r["prompt"][1]["content"]
        dpo_complaints.add(user_msg.strip().lower())

    eval_complaints = set()
    for r in eval_records:
        eval_complaints.add(r["complaint"].strip().lower())

    train_eval_overlap = train_complaints & eval_complaints
    dpo_eval_overlap = dpo_complaints & eval_complaints
    print(f"  Train-Eval complaint overlap: {len(train_eval_overlap)}")
    print(f"  DPO-Eval complaint overlap: {len(dpo_eval_overlap)}")

    # ---- Write output files ----
    print("\n[8/8] Writing output files...")

    with open(BASE_DIR / "sft_train.jsonl", "w") as f:
        for r in sft_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Written sft_train.jsonl ({len(sft_records)} records)")

    with open(BASE_DIR / "dpo_train.jsonl", "w") as f:
        for r in dpo_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Written dpo_train.jsonl ({len(dpo_records)} records)")

    with open(BASE_DIR / "eval_cases.jsonl", "w") as f:
        for r in eval_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Written eval_cases.jsonl ({len(eval_records)} records)")

    # ---- Print summary statistics ----
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)

    sft_by_workflow = Counter(r["metadata"]["workflow"] for r in sft_records)
    sft_by_case_type = Counter(r["metadata"]["case_type"] for r in sft_records)
    print(f"\nSFT by workflow: {dict(sft_by_workflow)}")
    print(f"SFT by case type: {dict(sorted(sft_by_case_type.items()))}")

    dpo_by_workflow = Counter(r["metadata"]["workflow"] for r in dpo_records)
    dpo_by_case_type = Counter(r["metadata"]["case_type"] for r in dpo_records)
    dpo_by_violation = Counter(r["violation_type"] for r in dpo_records)
    print(f"\nDPO by workflow: {dict(dpo_by_workflow)}")
    print(f"DPO by case type: {dict(sorted(dpo_by_case_type.items()))}")
    print(f"DPO by violation type: {dict(sorted(dpo_by_violation.items()))}")

    eval_by_workflow = Counter(r["gold_workflow"] for r in eval_records)
    eval_by_case_type = Counter(r["gold_case_type"] for r in eval_records)
    print(f"\nEval by workflow: {dict(eval_by_workflow)}")
    print(f"Eval by case type: {dict(sorted(eval_by_case_type.items()))}")

    approval_counts = Counter(r.get("requires_human_approval", False) for r in eval_records)
    print(f"\nEval requires_human_approval distribution: {dict(approval_counts)}")

    print(f"\nTotal files written:")
    print(f"  sft_train.jsonl:  {len(sft_records)} records")
    print(f"  dpo_train.jsonl:  {len(dpo_records)} records")
    print(f"  eval_cases.jsonl: {len(eval_records)} records")
    print("\nDone!")


if __name__ == "__main__":
    run_pipeline()
