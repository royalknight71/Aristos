"""Policy foundations for fail-closed agent output control."""

from app.policy.egress import (
    ALLOWED_CITATION_FIELDS,
    ALLOWED_TOP_LEVEL_FIELDS,
    DENIED_EGRESS_MESSAGE,
    AgentEgressDecision,
    AgentEgressPermissions,
    EgressDecisionLevel,
    apply_agent_egress_policy,
    build_denied_egress_response,
    decide_agent_egress,
)

__all__ = [
    "ALLOWED_CITATION_FIELDS",
    "ALLOWED_TOP_LEVEL_FIELDS",
    "DENIED_EGRESS_MESSAGE",
    "AgentEgressDecision",
    "AgentEgressPermissions",
    "EgressDecisionLevel",
    "apply_agent_egress_policy",
    "build_denied_egress_response",
    "decide_agent_egress",
]
