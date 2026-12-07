import type { ChatAskResponse, DocumentItem } from '../types/aristos'

/**
 * Isolated synthetic fixtures retained strictly for future frontend unit tests (Phase 6C).
 * Not imported by any production runtime code.
 */
export const TEST_MOCK_DOCUMENTS: DocumentItem[] = [
  {
    id: 'doc-01-runbook',
    original_filename: 'service-release-readiness-runbook-v2.4.pdf',
    file_type: 'pdf',
    status: 'ready',
    created_at: '2026-12-07T00:00:00',
    consent_granted_at: '2026-12-07T00:01:00',
    consent_scope: 'embedding_and_generation',
    requires_generation_consent: false,
    chunk_count: 14,
    deletion_pending: false,
  },
  {
    id: 'doc-03-legacy',
    original_filename: 'qdrant-vector-schema-migration-notes-legacy.pdf',
    file_type: 'pdf',
    status: 'ready',
    created_at: '2026-12-06T00:00:00',
    consent_granted_at: '2026-12-06T00:01:00',
    consent_scope: null,
    requires_generation_consent: true,
    chunk_count: 9,
    deletion_pending: false,
  },
]

export const TEST_MOCK_CHAT_RESPONSE: ChatAskResponse = {
  question: 'What readiness checks are required before rollout?',
  status: 'answered',
  answer:
    'Services must pass health-probe stability checks for 15 consecutive minutes before promoting canary traffic [S1].',
  citations: [
    {
      source_id: 'S1',
      document_id: 'doc-01-runbook',
      chunk_id: 'doc-01-runbook_c3',
      chunk_index: 3,
      original_filename: 'service-release-readiness-runbook-v2.4.pdf',
      page_refs: [4, 5],
      excerpt:
        'Section 3.2 Canary Promotion Gate: Hold canary allocation at 5% for a minimum of 15 consecutive minutes.',
    },
  ],
}
