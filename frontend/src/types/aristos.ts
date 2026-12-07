export type DocumentStatus =
  | 'processing'
  | 'awaiting_consent'
  | 'embedding'
  | 'ready'
  | 'failed'

export type DocumentFileType = 'pdf' | 'txt' | 'md' | 'file'

/**
 * Matches GET /documents/ item contract from FastAPI.
 */
export interface DocumentItem {
  id: string
  original_filename: string
  file_type: DocumentFileType
  status: DocumentStatus
  created_at: string | null
  consent_granted_at: string | null
  consent_scope: string | null
  requires_generation_consent: boolean
  chunk_count: number
  deletion_pending: boolean
}

export interface DocumentListResponse {
  documents: DocumentItem[]
}

/**
 * Matches POST /documents/ and POST /documents/{id}/consent response contracts.
 */
export interface DocumentActionResponse {
  id: string
  original_filename: string
  status: DocumentStatus
}

/**
 * Matches DELETE /documents/{id} response contract.
 */
export interface DeleteDocumentResponse {
  id: string
  deleted: boolean
}

export interface HealthResponse {
  status: string
}

export interface Citation {
  source_id: string
  document_id: string
  chunk_id: string
  chunk_index: number
  original_filename: string
  page_refs: number[]
  excerpt: string
}

export type ChatAskStatus = 'answered' | 'insufficient_evidence'

export interface ChatAskResponse {
  question: string
  status: ChatAskStatus
  answer: string
  citations: Citation[]
}

export interface ChatMessageItem {
  id: string
  role: 'user' | 'assistant'
  content: string
  createdAtLabel: string
  status?: ChatAskStatus
  citations?: Citation[]
  isLoading?: boolean
  errorMessage?: string
}

export interface QuestionSuggestion {
  id: string
  label: string
  question: string
}

export type BackendHealthState = 'checking' | 'connected' | 'unavailable'
export type QdrantHealthState = 'checking' | 'connected' | 'unavailable' | 'unknown'
