import type {
  ChatAskResponse,
  DeleteDocumentResponse,
  DocumentActionResponse,
  DocumentListResponse,
  HealthResponse,
} from '../types/aristos'

const DEFAULT_API_BASE_URL = '/api'

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL
  const raw =
    typeof configured === 'string' && configured.trim().length > 0
      ? configured.trim()
      : DEFAULT_API_BASE_URL
  return raw.replace(/\/+$/, '')
}

export type ApiErrorKind = 'http' | 'timeout' | 'aborted' | 'network'

export class ApiError extends Error {
  readonly kind: ApiErrorKind
  readonly status?: number

  constructor(
    message: string,
    options: { kind: ApiErrorKind; status?: number },
  ) {
    super(message)
    this.name = 'ApiError'
    this.kind = options.kind
    this.status = options.status
  }
}

const TIMEOUT_HEALTH_MS = 10_000
const TIMEOUT_LIST_MS = 15_000
const TIMEOUT_UPLOAD_MS = 75_000
const TIMEOUT_CONSENT_MS = 135_000
const TIMEOUT_DELETE_MS = 30_000
// Covers combined backend query embedding budget (120s) + generation budget (60s) + overhead
export const TIMEOUT_CHAT_MS = 190_000

function sanitizeServerDetail(detail: unknown): string | null {
  if (typeof detail === 'string') {
    const cleaned = detail.replace(/\s+/g, ' ').trim()
    if (!cleaned) return null
    if (/traceback|exception|file "/i.test(cleaned)) {
      return null
    }
    return cleaned.slice(0, 240)
  }

  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0] as { msg?: unknown; loc?: unknown } | undefined
    if (first && typeof first.msg === 'string') {
      const cleaned = first.msg.replace(/\s+/g, ' ').trim()
      return cleaned ? cleaned.slice(0, 240) : null
    }
  }

  return null
}

function formatHttpErrorMessage(
  status: number,
  detail: string | null,
  operation: string,
): string {
  if (status === 404) {
    return detail ?? 'Requested resource was not found.'
  }
  if (status === 409) {
    return detail ?? 'Operation conflicts with the current document state.'
  }
  if (status === 422) {
    return detail ?? 'Validation failed for the submitted input.'
  }
  if (status === 429) {
    return (
      detail ??
      'Gemini API rate limit or free-tier quota reached. Wait before trying again.'
    )
  }
  if (status === 502) {
    return (
      detail ??
      'Upstream AI provider or Qdrant vector store reported an error.'
    )
  }
  if (status === 503) {
    return detail ?? 'Required backend service is currently unavailable.'
  }
  if (status === 504) {
    return (
      detail ??
      'The backend request timed out while waiting for an external service.'
    )
  }
  if (status >= 500) {
    return `Server error while ${operation}. Check backend logs or configuration.`
  }
  return detail ?? `Request failed (${status}) while ${operation}.`
}

async function requestJson<T>(
  path: string,
  options: {
    method?: 'GET' | 'POST' | 'DELETE'
    body?: BodyInit
    isJsonBody?: boolean
    timeoutMs: number
    signal?: AbortSignal
    operation: string
  },
): Promise<T> {
  const controller = new AbortController()
  let timedOut = false
  let abortedByCaller = false

  const onCallerAbort = () => {
    abortedByCaller = true
    controller.abort()
  }

  if (options.signal) {
    if (options.signal.aborted) {
      throw new ApiError('Request was cancelled.', { kind: 'aborted' })
    }
    options.signal.addEventListener('abort', onCallerAbort, { once: true })
  }

  const timeoutId = window.setTimeout(() => {
    timedOut = true
    controller.abort()
  }, options.timeoutMs)

  const headers = new Headers()
  headers.set('Accept', 'application/json')
  if (options.isJsonBody) {
    headers.set('Content-Type', 'application/json')
  }

  try {
    const response = await fetch(`${getApiBaseUrl()}${path}`, {
      method: options.method ?? 'GET',
      body: options.body,
      headers,
      signal: controller.signal,
    })

    const contentType = response.headers.get('content-type') ?? ''
    let parsedBody: unknown = null
    if (contentType.includes('application/json')) {
      try {
        parsedBody = await response.json()
      } catch {
        parsedBody = null
      }
    }

    if (!response.ok) {
      const detail =
        parsedBody && typeof parsedBody === 'object' && 'detail' in parsedBody
          ? sanitizeServerDetail((parsedBody as { detail: unknown }).detail)
          : null
      throw new ApiError(
        formatHttpErrorMessage(response.status, detail, options.operation),
        { kind: 'http', status: response.status },
      )
    }

    if (parsedBody === null) {
      throw new ApiError(
        `Unexpected response format received while ${options.operation}.`,
        { kind: 'http', status: response.status },
      )
    }

    return parsedBody as T
  } catch (error) {
    if (error instanceof ApiError) {
      throw error
    }
    if (timedOut) {
      throw new ApiError(
        `Client request timed out while ${options.operation}. Refreshing document status to check backend state.`,
        { kind: 'timeout' },
      )
    }
    if (abortedByCaller || (error instanceof DOMException && error.name === 'AbortError')) {
      throw new ApiError('Request was cancelled.', { kind: 'aborted' })
    }
    throw new ApiError(
      'Unable to reach the Aristos backend API. Confirm FastAPI is running.',
      { kind: 'network' },
    )
  } finally {
    window.clearTimeout(timeoutId)
    if (options.signal) {
      options.signal.removeEventListener('abort', onCallerAbort)
    }
  }
}

export function fetchBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health', {
    method: 'GET',
    timeoutMs: TIMEOUT_HEALTH_MS,
    signal,
    operation: 'checking backend health',
  })
}

export function fetchQdrantHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health/qdrant', {
    method: 'GET',
    timeoutMs: TIMEOUT_HEALTH_MS,
    signal,
    operation: 'checking Qdrant health',
  })
}

export function fetchDocuments(signal?: AbortSignal): Promise<DocumentListResponse> {
  return requestJson<DocumentListResponse>('/documents/', {
    method: 'GET',
    timeoutMs: TIMEOUT_LIST_MS,
    signal,
    operation: 'loading documents',
  })
}

export function uploadDocument(
  file: File,
  signal?: AbortSignal,
): Promise<DocumentActionResponse> {
  const formData = new FormData()
  formData.append('file', file)
  return requestJson<DocumentActionResponse>('/documents/', {
    method: 'POST',
    body: formData,
    isJsonBody: false,
    timeoutMs: TIMEOUT_UPLOAD_MS,
    signal,
    operation: 'uploading document',
  })
}

export function grantDocumentConsent(
  documentId: string,
  granted: boolean,
  signal?: AbortSignal,
): Promise<DocumentActionResponse> {
  return requestJson<DocumentActionResponse>(
    `/documents/${encodeURIComponent(documentId)}/consent`,
    {
      method: 'POST',
      body: JSON.stringify({ granted }),
      isJsonBody: true,
      timeoutMs: TIMEOUT_CONSENT_MS,
      signal,
      operation: 'applying consent and indexing document',
    },
  )
}

export function deleteDocument(
  documentId: string,
  signal?: AbortSignal,
): Promise<DeleteDocumentResponse> {
  return requestJson<DeleteDocumentResponse>(
    `/documents/${encodeURIComponent(documentId)}`,
    {
      method: 'DELETE',
      timeoutMs: TIMEOUT_DELETE_MS,
      signal,
      operation: 'deleting document',
    },
  )
}

export function askQuestion(
  question: string,
  topK = 5,
  signal?: AbortSignal,
): Promise<ChatAskResponse> {
  return requestJson<ChatAskResponse>('/chat/ask', {
    method: 'POST',
    body: JSON.stringify({ question: question.trim(), top_k: topK }),
    isJsonBody: true,
    timeoutMs: TIMEOUT_CHAT_MS,
    signal,
    operation: 'generating grounded answer',
  })
}
