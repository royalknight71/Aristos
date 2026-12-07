import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  ApiError,
  TIMEOUT_CHAT_MS,
  askQuestion,
  deleteDocument,
  fetchBackendHealth,
  fetchDocuments,
  fetchQdrantHealth,
  grantDocumentConsent,
  uploadDocument,
} from './aristosApi'

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

describe('aristosApi', () => {
  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('fetches backend health, qdrant health, and document list', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(jsonResponse({ status: 'ok' }))
      .mockResolvedValueOnce(jsonResponse({ status: 'ok' }))
      .mockResolvedValueOnce(jsonResponse({ documents: [] }))

    await expect(fetchBackendHealth()).resolves.toEqual({ status: 'ok' })
    await expect(fetchQdrantHealth()).resolves.toEqual({ status: 'ok' })
    await expect(fetchDocuments()).resolves.toEqual({ documents: [] })

    expect(fetchSpy).toHaveBeenNthCalledWith(
      1,
      '/api/health',
      expect.objectContaining({ method: 'GET' }),
    )
    expect(fetchSpy).toHaveBeenNthCalledWith(
      2,
      '/api/health/qdrant',
      expect.objectContaining({ method: 'GET' }),
    )
    expect(fetchSpy).toHaveBeenNthCalledWith(
      3,
      '/api/documents/',
      expect.objectContaining({ method: 'GET' }),
    )
  })

  it('uploads multipart FormData without manually setting Content-Type', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse({
        id: 'doc-1',
        original_filename: 'guide.md',
        status: 'awaiting_consent',
      }),
    )

    const file = new File(['# Hello'], 'guide.md', { type: 'text/markdown' })
    const result = await uploadDocument(file)

    expect(result.status).toBe('awaiting_consent')
    expect(fetchSpy).toHaveBeenCalledTimes(1)
    const [, init] = fetchSpy.mock.calls[0]
    expect(init?.method).toBe('POST')
    expect(init?.body).toBeInstanceOf(FormData)
    const headers = init?.headers as Headers
    expect(headers.has('Content-Type')).toBe(false)
    expect(headers.get('Accept')).toBe('application/json')
  })

  it('sends explicit consent payload and document-scoped DELETE', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        jsonResponse({
          id: 'doc-1',
          original_filename: 'guide.md',
          status: 'ready',
        }),
      )
      .mockResolvedValueOnce(jsonResponse({ id: 'doc-1', deleted: true }))

    await expect(grantDocumentConsent('doc-1', true)).resolves.toMatchObject({
      status: 'ready',
    })
    await expect(deleteDocument('doc-1')).resolves.toEqual({
      id: 'doc-1',
      deleted: true,
    })

    const [, consentInit] = fetchSpy.mock.calls[0]
    expect(consentInit?.method).toBe('POST')
    expect(consentInit?.body).toBe(JSON.stringify({ granted: true }))
    expect((consentInit?.headers as Headers).get('Content-Type')).toBe(
      'application/json',
    )

    expect(fetchSpy.mock.calls[1][0]).toBe('/api/documents/doc-1')
    expect(fetchSpy.mock.calls[1][1]?.method).toBe('DELETE')
  })

  it('sends only trimmed question and top_k to /chat/ask with zero retries', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse({
        question: 'What is the SLA?',
        status: 'answered',
        answer: 'The SLA is 99.9% [S1].',
        citations: [],
      }),
    )

    await askQuestion('   What is the SLA?   ', 5)

    expect(fetchSpy).toHaveBeenCalledTimes(1)
    const [url, init] = fetchSpy.mock.calls[0]
    expect(url).toBe('/api/chat/ask')
    expect(init?.method).toBe('POST')
    expect(JSON.parse(String(init?.body))).toEqual({
      question: 'What is the SLA?',
      top_k: 5,
    })
  })

  it.each([
    [422, { detail: [{ msg: 'Question cannot be empty' }] }, 'Question cannot be empty'],
    [429, { detail: 'Daily quota exhausted' }, 'Daily quota exhausted'],
    [502, { detail: 'Upstream Qdrant error' }, 'Upstream Qdrant error'],
    [504, { detail: 'Generation timed out' }, 'Generation timed out'],
  ])(
    'maps HTTP %s errors without automatic retries',
    async (status, payload, expectedMessage) => {
      const fetchSpy = vi
        .spyOn(globalThis, 'fetch')
        .mockResolvedValueOnce(jsonResponse(payload, status))

      await expect(askQuestion('test')).rejects.toMatchObject({
        kind: 'http',
        status,
        message: expectedMessage,
      })
      expect(fetchSpy).toHaveBeenCalledTimes(1)
    },
  )

  it('sanitizes raw exception tracebacks in server error responses', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse(
        {
          detail: 'Traceback (most recent call last): File "app/main.py", line 42',
        },
        500,
      ),
    )

    await expect(fetchDocuments()).rejects.toMatchObject({
      kind: 'http',
      status: 500,
      message: 'Server error while loading documents. Check backend logs or configuration.',
    })
  })

  it('handles network errors without retries', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))

    await expect(deleteDocument('doc-1')).rejects.toMatchObject({
      kind: 'network',
      message: 'Unable to reach the Aristos backend API. Confirm FastAPI is running.',
    })
    expect(fetchSpy).toHaveBeenCalledTimes(1)
  })

  it('aligns chat timeout with combined backend budgets and aborts on client timeout', async () => {
    expect(TIMEOUT_CHAT_MS).toBeGreaterThanOrEqual(180_000)
    vi.useFakeTimers()

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(
      (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'))
          })
        }),
    )

    const pending = askQuestion('Slow question')
    const expectation = expect(pending).rejects.toBeInstanceOf(ApiError)
    const kindCheck = expect(pending).rejects.toMatchObject({ kind: 'timeout' })

    await vi.advanceTimersByTimeAsync(TIMEOUT_CHAT_MS)
    await expectation
    await kindCheck
    expect(fetchSpy).toHaveBeenCalledTimes(1)
  })

  it('supports caller AbortController cancellation', async () => {
    const controller = new AbortController()
    vi.spyOn(globalThis, 'fetch').mockImplementation(
      (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'))
          })
        }),
    )

    const pending = askQuestion('Cancel me', 5, controller.signal)
    controller.abort()

    await expect(pending).rejects.toMatchObject({ kind: 'aborted' })
  })
})
