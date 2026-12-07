import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import App from '../App'
import { TEST_MOCK_DOCUMENTS } from '../data/mockWorkspace'
import type { ChatAskResponse } from '../types/aristos'

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function setupConnectedAppFetch(
  askHandler: (
    question: string,
    init?: RequestInit,
  ) => Promise<Response> | Response,
) {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (url === '/api/health' || url === '/api/health/qdrant') {
      return jsonResponse({ status: 'ok' })
    }
    if (url === '/api/documents/' && method === 'GET') {
      return jsonResponse({ documents: [TEST_MOCK_DOCUMENTS[0]] })
    }
    if (url === '/api/chat/ask' && method === 'POST') {
      const parsed = JSON.parse(String(init?.body)) as { question: string }
      return askHandler(parsed.question, init)
    }
    throw new Error(`Unexpected request: ${method} ${url}`)
  })
}

describe('Chat and citation workflows', () => {
  it('blocks empty/whitespace questions and enforces 2,000-character limit', async () => {
    const user = userEvent.setup()
    const fetchSpy = setupConnectedAppFetch(() =>
      jsonResponse({
        question: 'ok',
        status: 'answered',
        answer: 'Ok [S1].',
        citations: [],
      }),
    )

    render(<App />)
    const composer = await screen.findByPlaceholderText(
      /ask anything about your documents/i,
    )
    const askBtn = screen.getByRole('button', { name: /send question/i })

    expect(askBtn).toBeDisabled()
    expect(composer).toHaveAttribute('maxlength', '2000')

    await user.type(composer, '   ')
    expect(askBtn).toBeDisabled()
    await user.keyboard('{Enter}')

    expect(
      fetchSpy.mock.calls.filter(([u]) => String(u) === '/api/chat/ask'),
    ).toHaveLength(0)
  })

  it('sends one request per submission, blocks duplicates while pending, and renders citations/copy safely', async () => {
    const user = userEvent.setup()
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    })

    let resolveFirstAsk!: (resp: Response) => void
    let callCount = 0

    const fetchSpy = setupConnectedAppFetch(() => {
      callCount += 1
      if (callCount === 1) {
        return new Promise<Response>((resolve) => {
          resolveFirstAsk = resolve
        })
      }
      return jsonResponse({
        question: 'Second',
        status: 'answered',
        answer: 'Second answer uses markdown doc [S1].',
        citations: [
          {
            source_id: 'S1',
            document_id: 'doc-md',
            chunk_id: 'doc-md_c0',
            chunk_index: 0,
            original_filename: 'webhook-adr.md',
            page_refs: [],
            excerpt: 'Second excerpt <img src=x onerror=alert(2)>',
          },
        ],
      } satisfies ChatAskResponse)
    })

    render(<App />)
    const composer = await screen.findByPlaceholderText(
      /ask anything about your documents/i,
    )
    await user.type(composer, 'First question')
    await user.click(screen.getByRole('button', { name: /send question/i }))

    // Duplicate click while loading is blocked
    expect(screen.getByRole('button', { name: /sending question/i })).toBeDisabled()
    expect(
      fetchSpy.mock.calls.filter(([u]) => String(u) === '/api/chat/ask'),
    ).toHaveLength(1)

    resolveFirstAsk(
      jsonResponse({
        question: 'First question',
        status: 'answered',
        answer: 'First answer <script>alert(1)</script> [S1].',
        citations: [
          {
            source_id: 'S1',
            document_id: 'doc-pdf',
            chunk_id: 'doc-pdf_c2',
            chunk_index: 2,
            original_filename: 'release-runbook.pdf',
            page_refs: [4, 5],
            excerpt: 'First excerpt from PDF pages 4-5.',
          },
        ],
      } satisfies ChatAskResponse),
    )

    expect(
      await screen.findByText(/First answer <script>alert\(1\)<\/script>/),
    ).toBeInTheDocument()
    expect(document.querySelector('script')).toBeNull()

    // Ask second question with its own request-local S1
    await user.type(composer, 'Second question')
    await user.click(screen.getByRole('button', { name: /send question/i }))
    expect(await screen.findByText(/Second answer uses markdown doc/)).toBeInTheDocument()
    expect(document.querySelector('img')).toBeNull()

    // Click inline S1 inside the first answer vs second answer; each stays isolated
    const answers = screen.getAllByRole('article').filter((el) =>
      within(el).queryByRole('button', { name: /inspect source s1/i }),
    )
    expect(answers).toHaveLength(2)

    await user.click(within(answers[0]).getByRole('button', { name: /inspect source s1/i }))
    expect(within(answers[0]).getByText('First excerpt from PDF pages 4-5.')).toBeInTheDocument()
    expect(within(answers[0]).getByText('Pages 4, 5')).toBeInTheDocument()
    expect(
      within(answers[1]).queryByText('Second excerpt <img src=x onerror=alert(2)>'),
    ).not.toBeInTheDocument()

    await user.click(within(answers[1]).getByRole('button', { name: /inspect source s1/i }))
    expect(
      within(answers[1]).getByText('Second excerpt <img src=x onerror=alert(2)>'),
    ).toBeInTheDocument()
    expect(within(answers[1]).getAllByText('Text excerpt').length).toBeGreaterThan(0)

    // Copy action copies the answer text
    await user.click(within(answers[0]).getByRole('button', { name: /copy answer/i }))
    expect(writeText).toHaveBeenCalledWith(
      'First answer <script>alert(1)</script> [S1].',
    )
    expect(within(answers[0]).getByText('Copied')).toBeInTheDocument()
  })

  it('renders insufficient_evidence cleanly and keeps provider failures separate with question retained', async () => {
    const user = userEvent.setup()
    let attempt = 0

    setupConnectedAppFetch(() => {
      attempt += 1
      if (attempt === 1) {
        return jsonResponse({
          question: 'Unsupported?',
          status: 'insufficient_evidence',
          answer:
            'I could not find sufficient evidence in the uploaded documents to answer this question reliably.',
          citations: [],
        } satisfies ChatAskResponse)
      }
      return jsonResponse({ detail: 'Upstream Gemini failure' }, 502)
    })

    render(<App />)
    const composer = await screen.findByPlaceholderText(
      /ask anything about your documents/i,
    )

    await user.type(composer, 'Unsupported?')
    await user.click(screen.getByRole('button', { name: /send question/i }))

    expect(await screen.findByText('Not enough information')).toBeInTheDocument()
    expect(
      screen.getByText(/could not find sufficient evidence/i),
    ).toBeInTheDocument()

    await user.type(composer, 'Retryable question')
    await user.click(screen.getByRole('button', { name: /send question/i }))

    expect(
      await screen.findByText('Could not complete request'),
    ).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Upstream Gemini failure')
    // Must not show as insufficient evidence and must retain question for retry
    expect(screen.getAllByText('Not enough information')).toHaveLength(1)
    expect(composer).toHaveValue('Retryable question')
  })

  it('prevents stale pending responses from repopulating a cleared New chat thread', async () => {
    const user = userEvent.setup()
    let resolvePending!: (resp: Response) => void

    setupConnectedAppFetch(
      () =>
        new Promise<Response>((resolve) => {
          resolvePending = resolve
        }),
    )

    render(<App />)
    const composer = await screen.findByPlaceholderText(
      /ask anything about your documents/i,
    )

    await user.type(composer, 'Slow question')
    await user.click(screen.getByRole('button', { name: /send question/i }))

    expect(await screen.findByText('Slow question')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /new chat/i }))
    expect(screen.getByText('Curiosity starts here.')).toBeInTheDocument()

    resolvePending(
      jsonResponse({
        question: 'Slow question',
        status: 'answered',
        answer: 'Late stale answer [S1].',
        citations: [],
      }),
    )

    await waitFor(() =>
      expect(screen.queryByText(/Late stale answer/)).not.toBeInTheDocument(),
    )
    expect(screen.getByText('Curiosity starts here.')).toBeInTheDocument()
  })
})
