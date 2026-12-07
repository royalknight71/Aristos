import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import App from './App'
import { TEST_MOCK_DOCUMENTS } from './data/mockWorkspace'
import type { DocumentItem } from './types/aristos'

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function makeDoc(overrides: Partial<DocumentItem>): DocumentItem {
  return {
    ...TEST_MOCK_DOCUMENTS[0],
    ...overrides,
  }
}

describe('App deletion, state consistency, and service error handling', () => {
  it('disables chat when no eligible documents exist and shows real error state when backend/Qdrant fail', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input)
      if (url === '/api/health') return jsonResponse({ status: 'ok' })
      if (url === '/api/health/qdrant') return jsonResponse({ status: 'unavailable' }, 503)
      if (url === '/api/documents/') return jsonResponse({ documents: [] })
      throw new Error(`Unexpected URL ${url}`)
    })

    render(<App />)

    expect(
      await screen.findByText(/search index unavailable/i),
    ).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /send question/i })).toBeDisabled()
    // Never falls back to synthetic mock documents
    expect(
      screen.queryByText('service-release-readiness-runbook-v2.4.pdf'),
    ).not.toBeInTheDocument()

    vi.restoreAllMocks()

    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new TypeError('Failed to fetch'))
    render(<App />)

    expect(
      await screen.findAllByText(/unable to reach the aristos backend api/i),
    ).not.toHaveLength(0)
  })

  it('prevents deleting processing/embedding docs, cancels without DELETE, handles partial failure retry, and invalidates pending chat', async () => {
    const user = userEvent.setup()

    let currentDocs: DocumentItem[] = [
      makeDoc({
        id: 'doc-ready',
        original_filename: 'ready-guide.pdf',
        status: 'ready',
      }),
      makeDoc({
        id: 'doc-proc',
        original_filename: 'still-processing.pdf',
        status: 'processing',
      }),
      makeDoc({
        id: 'doc-emb',
        original_filename: 'embedding-now.txt',
        file_type: 'txt',
        status: 'embedding',
      }),
    ]

    let deleteAttempts = 0
    let resolveChat!: (resp: Response) => void

    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementation(async (input, init) => {
        const url = String(input)
        const method = init?.method ?? 'GET'
        if (url === '/api/health' || url === '/api/health/qdrant') {
          return jsonResponse({ status: 'ok' })
        }
        if (url === '/api/documents/' && method === 'GET') {
          return jsonResponse({ documents: currentDocs })
        }
        if (url === '/api/chat/ask' && method === 'POST') {
          return new Promise<Response>((resolve) => {
            resolveChat = resolve
          })
        }
        if (url === '/api/documents/doc-ready' && method === 'DELETE') {
          deleteAttempts += 1
          if (deleteAttempts === 1) {
            currentDocs = currentDocs.map((d) =>
              d.id === 'doc-ready'
                ? { ...d, status: 'failed', deletion_pending: true }
                : d,
            )
            return jsonResponse(
              { detail: 'Vector store cleanup failed; retry document deletion' },
              502,
            )
          }
          currentDocs = currentDocs.filter((d) => d.id !== 'doc-ready')
          return jsonResponse({ id: 'doc-ready', deleted: true })
        }
        throw new Error(`Unexpected request: ${method} ${url}`)
      })

    render(<App />)

    await screen.findAllByText('ready-guide.pdf')

    // Processing and embedding docs must not expose delete buttons
    expect(
      screen.queryByRole('button', { name: /remove still-processing\.pdf/i }),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: /remove embedding-now\.txt/i }),
    ).not.toBeInTheDocument()

    // Start a pending chat question
    const composer = screen.getByPlaceholderText(
      /ask anything about your documents/i,
    )
    await user.type(composer, 'Question about ready-guide')
    await user.click(screen.getByRole('button', { name: /send question/i }))
    expect(await screen.findByText('Question about ready-guide')).toBeInTheDocument()

    // Open delete confirmation and cancel -> no DELETE request sent
    const removeButtons = screen.getAllByRole('button', {
      name: /remove ready-guide\.pdf/i,
    })
    await user.click(removeButtons[0])
    const dialog = screen.getByRole('dialog', {
      name: /remove this document from aristos/i,
    })
    await user.click(within(dialog).getByRole('button', { name: /cancel/i }))
    expect(
      fetchSpy.mock.calls.filter(([, i]) => i?.method === 'DELETE'),
    ).toHaveLength(0)

    // Confirm delete -> first attempt fails partially (502), document stays with Retry removal
    await user.click(removeButtons[0])
    const confirmBtn = within(
      screen.getByRole('dialog', { name: /remove this document from aristos/i }),
    ).getByRole('button', { name: /remove document/i })
    await user.click(confirmBtn)

    await waitFor(() =>
      expect(screen.getAllByText('Removal incomplete').length).toBeGreaterThan(0),
    )

    // Pending chat from before deletion must not restore deleted evidence
    resolveChat(
      jsonResponse({
        question: 'Question about ready-guide',
        status: 'answered',
        answer: 'Deleted evidence should not appear.',
        citations: [],
      }),
    )
    await waitFor(() =>
      expect(
        screen.queryByText(/Deleted evidence should not appear/),
      ).not.toBeInTheDocument(),
    )

    // Retry removal succeeds and clears document + chat
    const retryBtns = screen.getAllByRole('button', { name: /retry removal/i })
    await user.click(retryBtns[0])
    await user.click(
      within(
        screen.getByRole('dialog', { name: /finish removing this document/i }),
      ).getByRole('button', { name: /retry removal/i }),
    )

    await waitFor(() =>
      expect(screen.queryByText('ready-guide.pdf')).not.toBeInTheDocument(),
    )
    expect(screen.getByText('Curiosity starts here.')).toBeInTheDocument()
  })

  it('prevents stale document refresh responses from overwriting newer state', async () => {
    const user = userEvent.setup()
    let resolveSlowRefresh!: (resp: Response) => void
    let listCalls = 0

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      if (url === '/api/health' || url === '/api/health/qdrant') {
        return jsonResponse({ status: 'ok' })
      }
      if (url === '/api/documents/' && method === 'POST') {
        return jsonResponse({
          id: 'doc-fresh',
          original_filename: 'fresh-state.md',
          status: 'awaiting_consent',
        })
      }
      if (url === '/api/documents/' && method === 'GET') {
        listCalls += 1
        if (listCalls === 1) {
          return jsonResponse({ documents: [] })
        }
        if (listCalls === 2) {
          return new Promise<Response>((resolve) => {
            resolveSlowRefresh = resolve
          })
        }
        return jsonResponse({
          documents: [
            makeDoc({
              id: 'doc-fresh',
              original_filename: 'fresh-state.md',
              file_type: 'md',
              status: 'awaiting_consent',
            }),
          ],
        })
      }
      throw new Error(`Unexpected URL ${method} ${url}`)
    })

    render(<App />)

    await waitFor(() =>
      expect(
        screen.getAllByRole('button', { name: /add document/i })[0],
      ).toBeEnabled(),
    )

    // Start slow refresh (#2)
    const refreshBtns = screen.getAllByRole('button', {
      name: /refresh connection and document status/i,
    })
    await user.click(refreshBtns[0])

    // Upload triggers a newer refresh (#3) while #2 is still in flight
    await user.click(screen.getAllByRole('button', { name: /add document/i })[0])
    const input = screen.getByLabelText(/select file/i) as HTMLInputElement
    await user.upload(
      input,
      new File(['# Fresh'], 'fresh-state.md', { type: 'text/markdown' }),
    )
    await user.click(screen.getByRole('button', { name: /upload document/i }))

    expect(await screen.findAllByText('fresh-state.md')).not.toHaveLength(0)

    // Close consent dialog opened by upload so we inspect library directly
    await user.click(screen.getByRole('button', { name: /decline/i }))

    // Now resolve the older slow refresh (#2) with stale data; newer state must remain
    resolveSlowRefresh(
      jsonResponse({
        documents: [
          makeDoc({
            id: 'doc-stale',
            original_filename: 'stale-state.md',
            file_type: 'md',
          }),
        ],
      }),
    )

    await waitFor(() =>
      expect(screen.queryByText('stale-state.md')).not.toBeInTheDocument(),
    )
    expect(screen.getAllByText('fresh-state.md').length).toBeGreaterThan(0)
  })

  it('clears previously generated answers and citations on confirmed deletion even when DELETE returns 502', async () => {
    const user = userEvent.setup()
    let currentDocs: DocumentItem[] = [
      makeDoc({
        id: 'doc-1',
        original_filename: 'runbook-v1.pdf',
        status: 'ready',
      }),
    ]

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      if (url === '/api/health' || url === '/api/health/qdrant') {
        return jsonResponse({ status: 'ok' })
      }
      if (url === '/api/documents/' && method === 'GET') {
        return jsonResponse({ documents: currentDocs })
      }
      if (url === '/api/chat/ask' && method === 'POST') {
        return jsonResponse({
          question: 'What is the timeout?',
          status: 'answered',
          answer: 'The documented timeout is 30 seconds [S1].',
          citations: [
            {
              source_id: 'S1',
              document_id: 'doc-1',
              chunk_id: 'doc-1_c0',
              chunk_index: 0,
              original_filename: 'runbook-v1.pdf',
              page_refs: [2],
              excerpt: 'Timeout is 30 seconds.',
            },
          ],
        })
      }
      if (url === '/api/documents/doc-1' && method === 'DELETE') {
        currentDocs = [
          makeDoc({
            id: 'doc-1',
            original_filename: 'runbook-v1.pdf',
            status: 'failed',
            deletion_pending: true,
          }),
        ]
        return jsonResponse(
          { detail: 'Vector store cleanup failed; retry document deletion' },
          502,
        )
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    })

    render(<App />)

    const composer = await screen.findByPlaceholderText(
      /ask anything about your documents/i,
    )
    await user.type(composer, 'What is the timeout?')
    await user.click(screen.getByRole('button', { name: /send question/i }))

    expect(
      await screen.findByText(/The documented timeout is 30 seconds/),
    ).toBeInTheDocument()

    // Type an unsent draft question, then cancel deletion -> answer & draft remain
    await user.type(composer, 'Unsent follow-up')
    const removeButtons = screen.getAllByRole('button', {
      name: /remove runbook-v1\.pdf/i,
    })
    await user.click(removeButtons[0])
    await user.click(
      within(
        screen.getByRole('dialog', { name: /remove this document from aristos/i }),
      ).getByRole('button', { name: /cancel/i }),
    )
    expect(
      screen.getByText(/The documented timeout is 30 seconds/),
    ).toBeInTheDocument()
    expect(composer).toHaveValue('Unsent follow-up')

    // Confirm deletion -> backend returns 502 partial failure, yet old answer & citation are cleared
    await user.click(removeButtons[0])
    await user.click(
      within(
        screen.getByRole('dialog', { name: /remove this document from aristos/i }),
      ).getByRole('button', { name: /remove document/i }),
    )

    await waitFor(() =>
      expect(screen.getAllByText('Removal incomplete').length).toBeGreaterThan(0),
    )
    expect(
      screen.queryByText(/The documented timeout is 30 seconds/),
    ).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /inspect source s1/i })).not.toBeInTheDocument()
    expect(composer).toHaveValue('Unsent follow-up')
  })
})
