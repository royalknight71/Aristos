import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import App from '../App'
import type { DocumentItem } from '../types/aristos'
import { ConsentDialog } from './ConsentDialog'
import { StatusIndicator } from './StatusIndicator'
import { UploadDialog } from './UploadDialog'

function makeDocument(overrides: Partial<DocumentItem> = {}): DocumentItem {
  return {
    id: 'doc-1',
    original_filename: 'architecture-notes.md',
    file_type: 'md',
    status: 'awaiting_consent',
    created_at: '2026-12-07T00:00:00',
    consent_granted_at: null,
    consent_scope: null,
    requires_generation_consent: false,
    chunk_count: 0,
    deletion_pending: false,
    ...overrides,
  }
}

describe('UploadDialog and ConsentDialog', () => {
  it.each([
    ['runbook.pdf', 'application/pdf'],
    ['notes.txt', 'text/plain'],
    ['adr.md', 'text/markdown'],
  ])('accepts valid %s files and forwards File to onUploadFile', async (name, mime) => {
    const user = userEvent.setup()
    const onUploadFile = vi.fn()

    render(
      <UploadDialog
        open
        isUploading={false}
        uploadError={null}
        onClose={vi.fn()}
        onUploadFile={onUploadFile}
      />,
    )

    const input = screen.getByLabelText(/select file/i) as HTMLInputElement
    const file = new File(['sample content'], name, { type: mime })
    await user.upload(input, file)
    await user.click(screen.getByRole('button', { name: /upload document/i }))

    expect(onUploadFile).toHaveBeenCalledTimes(1)
    expect(onUploadFile).toHaveBeenCalledWith(file)
  })

  it('rejects unsupported extensions and files larger than 20 MiB', async () => {
    const user = userEvent.setup()
    const onUploadFile = vi.fn()

    render(
      <UploadDialog
        open
        isUploading={false}
        uploadError={null}
        onClose={vi.fn()}
        onUploadFile={onUploadFile}
      />,
    )

    const input = screen.getByLabelText(/select file/i) as HTMLInputElement

    const badExt = new File(['binary'], 'malware.exe', {
      type: 'application/octet-stream',
    })
    // Use fireEvent.change so accept attribute does not filter out invalid file in testing-library
    fireEvent.change(input, { target: { files: [badExt] } })
    expect(screen.getByRole('alert')).toHaveTextContent(/unsupported file type/i)
    await user.click(screen.getByRole('button', { name: /upload document/i }))
    expect(onUploadFile).not.toHaveBeenCalled()

    const oversized = new File(['x'], 'huge.pdf', { type: 'application/pdf' })
    Object.defineProperty(oversized, 'size', { value: 20 * 1024 * 1024 + 1 })
    fireEvent.change(input, { target: { files: [oversized] } })
    expect(screen.getByRole('alert')).toHaveTextContent(/20 mib maximum/i)
    expect(onUploadFile).not.toHaveBeenCalled()
  })

  it('displays all Gemini privacy disclosures, starts unchecked, and requires explicit approval', async () => {
    const user = userEvent.setup()
    const onApprove = vi.fn()
    const onDecline = vi.fn()
    const doc = makeDocument()

    render(
      <ConsentDialog
        document={doc}
        isSubmitting={false}
        consentError={null}
        onClose={vi.fn()}
        onApprove={onApprove}
        onDecline={onDecline}
      />,
    )

    expect(screen.getByText(/chunks will be sent to google gemini for embeddings/i)).toBeInTheDocument()
    expect(screen.getByText(/excerpts may be sent to google gemini/i)).toBeInTheDocument()
    expect(screen.getByText(/questions you ask are processed by gemini/i)).toBeInTheDocument()
    expect(screen.getByText(/free-tier inputs may be used by google to improve products/i)).toBeInTheDocument()
    expect(screen.getByText(/sensitive, confidential, personal, or proprietary documents/i)).toBeInTheDocument()

    const checkbox = screen.getByRole('checkbox')
    const approveBtn = screen.getByRole('button', { name: /approve & prepare/i })
    expect(checkbox).not.toBeChecked()
    expect(approveBtn).toBeDisabled()

    await user.click(screen.getByRole('button', { name: /decline/i }))
    expect(onDecline).toHaveBeenCalledWith(doc)
    expect(onApprove).not.toHaveBeenCalled()

    await user.click(checkbox)
    expect(approveBtn).toBeEnabled()
    await user.click(approveBtn)
    expect(onApprove).toHaveBeenCalledTimes(1)
    expect(onApprove).toHaveBeenCalledWith(doc)
  })

  it('supports historical generation consent upgrade, prevents duplicate submit, and shows failure feedback', () => {
    const legacyDoc = makeDocument({
      id: 'doc-legacy',
      status: 'ready',
      requires_generation_consent: true,
    })

    const { rerender } = render(
      <ConsentDialog
        document={legacyDoc}
        isSubmitting={false}
        consentError={null}
        onClose={vi.fn()}
        onApprove={vi.fn()}
        onDecline={vi.fn()}
      />,
    )

    expect(
      screen.getByRole('button', { name: /allow q&a use/i }),
    ).toBeInTheDocument()

    rerender(
      <ConsentDialog
        document={legacyDoc}
        isSubmitting
        consentError="Gemini API rate limit reached."
        onClose={vi.fn()}
        onApprove={vi.fn()}
        onDecline={vi.fn()}
      />,
    )

    expect(screen.getByRole('button', { name: /saving/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /decline/i })).toBeDisabled()
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Gemini API rate limit reached.',
    )
  })

  it('uploads via POST /documents/ without automatically granting consent', async () => {
    const user = userEvent.setup()
    let docsState: DocumentItem[] = []

    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementation(async (input, init) => {
        const url = String(input)
        const method = init?.method ?? 'GET'
        if (url === '/api/health' || url === '/api/health/qdrant') {
          return new Response(JSON.stringify({ status: 'ok' }), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          })
        }
        if (url === '/api/documents/' && method === 'GET') {
          return new Response(JSON.stringify({ documents: docsState }), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          })
        }
        if (url === '/api/documents/' && method === 'POST') {
          docsState = [
            makeDocument({
              id: 'doc-new',
              original_filename: 'design.md',
              status: 'awaiting_consent',
            }),
          ]
          return new Response(
            JSON.stringify({
              id: 'doc-new',
              original_filename: 'design.md',
              status: 'awaiting_consent',
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          )
        }
        throw new Error(`Unexpected call: ${method} ${url}`)
      })

    render(<App />)

    await waitFor(() =>
      expect(screen.getAllByRole('button', { name: /add document/i })[0]).toBeEnabled(),
    )

    await user.click(screen.getAllByRole('button', { name: /add document/i })[0])
    const input = screen.getByLabelText(/select file/i) as HTMLInputElement
    const file = new File(['# Design'], 'design.md', { type: 'text/markdown' })
    await user.upload(input, file)
    await user.click(screen.getByRole('button', { name: /upload document/i }))

    await waitFor(() =>
      expect(
        screen.getByRole('heading', {
          name: /allow gemini to index and answer from this file/i,
        }),
      ).toBeInTheDocument(),
    )

    // Verify consent checkbox is unchecked and /consent was never called
    expect(screen.getByRole('checkbox')).not.toBeChecked()
    expect(
      fetchSpy.mock.calls.some(([url]) => String(url).includes('/consent')),
    ).toBe(false)
  })

  it('enforces pointer and not-allowed cursor classes consistently across interactive and loading states', () => {
    const doc = makeDocument()
    const { rerender } = render(
      <ConsentDialog
        document={doc}
        isSubmitting={false}
        consentError={null}
        onClose={vi.fn()}
        onApprove={vi.fn()}
        onDecline={vi.fn()}
      />,
    )

    const checkbox = screen.getByRole('checkbox')
    const consentLabel = checkbox.closest('label')
    expect(consentLabel).toHaveClass('cursor-pointer')
    expect(consentLabel).not.toHaveClass('cursor-not-allowed')
    expect(checkbox).toHaveClass('cursor-pointer', 'disabled:cursor-not-allowed')

    rerender(
      <ConsentDialog
        document={doc}
        isSubmitting
        consentError={null}
        onClose={vi.fn()}
        onApprove={vi.fn()}
        onDecline={vi.fn()}
      />,
    )
    expect(checkbox.closest('label')).toHaveClass('cursor-not-allowed')
    expect(screen.getByRole('button', { name: /close consent dialog/i })).toBeDisabled()

    render(
      <UploadDialog
        open
        isUploading
        uploadError={null}
        onClose={vi.fn()}
        onUploadFile={vi.fn()}
      />,
    )
    const fileInput = screen.getByLabelText(/select file/i)
    expect(fileInput).toBeDisabled()
    expect(fileInput).toHaveClass(
      'cursor-pointer',
      'file:cursor-pointer',
      'disabled:cursor-not-allowed',
      'disabled:file:cursor-not-allowed',
    )

    render(
      <StatusIndicator
        backendHealth="connected"
        qdrantHealth="connected"
        isRefreshing
        onRefresh={vi.fn()}
      />,
    )
    const refreshBtn = screen.getByRole('button', {
      name: /refresh connection and document status/i,
    })
    expect(refreshBtn).toBeDisabled()
    expect(refreshBtn).toHaveClass('disabled:cursor-not-allowed')
  })
})
