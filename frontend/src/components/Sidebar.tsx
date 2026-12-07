import type {
  BackendHealthState,
  DocumentItem,
  QdrantHealthState,
} from '../types/aristos'
import { DocumentCard } from './DocumentCard'
import { StatusIndicator } from './StatusIndicator'

interface SidebarProps {
  documents: DocumentItem[]
  isLoadingDocuments: boolean
  documentsError: string | null
  backendHealth: BackendHealthState
  qdrantHealth: QdrantHealthState
  isGlobalBusy: boolean
  activeConsentDocId: string | null
  activeDeleteDocId: string | null
  onOpenUpload: () => void
  onRefresh: () => void
  onRequestConsent: (document: DocumentItem) => void
  onRetryDocument: (document: DocumentItem) => void
  onRequestDelete: (document: DocumentItem) => void
  onCloseDrawer?: () => void
  isMobileDrawer?: boolean
  closeButtonRef?: React.RefObject<HTMLButtonElement | null>
}

export function Sidebar({
  documents,
  isLoadingDocuments,
  documentsError,
  backendHealth,
  qdrantHealth,
  isGlobalBusy,
  activeConsentDocId,
  activeDeleteDocId,
  onOpenUpload,
  onRefresh,
  onRequestConsent,
  onRetryDocument,
  onRequestDelete,
  onCloseDrawer,
  isMobileDrawer = false,
  closeButtonRef,
}: SidebarProps) {
  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col bg-[#111312] text-[#F2F3EB]">
      {/* Brand header */}
      <div className="flex items-center justify-between gap-3 px-4 pb-3 pt-5">
        <div className="flex min-w-0 items-center gap-3">
          <div className="grid size-9 shrink-0 place-items-center rounded-xl border border-[#BDE8CF]/25 bg-[#212622] text-[#BDE8CF]">
            <svg
              aria-hidden="true"
              viewBox="0 0 24 24"
              className="size-5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M12 4L4.5 19.5h3.1l1.7-3.6h5.4l1.7 3.6h3.1L12 4z"
              />
              <circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none" />
            </svg>
          </div>
          <div className="min-w-0">
            <p className="truncate text-[15px] font-semibold tracking-tight text-[#F2F3EB]">
              Aristos
            </p>
            <p className="truncate text-xs text-[#96A29A]">
              Your knowledge, amplified.
            </p>
          </div>
        </div>

        {isMobileDrawer && onCloseDrawer ? (
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onCloseDrawer}
            aria-label="Close navigation sidebar"
            className="grid size-8 shrink-0 place-items-center rounded-lg border border-[#F2F3EB]/10 bg-[#212622] text-[#96A29A] transition-colors hover:text-[#F2F3EB]"
          >
            <svg
              aria-hidden="true"
              viewBox="0 0 20 20"
              className="size-4"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
            >
              <path strokeLinecap="round" d="M5 5l10 10M15 5L5 15" />
            </svg>
          </button>
        ) : null}
      </div>

      {/* Prominent Add document action */}
      <div className="px-4 pb-4 pt-1">
        <button
          type="button"
          disabled={backendHealth !== 'connected' || isGlobalBusy}
          onClick={onOpenUpload}
          className="inline-flex min-h-10 w-full items-center justify-center gap-2 rounded-xl bg-[#BDE8CF] px-3.5 py-2 text-xs font-semibold text-[#111312] transition-colors hover:bg-[#CEEFE0] disabled:cursor-not-allowed disabled:opacity-45"
        >
          <svg
            aria-hidden="true"
            viewBox="0 0 20 20"
            className="size-4 shrink-0"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.9"
          >
            <path strokeLinecap="round" strokeLinejoin="round" d="M10 4.5v11M4.5 10h11" />
          </svg>
          <span>Add document</span>
        </button>
      </div>

      {/* Document library */}
      <div className="flex min-h-0 flex-1 flex-col border-t border-[#F2F3EB]/8">
        <div className="flex items-center justify-between gap-2 px-4 pb-2 pt-3.5">
          <h2 className="text-xs font-medium text-[#96A29A]">Library</h2>
          <span className="text-xs text-[#96A29A]">
            {documents.length} {documents.length === 1 ? 'file' : 'files'}
          </span>
        </div>

        <div className="aristos-scroll flex-1 space-y-2.5 px-4 pb-4 pt-1">
          {documentsError ? (
            <div
              role="alert"
              className="rounded-xl border border-[#E4898B]/30 bg-[#E4898B]/10 p-3 text-xs text-[#E4898B]"
            >
              <p>{documentsError}</p>
              <button
                type="button"
                onClick={onRefresh}
                className="mt-2 rounded-lg border border-[#E4898B]/35 bg-[#171918] px-2.5 py-1 text-[11px] font-medium text-[#F2F3EB] hover:bg-[#212622]"
              >
                Try again
              </button>
            </div>
          ) : null}

          {isLoadingDocuments && documents.length === 0 ? (
            <div className="space-y-2.5" aria-live="polite">
              <div className="h-16 animate-pulse rounded-xl bg-[#212622]/60" />
              <div className="h-16 animate-pulse rounded-xl bg-[#212622]/40" />
            </div>
          ) : documents.length === 0 && !documentsError ? (
            <div className="rounded-xl border border-dashed border-[#F2F3EB]/12 bg-[#171918]/60 p-4 text-center">
              <p className="text-xs font-medium text-[#F2F3EB]">
                Your library is empty
              </p>
              <p className="mt-1 text-[11px] leading-relaxed text-[#96A29A]">
                Add a PDF, Markdown, or text file to start asking questions.
              </p>
            </div>
          ) : (
            <ul className="space-y-2" aria-label="Uploaded documents">
              {documents.map((doc) => (
                <li key={doc.id}>
                  <DocumentCard
                    document={doc}
                    isBusy={isGlobalBusy}
                    isEmbeddingInFlight={activeConsentDocId === doc.id}
                    isDeletingInFlight={activeDeleteDocId === doc.id}
                    onRequestConsent={onRequestConsent}
                    onRetry={onRetryDocument}
                    onRequestDelete={onRequestDelete}
                  />
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Compact privacy info + consolidated health with collapsible technical details */}
      <div className="space-y-2.5 border-t border-[#F2F3EB]/8 px-4 py-3.5">
        <p className="text-[11px] leading-relaxed text-[#96A29A]">
          Files stay local until you grant permission for Gemini indexing and Q&amp;A.
        </p>

        <StatusIndicator
          backendHealth={backendHealth}
          qdrantHealth={qdrantHealth}
          isRefreshing={isLoadingDocuments}
          onRefresh={onRefresh}
        />
      </div>
    </div>
  )
}
