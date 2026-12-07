import type { DocumentFileType, DocumentItem } from '../types/aristos'
import { DocumentStatusBadge } from './StatusIndicator'

interface DocumentCardProps {
  document: DocumentItem
  isBusy: boolean
  isEmbeddingInFlight: boolean
  isDeletingInFlight: boolean
  onRequestConsent: (document: DocumentItem) => void
  onRetry: (document: DocumentItem) => void
  onRequestDelete: (document: DocumentItem) => void
}

function FileTypeIcon({ fileType }: { fileType: DocumentFileType }) {
  const accent =
    fileType === 'pdf'
      ? 'text-[#E2BE7D]'
      : fileType === 'md'
        ? 'text-[#BDE8CF]'
        : 'text-[#96A29A]'

  return (
    <span
      aria-hidden="true"
      className={`grid size-8 shrink-0 place-items-center rounded-lg border border-[#F2F3EB]/8 bg-[#171918] ${accent}`}
    >
      <svg
        viewBox="0 0 20 20"
        className="size-4"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
      >
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M5.5 3.5h6l3.5 3.5v9.5a1 1 0 01-1 1h-8.5a1 1 0 01-1-1v-12a1 1 0 011-1z"
        />
        <path strokeLinecap="round" strokeLinejoin="round" d="M11.5 3.5V7H15" />
      </svg>
    </span>
  )
}

export function DocumentCard({
  document,
  isBusy,
  isEmbeddingInFlight,
  isDeletingInFlight,
  onRequestConsent,
  onRetry,
  onRequestDelete,
}: DocumentCardProps) {
  const needsGenerationConsent =
    !document.deletion_pending && document.requires_generation_consent

  const canDelete =
    !isBusy &&
    document.status !== 'processing' &&
    document.status !== 'embedding'

  const fileTypeLabel =
    document.file_type === 'pdf'
      ? 'PDF'
      : document.file_type === 'md'
        ? 'Markdown'
        : document.file_type === 'txt'
          ? 'Text'
          : 'Document'

  return (
    <article className="group min-w-0 rounded-xl border border-[#F2F3EB]/8 bg-[#212622]/70 p-3 transition-colors hover:border-[#F2F3EB]/15 hover:bg-[#212622]">
      <div className="flex min-w-0 items-start gap-2.5">
        <FileTypeIcon fileType={document.file_type} />

        <div className="min-w-0 flex-1">
          <div className="flex min-w-0 items-start justify-between gap-1.5">
            <h3
              className="min-w-0 flex-1 break-words text-[13px] font-medium leading-snug text-[#F2F3EB]"
              title={document.original_filename}
            >
              {document.original_filename}
            </h3>

            {canDelete ? (
              <button
                type="button"
                onClick={() => onRequestDelete(document)}
                aria-label={`Remove ${document.original_filename}`}
                title={`Remove ${document.original_filename}`}
                className="grid size-6 shrink-0 place-items-center rounded-md text-[#96A29A] opacity-75 transition-colors hover:bg-[#171918] hover:text-[#E4898B] hover:opacity-100 focus-visible:opacity-100"
              >
                <svg
                  aria-hidden="true"
                  viewBox="0 0 16 16"
                  className="size-3.5"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.5"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M3 4.5h10M6.2 4.5V3.3a.8.8 0 01.8-.8h2a.8.8 0 01.8.8v1.2m-5.3 0l.4 7.7a1 1 0 001 .9h4.2a1 1 0 001-.9l.4-7.7"
                  />
                </svg>
              </button>
            ) : null}
          </div>

          <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs">
            <span className="text-[11px] text-[#96A29A]">{fileTypeLabel}</span>
            <span aria-hidden="true" className="text-[#96A29A]/50">
              ·
            </span>
            {isEmbeddingInFlight ? (
              <DocumentStatusBadge status="embedding" />
            ) : isDeletingInFlight ? (
              <span className="text-xs text-[#E4898B]">Removing…</span>
            ) : (
              <DocumentStatusBadge
                status={document.status}
                needsGenerationConsent={needsGenerationConsent}
                deletionPending={document.deletion_pending}
              />
            )}
          </div>
        </div>
      </div>

      {document.status === 'awaiting_consent' && !isEmbeddingInFlight ? (
        <div className="mt-2.5 pt-1">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onRequestConsent(document)}
            className="inline-flex min-h-8 w-full items-center justify-center rounded-lg bg-[#BDE8CF] px-3 py-1.5 text-xs font-semibold text-[#111312] transition-colors hover:bg-[#CEEFE0] disabled:cursor-not-allowed disabled:opacity-45"
          >
            Review permission
          </button>
        </div>
      ) : null}

      {needsGenerationConsent && !isEmbeddingInFlight ? (
        <div className="mt-2.5 pt-1">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onRequestConsent(document)}
            className="inline-flex min-h-8 w-full items-center justify-center rounded-lg border border-[#E2BE7D]/40 bg-[#E2BE7D]/12 px-3 py-1.5 text-xs font-medium text-[#E2BE7D] transition-colors hover:bg-[#E2BE7D]/20 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Allow Q&amp;A permission
          </button>
        </div>
      ) : null}

      {document.status === 'failed' &&
      document.deletion_pending &&
      !isDeletingInFlight ? (
        <div className="mt-2.5 pt-1">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onRequestDelete(document)}
            className="inline-flex min-h-8 w-full items-center justify-center rounded-lg border border-[#E4898B]/40 bg-[#E4898B]/12 px-3 py-1.5 text-xs font-medium text-[#E4898B] transition-colors hover:bg-[#E4898B]/20 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Retry removal
          </button>
        </div>
      ) : null}

      {document.status === 'failed' &&
      !document.deletion_pending &&
      !isEmbeddingInFlight ? (
        <div className="mt-2.5 pt-1">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onRetry(document)}
            className="inline-flex min-h-8 w-full items-center justify-center rounded-lg border border-[#F2F3EB]/14 bg-[#171918]/70 px-3 py-1.5 text-xs font-medium text-[#F2F3EB] transition-colors hover:border-[#BDE8CF]/45 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Retry preparation
          </button>
        </div>
      ) : null}
    </article>
  )
}
