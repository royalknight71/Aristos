import { useEffect, useId, useRef } from 'react'
import type { DocumentItem } from '../types/aristos'

interface DeleteConfirmDialogProps {
  document: DocumentItem | null
  isDeleting: boolean
  errorMessage: string | null
  onClose: () => void
  onConfirmDelete: (document: DocumentItem) => void
}

export function DeleteConfirmDialog({
  document,
  isDeleting,
  errorMessage,
  onClose,
  onConfirmDelete,
}: DeleteConfirmDialogProps) {
  const titleId = useId()
  const dialogRef = useRef<HTMLDialogElement>(null)
  const cancelBtnRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return

    if (document && !dialog.open) {
      dialog.showModal()
      cancelBtnRef.current?.focus()
    } else if (!document && dialog.open) {
      dialog.close()
    }
  }, [document])

  const handleDialogClose = () => {
    const dialog = dialogRef.current
    if (dialog) {
      dialog.returnValue = ''
    }
    if (!isDeleting) {
      onClose()
    }
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      className="aristos-modal"
      {...({ closedby: isDeleting ? 'none' : 'closerequest' } as Record<string, string>)}
      onCancel={(event) => {
        if (isDeleting) {
          event.preventDefault()
        }
      }}
      onClose={handleDialogClose}
    >
      {document ? (
        <div className="flex flex-col">
          <div className="flex items-start justify-between gap-4 border-b border-[#F2F3EB]/10 px-6 py-5">
            <div className="min-w-0">
              <p className="text-xs font-medium text-[#E4898B]">
                {document.deletion_pending ? 'Retry removal' : 'Remove document'}
              </p>
              <h1 id={titleId} className="mt-1 text-lg font-semibold text-[#F2F3EB]">
                {document.deletion_pending
                  ? 'Finish removing this document?'
                  : 'Remove this document from Aristos?'}
              </h1>
            </div>
            <button
              type="button"
              disabled={isDeleting}
              onClick={() => dialogRef.current?.close()}
              aria-label="Close delete confirmation dialog"
              className="grid size-8 shrink-0 place-items-center rounded-lg border border-[#F2F3EB]/10 bg-[#171918] text-[#96A29A] transition-colors hover:text-[#F2F3EB] disabled:cursor-not-allowed disabled:opacity-45"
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
          </div>

          <div className="space-y-3.5 px-6 py-5 text-xs leading-relaxed">
            <div className="rounded-xl border border-[#F2F3EB]/10 bg-[#171918]/80 px-3.5 py-3">
              <p className="text-[11px] text-[#96A29A]">Selected file</p>
              <p className="mt-0.5 break-words text-[13px] font-medium text-[#F2F3EB]">
                {document.original_filename}
              </p>
            </div>

            <p className="text-[#96A29A]">
              Removing this file permanently deletes the stored document and its
              search index data. Your current chat will be cleared so answers no
              longer reference removed material.
            </p>

            {errorMessage ? (
              <p
                role="alert"
                className="rounded-xl border border-[#E4898B]/35 bg-[#E4898B]/10 px-3.5 py-2.5 text-[#E4898B]"
              >
                {errorMessage}
              </p>
            ) : null}

            {isDeleting ? (
              <div className="flex items-center gap-2 text-[#E4898B]" aria-live="polite">
                <span
                  aria-hidden="true"
                  className="size-2 animate-pulse rounded-full bg-[#E4898B]"
                />
                <span>Removing file and search index entries…</span>
              </div>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2.5 border-t border-[#F2F3EB]/10 px-6 py-4">
            <button
              ref={cancelBtnRef}
              type="button"
              disabled={isDeleting}
              onClick={() => dialogRef.current?.close()}
              className="min-h-9 rounded-xl border border-[#F2F3EB]/12 bg-[#171918] px-4 py-2 text-xs font-medium text-[#F2F3EB] transition-colors hover:bg-[#171918]/75 disabled:cursor-not-allowed disabled:opacity-45"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={isDeleting}
              onClick={() => onConfirmDelete(document)}
              className="min-h-9 rounded-xl border border-[#E4898B]/45 bg-[#E4898B]/18 px-4 py-2 text-xs font-semibold text-[#F2F3EB] transition-colors hover:bg-[#E4898B]/28 disabled:cursor-not-allowed disabled:opacity-45"
            >
              {isDeleting
                ? 'Removing…'
                : document.deletion_pending
                  ? 'Retry removal'
                  : 'Remove document'}
            </button>
          </div>
        </div>
      ) : null}
    </dialog>
  )
}
