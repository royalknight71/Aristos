import { useEffect, useId, useRef, useState } from 'react'
import type { DocumentItem } from '../types/aristos'

interface ConsentDialogProps {
  document: DocumentItem | null
  isSubmitting: boolean
  consentError: string | null
  onClose: () => void
  onApprove: (document: DocumentItem) => void
  onDecline: (document: DocumentItem) => void
}

export function ConsentDialog({
  document,
  isSubmitting,
  consentError,
  onClose,
  onApprove,
  onDecline,
}: ConsentDialogProps) {
  const titleId = useId()
  const checkboxId = useId()
  const dialogRef = useRef<HTMLDialogElement>(null)
  const checkboxRef = useRef<HTMLInputElement>(null)
  const [acknowledged, setAcknowledged] = useState(false)

  const isLegacyUpgrade =
    document?.status === 'ready' && document.requires_generation_consent

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return

    if (document && !dialog.open) {
      // Never preselect consent checkbox
      setAcknowledged(false)
      dialog.showModal()
      checkboxRef.current?.focus()
    } else if (!document && dialog.open) {
      dialog.close()
    }
  }, [document])

  const handleDialogClose = () => {
    const dialog = dialogRef.current
    if (dialog) {
      dialog.returnValue = ''
    }
    setAcknowledged(false)
    if (!isSubmitting) {
      onClose()
    }
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      className="aristos-modal"
      {...({ closedby: isSubmitting ? 'none' : 'closerequest' } as Record<string, string>)}
      onCancel={(event) => {
        if (isSubmitting) {
          event.preventDefault()
        }
      }}
      onClose={handleDialogClose}
    >
      {document ? (
        <div className="flex flex-col">
          <div className="flex items-start justify-between gap-4 border-b border-[#F2F3EB]/10 px-6 py-5">
            <div className="min-w-0">
              <p className="text-xs font-medium text-[#E2BE7D]">
                {isLegacyUpgrade
                  ? 'Additional Q&A permission'
                  : 'Privacy & AI permission'}
              </p>
              <h1 id={titleId} className="mt-1 text-lg font-semibold text-[#F2F3EB]">
                {isLegacyUpgrade
                  ? 'Allow Gemini answers from this document?'
                  : 'Allow Gemini to index and answer from this file?'}
              </h1>
            </div>
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => dialogRef.current?.close()}
              aria-label="Close consent dialog"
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

          <div className="aristos-scroll max-h-[65dvh] space-y-4 px-6 py-5 text-xs leading-relaxed">
            <div className="rounded-xl border border-[#F2F3EB]/10 bg-[#171918]/80 px-3.5 py-3">
              <p className="text-[11px] text-[#96A29A]">Document</p>
              <p className="mt-0.5 break-words text-[13px] font-medium text-[#F2F3EB]">
                {document.original_filename}
              </p>
            </div>

            {isLegacyUpgrade ? (
              <p className="rounded-xl border border-[#E2BE7D]/30 bg-[#E2BE7D]/10 px-3.5 py-3 text-[#E2BE7D]">
                This document already has embedding permission. Granting answer
                generation permission lets Aristos include its retrieved excerpts in
                grounded answers without re-indexing.
              </p>
            ) : null}

            <div className="space-y-2.5 rounded-xl border border-[#F2F3EB]/10 bg-[#171918]/65 p-4">
              <h2 className="text-xs font-semibold text-[#F2F3EB]">
                How Google Gemini processes your data
              </h2>
              <ul className="list-disc space-y-2 pl-4 text-xs text-[#96A29A]">
                <li>
                  <span className="text-[#F2F3EB]">Document indexing:</span>{' '}
                  Extracted document chunks will be sent to Google Gemini for
                  embeddings.
                </li>
                <li>
                  <span className="text-[#F2F3EB]">Answer generation:</span>{' '}
                  Selected excerpts may be sent to Google Gemini to write grounded
                  answers.
                </li>
                <li>
                  <span className="text-[#F2F3EB]">Questions:</span> Questions you
                  ask are processed by Gemini during search and answer generation.
                </li>
                <li>
                  <span className="text-[#F2F3EB]">Free-tier notice:</span>{' '}
                  Free-tier inputs may be used by Google to improve products.
                </li>
              </ul>
            </div>

            <div
              role="note"
              className="rounded-xl border border-[#E4898B]/30 bg-[#E4898B]/10 px-3.5 py-3 text-[#E4898B]"
            >
              <strong className="font-semibold text-[#F2F3EB]">
                Please avoid sensitive content:
              </strong>{' '}
              Sensitive, confidential, personal, or proprietary documents should not
              be used in this demo.
            </div>

            <label
              htmlFor={checkboxId}
              className={`flex items-start gap-3 rounded-xl border border-[#F2F3EB]/12 bg-[#171918]/80 p-3.5 text-xs text-[#F2F3EB] transition-colors ${
                isSubmitting
                  ? 'cursor-not-allowed'
                  : 'cursor-pointer hover:border-[#BDE8CF]/35'
              }`}
            >
              <input
                ref={checkboxRef}
                id={checkboxId}
                type="checkbox"
                checked={acknowledged}
                disabled={isSubmitting}
                onChange={(event) => setAcknowledged(event.target.checked)}
                className="mt-0.5 size-4 shrink-0 cursor-pointer accent-[#BDE8CF] disabled:cursor-not-allowed"
              />
              <span>
                I understand these Gemini free-tier terms and confirm this document
                contains no sensitive, confidential, personal, or proprietary data.
              </span>
            </label>

            {consentError ? (
              <p
                role="alert"
                className="rounded-xl border border-[#E4898B]/35 bg-[#E4898B]/10 px-3.5 py-2.5 text-xs text-[#E4898B]"
              >
                {consentError}
              </p>
            ) : null}

            {isSubmitting ? (
              <div className="flex items-center gap-2 text-xs text-[#BDE8CF]" aria-live="polite">
                <span
                  aria-hidden="true"
                  className="size-2 animate-pulse rounded-full bg-[#BDE8CF]"
                />
                <span>
                  {isLegacyUpgrade
                    ? 'Saving Q&A permission…'
                    : 'Preparing your document with Gemini embeddings… This can take up to 2 minutes.'}
                </span>
              </div>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2.5 border-t border-[#F2F3EB]/10 px-6 py-4">
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => onDecline(document)}
              className="min-h-9 rounded-xl border border-[#F2F3EB]/12 bg-[#171918] px-4 py-2 text-xs font-medium text-[#F2F3EB] transition-colors hover:bg-[#171918]/75 disabled:cursor-not-allowed disabled:opacity-45"
            >
              Decline
            </button>
            <button
              type="button"
              disabled={!acknowledged || isSubmitting}
              onClick={() => onApprove(document)}
              className="min-h-9 rounded-xl bg-[#BDE8CF] px-4 py-2 text-xs font-semibold text-[#111312] transition-colors hover:bg-[#CEEFE0] disabled:cursor-not-allowed disabled:opacity-45"
            >
              {isSubmitting
                ? isLegacyUpgrade
                  ? 'Saving…'
                  : 'Preparing…'
                : isLegacyUpgrade
                  ? 'Allow Q&A use'
                  : 'Approve & prepare'}
            </button>
          </div>
        </div>
      ) : null}
    </dialog>
  )
}
