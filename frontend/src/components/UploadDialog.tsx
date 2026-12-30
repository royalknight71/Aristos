import { useEffect, useId, useRef, useState } from 'react'
import type { DocumentFileType } from '../types/aristos'

interface UploadDialogProps {
  open: boolean
  isUploading: boolean
  uploadError: string | null
  onClose: () => void
  onUploadFile: (file: File) => void
}

const ALLOWED_EXTENSIONS = new Set<DocumentFileType>(['pdf', 'txt', 'md'])
const MAX_UPLOAD_BYTES = 20 * 1024 * 1024

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KiB`
}

function getExtension(filename: string): DocumentFileType | null {
  const dotIndex = filename.lastIndexOf('.')
  if (dotIndex < 0) return null
  const ext = filename.slice(dotIndex + 1).toLowerCase()
  return ALLOWED_EXTENSIONS.has(ext as DocumentFileType)
    ? (ext as DocumentFileType)
    : null
}

export function UploadDialog({
  open,
  isUploading,
  uploadError,
  onClose,
  onUploadFile,
}: UploadDialogProps) {
  const titleId = useId()
  const fileInputId = useId()
  const dialogRef = useRef<HTMLDialogElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const pressedOutsideRef = useRef(false)

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [selectedMeta, setSelectedMeta] = useState<{
    filename: string
    fileType: DocumentFileType
    sizeLabel: string
  } | null>(null)
  const [validationError, setValidationError] = useState<string | null>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return

    if (open && !dialog.open) {
      setSelectedFile(null)
      setSelectedMeta(null)
      setValidationError(null)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
      dialog.showModal()
      fileInputRef.current?.focus()
    } else if (!open && dialog.open) {
      dialog.close()
    }
  }, [open])

  const handleDialogClose = () => {
    const dialog = dialogRef.current
    if (dialog) {
      dialog.returnValue = ''
    }
    if (!isUploading) {
      onClose()
    }
  }

  const isOutsideDialog = (e: React.PointerEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current
    if (!dialog) return false
    const rect = dialog.getBoundingClientRect()
    return (
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom
    )
  }

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) {
      setSelectedFile(null)
      setSelectedMeta(null)
      setValidationError(null)
      return
    }

    const ext = getExtension(file.name)
    if (!ext) {
      setSelectedFile(null)
      setSelectedMeta(null)
      setValidationError(
        'Unsupported file type. Aristos accepts only .pdf, .txt, and .md files.',
      )
      return
    }

    if (file.size === 0) {
      setSelectedFile(null)
      setSelectedMeta(null)
      setValidationError('Selected file is empty.')
      return
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(null)
      setSelectedMeta(null)
      setValidationError('File exceeds the 20 MiB maximum upload limit.')
      return
    }

    setValidationError(null)
    setSelectedFile(file)
    setSelectedMeta({
      filename: file.name,
      fileType: ext,
      sizeLabel: formatSize(file.size),
    })
  }

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault()
    if (isUploading) return
    if (!selectedFile) {
      setValidationError('Choose a .pdf, .txt, or .md document to continue.')
      return
    }
    onUploadFile(selectedFile)
  }

  const combinedError = validationError ?? uploadError

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      className="aristos-modal"
      {...({ closedby: isUploading ? 'none' : 'any' } as Record<string, string>)}
      onCancel={(event) => {
        if (isUploading) {
          event.preventDefault()
        }
      }}
      onClose={handleDialogClose}
      onPointerDown={(e) => {
        if (!isUploading && !('closedBy' in HTMLDialogElement.prototype)) {
          pressedOutsideRef.current = isOutsideDialog(e)
        }
      }}
      onPointerUp={(e) => {
        if (
          !isUploading &&
          !('closedBy' in HTMLDialogElement.prototype) &&
          pressedOutsideRef.current &&
          isOutsideDialog(e)
        ) {
          dialogRef.current?.close()
        }
        pressedOutsideRef.current = false
      }}
    >
      <form onSubmit={handleSubmit} className="flex flex-col">
        <div className="flex items-start justify-between gap-4 border-b border-[#F2F3EB]/10 px-6 py-5">
          <div>
            <h1 id={titleId} className="text-lg font-semibold text-[#F2F3EB]">
              Add a document
            </h1>
            <p className="mt-1 text-xs text-[#96A29A]">
              Upload a PDF, Markdown, or text file to your local workspace.
            </p>
          </div>
          <button
            type="button"
            disabled={isUploading}
            onClick={() => dialogRef.current?.close()}
            aria-label="Close upload dialog"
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

        <div className="space-y-4 px-6 py-5 text-sm">
          <div className="rounded-xl border border-[#F2F3EB]/10 bg-[#171918]/80 p-4">
            <label
              htmlFor={fileInputId}
              className="block text-xs font-medium text-[#F2F3EB]"
            >
              Select file (.pdf, .txt, .md)
            </label>
            <p className="mt-1 text-xs leading-relaxed text-[#96A29A]">
              Up to 20 MiB and 300 PDF pages. Aristos extracts text locally first and
              waits for your explicit permission before anything reaches Gemini.
            </p>
            <input
              ref={fileInputRef}
              id={fileInputId}
              type="file"
              accept=".pdf,.txt,.md"
              disabled={isUploading}
              onChange={handleFileChange}
              className="mt-3 block w-full cursor-pointer rounded-xl border border-[#F2F3EB]/12 bg-[#111312] px-3 py-2.5 text-xs text-[#F2F3EB] file:mr-3 file:cursor-pointer file:rounded-lg file:border-0 file:bg-[#BDE8CF] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-[#111312] disabled:cursor-not-allowed disabled:opacity-60 disabled:file:cursor-not-allowed"
            />
          </div>

          {selectedMeta ? (
            <div className="flex items-center justify-between gap-2 rounded-xl border border-[#BDE8CF]/30 bg-[#BDE8CF]/10 px-3.5 py-2.5 text-xs">
              <span className="min-w-0 truncate font-medium text-[#F2F3EB]">
                {selectedMeta.filename}
              </span>
              <span className="shrink-0 text-[#BDE8CF]">
                {selectedMeta.fileType.toUpperCase()} · {selectedMeta.sizeLabel}
              </span>
            </div>
          ) : null}

          {combinedError ? (
            <p
              role="alert"
              className="rounded-xl border border-[#E4898B]/35 bg-[#E4898B]/10 px-3.5 py-2.5 text-xs text-[#E4898B]"
            >
              {combinedError}
            </p>
          ) : null}

          {isUploading ? (
            <div className="flex items-center gap-2 text-xs text-[#BDE8CF]" aria-live="polite">
              <span
                aria-hidden="true"
                className="size-2 animate-pulse rounded-full bg-[#BDE8CF]"
              />
              <span>Reading and validating your document…</span>
            </div>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2.5 border-t border-[#F2F3EB]/10 px-6 py-4">
          <button
            type="button"
            disabled={isUploading}
            onClick={() => dialogRef.current?.close()}
            className="min-h-9 rounded-xl border border-[#F2F3EB]/12 bg-[#171918] px-4 py-2 text-xs font-medium text-[#F2F3EB] transition-colors hover:bg-[#171918]/75 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={isUploading}
            className="min-h-9 rounded-xl bg-[#BDE8CF] px-4 py-2 text-xs font-semibold text-[#111312] transition-colors hover:bg-[#CEEFE0] disabled:cursor-not-allowed disabled:opacity-45"
          >
            {isUploading ? 'Uploading…' : 'Upload document'}
          </button>
        </div>
      </form>
    </dialog>
  )
}
