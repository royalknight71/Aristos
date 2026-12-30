import { useId, useState } from 'react'
import type {
  BackendHealthState,
  DocumentStatus,
  QdrantHealthState,
} from '../types/aristos'

interface DocumentStatusBadgeProps {
  status: DocumentStatus
  needsGenerationConsent?: boolean
  deletionPending?: boolean
}

const FRIENDLY_STATUS_CONFIG: Record<
  DocumentStatus,
  {
    label: string
    dotClass: string
    textClass: string
    animate?: boolean
  }
> = {
  processing: {
    label: 'Reading file',
    dotClass: 'bg-[#BDE8CF]',
    textClass: 'text-[#BDE8CF]',
    animate: true,
  },
  awaiting_consent: {
    label: 'Permission needed',
    dotClass: 'bg-[#E2BE7D]',
    textClass: 'text-[#E2BE7D]',
  },
  embedding: {
    label: 'Preparing your document',
    dotClass: 'bg-[#BDE8CF]',
    textClass: 'text-[#BDE8CF]',
    animate: true,
  },
  ready: {
    label: 'Ready to ask',
    dotClass: 'bg-[#BDE8CF]',
    textClass: 'text-[#96A29A]',
  },
  failed: {
    label: 'Needs attention',
    dotClass: 'bg-[#E4898B]',
    textClass: 'text-[#E4898B]',
  },
}

export function DocumentStatusBadge({
  status,
  needsGenerationConsent = false,
  deletionPending = false,
}: DocumentStatusBadgeProps) {
  if (status === 'failed' && deletionPending) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-[#E4898B]">
        <span aria-hidden="true" className="size-1.5 rounded-full bg-[#E4898B]" />
        <span>Removal incomplete</span>
      </span>
    )
  }

  if (status === 'ready' && needsGenerationConsent) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-[#E2BE7D]">
        <span aria-hidden="true" className="size-1.5 rounded-full bg-[#E2BE7D]" />
        <span>Needs Q&amp;A permission</span>
      </span>
    )
  }

  const config = FRIENDLY_STATUS_CONFIG[status]

  return (
    <span className={`inline-flex items-center gap-1.5 text-xs ${config.textClass}`}>
      <span
        aria-hidden="true"
        className={`size-1.5 shrink-0 rounded-full ${config.dotClass} ${
          config.animate ? 'animate-pulse' : ''
        }`}
      />
      <span>{config.label}</span>
    </span>
  )
}

interface StatusIndicatorProps {
  backendHealth: BackendHealthState
  qdrantHealth: QdrantHealthState
  isRefreshing: boolean
  onRefresh: () => void
}

export function StatusIndicator({
  backendHealth,
  qdrantHealth,
  isRefreshing,
  onRefresh,
}: StatusIndicatorProps) {
  const [detailsOpen, setDetailsOpen] = useState(false)
  const detailsId = useId()

  const summary =
    backendHealth === 'unavailable'
      ? { label: 'Workspace offline', dot: 'bg-[#E4898B]', text: 'text-[#E4898B]' }
      : backendHealth === 'checking' || qdrantHealth === 'checking'
        ? { label: 'Connecting…', dot: 'bg-[#96A29A]', text: 'text-[#96A29A]' }
        : qdrantHealth === 'unavailable'
          ? { label: 'Search index offline', dot: 'bg-[#E2BE7D]', text: 'text-[#E2BE7D]' }
          : { label: 'Connected & ready', dot: 'bg-[#BDE8CF]', text: 'text-[#F2F3EB]' }

  return (
    <div className="rounded-xl border border-[#F2F3EB]/8 bg-[#171918]/75 p-3">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          aria-expanded={detailsOpen}
          aria-controls={detailsId}
          onClick={() => setDetailsOpen((prev) => !prev)}
          className="flex min-w-0 flex-1 items-center gap-2 text-left text-xs font-medium transition-colors hover:text-[#BDE8CF]"
        >
          <span
            aria-hidden="true"
            className={`size-2 shrink-0 rounded-full ${summary.dot}`}
          />
          <span className={`truncate ${summary.text}`}>{summary.label}</span>
          <svg
            aria-hidden="true"
            viewBox="0 0 16 16"
            className={`size-3.5 shrink-0 text-[#96A29A] transition-transform ${
              detailsOpen ? 'rotate-180' : ''
            }`}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
          >
            <path strokeLinecap="round" strokeLinejoin="round" d="M4 6l4 4 4-4" />
          </svg>
        </button>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isRefreshing}
          aria-label="Refresh connection and document status"
          title="Refresh connection and document status"
          className="grid size-7 shrink-0 place-items-center rounded-lg text-[#96A29A] transition-colors hover:bg-[#212622] hover:text-[#F2F3EB] disabled:cursor-not-allowed disabled:opacity-45"
        >
          <svg
            aria-hidden="true"
            viewBox="0 0 16 16"
            className={`size-3.5 ${isRefreshing ? 'animate-spin' : ''}`}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              d="M13.5 8a5.5 5.5 0 11-1.4-3.65M13.5 2.5v2.75h-2.75"
            />
          </svg>
        </button>
      </div>

      {detailsOpen ? (
        <div
          id={detailsId}
          className="mt-2.5 space-y-1.5 border-t border-[#F2F3EB]/8 pt-2.5 text-[11px] text-[#96A29A]"
        >
          <div className="flex items-center justify-between gap-2">
            <span>FastAPI service</span>
            <span className="text-[#F2F3EB]">
              {backendHealth === 'connected'
                ? 'Online'
                : backendHealth === 'checking'
                  ? 'Checking'
                  : 'Unavailable'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Qdrant index</span>
            <span className="text-[#F2F3EB]">
              {qdrantHealth === 'connected'
                ? 'Online'
                : qdrantHealth === 'checking'
                  ? 'Checking'
                  : qdrantHealth === 'unknown'
                    ? 'Unknown'
                    : 'Unavailable'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Embeddings</span>
            <span className="text-[#F2F3EB]">gemini-embedding-2 (1536d)</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Answer model</span>
            <span className="text-[#F2F3EB]">gemini-3.5-flash-lite</span>
          </div>
        </div>
      ) : null}
    </div>
  )
}
