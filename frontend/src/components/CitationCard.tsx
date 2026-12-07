import { useId } from 'react'
import type { Citation } from '../types/aristos'

interface CitationCardProps {
  citation: Citation
  expanded: boolean
  highlighted: boolean
  onToggleExpand: () => void
  cardRef?: (element: HTMLElement | null) => void
}

function formatPageInfo(pageRefs: number[]): string {
  if (pageRefs.length === 0) {
    return 'Text excerpt'
  }
  if (pageRefs.length === 1) {
    return `Page ${pageRefs[0]}`
  }
  return `Pages ${pageRefs.join(', ')}`
}

export function CitationCard({
  citation,
  expanded,
  highlighted,
  onToggleExpand,
  cardRef,
}: CitationCardProps) {
  const excerptRegionId = useId()

  return (
    <article
      ref={cardRef}
      tabIndex={-1}
      className={`min-w-0 rounded-xl border transition-colors ${
        highlighted
          ? 'border-[#BDE8CF]/70 bg-[#212622] ring-1 ring-[#BDE8CF]/35'
          : 'border-[#F2F3EB]/10 bg-[#212622]/55 hover:border-[#F2F3EB]/18'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5">
        <div className="flex min-w-0 flex-1 items-center gap-2.5">
          <span className="inline-flex shrink-0 items-center rounded-md bg-[#BDE8CF]/15 px-1.5 py-0.5 text-[11px] font-semibold text-[#BDE8CF]">
            {citation.source_id}
          </span>
          <span
            className="min-w-0 truncate text-xs font-medium text-[#F2F3EB]"
            title={citation.original_filename}
          >
            {citation.original_filename}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-2.5">
          <span className="text-[11px] text-[#96A29A]">
            {formatPageInfo(citation.page_refs)}
          </span>
          <button
            type="button"
            aria-expanded={expanded}
            aria-controls={excerptRegionId}
            onClick={onToggleExpand}
            className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-[#F2F3EB]/10 bg-[#171918]/75 px-2.5 py-1 text-[11px] font-medium text-[#F2F3EB] transition-colors hover:border-[#BDE8CF]/40"
          >
            <span>{expanded ? 'Hide excerpt' : 'View excerpt'}</span>
            <svg
              aria-hidden="true"
              viewBox="0 0 16 16"
              className={`size-3 transition-transform ${expanded ? 'rotate-180' : ''}`}
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
            >
              <path strokeLinecap="round" strokeLinejoin="round" d="M4 6l4 4 4-4" />
            </svg>
          </button>
        </div>
      </div>

      {expanded ? (
        <div
          id={excerptRegionId}
          className="border-t border-[#F2F3EB]/8 bg-[#171918]/65 px-3.5 py-3"
        >
          <p className="whitespace-pre-wrap break-words text-[13px] leading-relaxed text-[#F2F3EB]/90">
            {citation.excerpt}
          </p>
          <p className="mt-2 text-[11px] text-[#96A29A]">
            Passage #{citation.chunk_index + 1} · {formatPageInfo(citation.page_refs)}
          </p>
        </div>
      ) : null}
    </article>
  )
}
