import { Fragment, useEffect, useRef, useState } from 'react'
import type { ChatMessageItem, Citation } from '../types/aristos'
import { CitationCard } from './CitationCard'

interface ChatMessageProps {
  message: ChatMessageItem
}

/**
 * Safely splits answer text around `[S1]` or `[S1, S2]` markers into plain
 * text segments and interactive citation buttons without injecting HTML.
 */
function renderAnswerWithInlineCitations(
  text: string,
  citations: Citation[],
  onActivateCitation: (sourceId: string) => void,
) {
  const validIds = new Set(citations.map((item) => item.source_id))
  const tokenPattern = /(\[S\d+(?:\s*,\s*S\d+)*\])/g
  const parts = text.split(tokenPattern)

  return parts.map((part, index) => {
    if (!part.startsWith('[') || !part.endsWith(']')) {
      return <Fragment key={`text-${index}`}>{part}</Fragment>
    }

    const inner = part.slice(1, -1)
    const ids = inner
      .split(',')
      .map((s) => s.trim())
      .filter((s) => validIds.has(s))

    if (ids.length === 0) {
      return <Fragment key={`raw-${index}`}>{part}</Fragment>
    }

    return (
      <span
        key={`cite-group-${index}`}
        className="mx-0.5 inline-flex flex-wrap gap-1 align-baseline"
      >
        {ids.map((sourceId) => (
          <button
            key={`${index}-${sourceId}`}
            type="button"
            onClick={() => onActivateCitation(sourceId)}
            aria-label={`Inspect source ${sourceId}`}
            className="inline-flex items-center rounded-md bg-[#BDE8CF]/16 px-1.5 py-0.5 text-[11px] font-semibold leading-none text-[#BDE8CF] transition-colors hover:bg-[#BDE8CF]/30"
          >
            {sourceId}
          </button>
        ))}
      </span>
    )
  })
}

export function ChatMessage({ message }: ChatMessageProps) {
  const [expandedSourceIds, setExpandedSourceIds] = useState<Record<string, boolean>>({})
  const [highlightedSourceId, setHighlightedSourceId] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)
  const cardRefs = useRef<Record<string, HTMLElement | null>>({})
  const highlightTimerRef = useRef<number | null>(null)
  const copyTimerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (highlightTimerRef.current !== null) {
        window.clearTimeout(highlightTimerRef.current)
      }
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current)
      }
    }
  }, [])

  const handleActivateCitation = (sourceId: string) => {
    setExpandedSourceIds((prev) => ({ ...prev, [sourceId]: true }))
    setHighlightedSourceId(sourceId)

    const targetCard = cardRefs.current[sourceId]
    if (targetCard) {
      targetCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
      targetCard.focus({ preventScroll: true })
    }

    if (highlightTimerRef.current !== null) {
      window.clearTimeout(highlightTimerRef.current)
    }
    highlightTimerRef.current = window.setTimeout(() => {
      setHighlightedSourceId(null)
    }, 1800)
  }

  const toggleCitationExpanded = (sourceId: string) => {
    setExpandedSourceIds((prev) => ({
      ...prev,
      [sourceId]: !prev[sourceId],
    }))
  }

  const handleCopyAnswer = async () => {
    if (!message.content || !navigator.clipboard) return
    try {
      await navigator.clipboard.writeText(message.content)
      setCopied(true)
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current)
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopied(false)
      }, 1800)
    } catch {
      // Clipboard write unavailable or denied; fail quietly without breaking UI
    }
  }

  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-xl rounded-2xl border border-[#F2F3EB]/8 bg-[#212622] px-4 py-3 text-[15px] text-[#F2F3EB]">
          <p className="whitespace-pre-wrap break-words leading-relaxed">
            {message.content}
          </p>
        </div>
      </div>
    )
  }

  const citations = message.citations ?? []
  const isInsufficient = message.status === 'insufficient_evidence'
  const hasError = Boolean(message.errorMessage)

  return (
    <article className="min-w-0 py-1">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <span
            aria-hidden="true"
            className="grid size-7 place-items-center rounded-lg border border-[#BDE8CF]/25 bg-[#212622] text-[#BDE8CF]"
          >
            <svg
              viewBox="0 0 24 24"
              className="size-4"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M12 4L4.5 19.5h3.1l1.7-3.6h5.4l1.7 3.6h3.1L12 4z"
              />
            </svg>
          </span>
          <span className="text-sm font-medium text-[#F2F3EB]">Aristos</span>

          {!message.isLoading && isInsufficient ? (
            <span className="rounded-full bg-[#E2BE7D]/14 px-2.5 py-0.5 text-[11px] font-medium text-[#E2BE7D]">
              Not enough information
            </span>
          ) : null}

          {!message.isLoading && hasError ? (
            <span className="rounded-full bg-[#E4898B]/14 px-2.5 py-0.5 text-[11px] font-medium text-[#E4898B]">
              Could not complete request
            </span>
          ) : null}
        </div>

        {!message.isLoading && !hasError && message.content ? (
          <button
            type="button"
            onClick={() => void handleCopyAnswer()}
            aria-label={copied ? 'Answer copied' : 'Copy answer'}
            className="inline-flex min-h-7 items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs text-[#96A29A] transition-colors hover:bg-[#212622] hover:text-[#F2F3EB]"
          >
            {copied ? (
              <>
                <svg
                  aria-hidden="true"
                  viewBox="0 0 16 16"
                  className="size-3.5 text-[#BDE8CF]"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                >
                  <path strokeLinecap="round" strokeLinejoin="round" d="M3.5 8.5l3 3 6-6" />
                </svg>
                <span className="text-[#BDE8CF]">Copied</span>
              </>
            ) : (
              <>
                <svg
                  aria-hidden="true"
                  viewBox="0 0 16 16"
                  className="size-3.5"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.5"
                >
                  <rect x="5.5" y="5.5" width="8" height="8" rx="1.5" />
                  <path
                    strokeLinecap="round"
                    d="M10.5 3.5h-6a1 1 0 00-1 1v6"
                  />
                </svg>
                <span>Copy</span>
              </>
            )}
          </button>
        ) : null}
      </div>

      <div className="mt-3 pl-0 sm:pl-9">
        {message.isLoading ? (
          <div className="space-y-2.5" aria-live="polite">
            <div className="flex items-center gap-2 text-xs text-[#96A29A]">
              <span
                aria-hidden="true"
                className="size-2 animate-pulse rounded-full bg-[#BDE8CF]"
              />
              <span>Reading your documents and preparing a grounded answer…</span>
            </div>
            <div className="h-3.5 w-11/12 animate-pulse rounded-lg bg-[#212622]" />
            <div className="h-3.5 w-3/4 animate-pulse rounded-lg bg-[#212622]" />
          </div>
        ) : hasError ? (
          <div
            role="alert"
            className="rounded-xl border border-[#E4898B]/30 bg-[#E4898B]/10 px-4 py-3 text-sm leading-relaxed text-[#E4898B]"
          >
            {message.errorMessage}
          </div>
        ) : (
          <>
            <div
              className={`text-[15px] leading-7 ${
                isInsufficient
                  ? 'rounded-xl border border-[#E2BE7D]/25 bg-[#212622]/75 px-4 py-3.5 text-[#F2F3EB]'
                  : 'text-[#F2F3EB]'
              }`}
            >
              <p className="whitespace-pre-wrap break-words">
                {renderAnswerWithInlineCitations(
                  message.content,
                  citations,
                  handleActivateCitation,
                )}
              </p>
            </div>

            {isInsufficient ? (
              <p className="mt-2.5 text-xs text-[#96A29A]">
                Aristos only answers when your approved documents provide clear
                supporting passages.
              </p>
            ) : null}

            {citations.length > 0 ? (
              <section
                aria-label="Supporting sources"
                className="mt-4 pt-2"
              >
                <p className="mb-2 text-xs font-medium text-[#96A29A]">
                  Sources ({citations.length})
                </p>
                <div className="space-y-2">
                  {citations.map((citation) => (
                    <CitationCard
                      key={citation.source_id}
                      citation={citation}
                      expanded={Boolean(expandedSourceIds[citation.source_id])}
                      highlighted={highlightedSourceId === citation.source_id}
                      onToggleExpand={() =>
                        toggleCitationExpanded(citation.source_id)
                      }
                      cardRef={(el) => {
                        cardRefs.current[citation.source_id] = el
                      }}
                    />
                  ))}
                </div>
              </section>
            ) : null}
          </>
        )}
      </div>
    </article>
  )
}
