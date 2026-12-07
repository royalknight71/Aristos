import { useEffect, useRef } from 'react'
import type {
  BackendHealthState,
  ChatMessageItem,
  DocumentItem,
  QdrantHealthState,
} from '../types/aristos'
import { ChatMessage } from './ChatMessage'
import { QuestionComposer } from './QuestionComposer'

interface SuggestionCard {
  id: string
  category: 'Understand' | 'Explore' | 'Troubleshoot'
  title: string
  question: string
}

const WELCOME_SUGGESTIONS: SuggestionCard[] = [
  {
    id: 'sug-understand',
    category: 'Understand',
    title: 'Key design decisions',
    question:
      'What are the core architectural decisions and system boundaries described in these documents?',
  },
  {
    id: 'sug-explore',
    category: 'Explore',
    title: 'Operational limits & rules',
    question:
      'What resource limits, thresholds, or configuration constraints apply across the documented workflows?',
  },
  {
    id: 'sug-troubleshoot',
    category: 'Troubleshoot',
    title: 'Failure modes & recovery',
    question:
      'What failure modes, retry rules, or rollback steps should I follow when something goes wrong?',
  },
]

interface ChatWorkspaceProps {
  messages: ChatMessageItem[]
  questionInput: string
  isGenerating: boolean
  backendHealth: BackendHealthState
  qdrantHealth: QdrantHealthState
  readyForQaCount: number
  awaitingConsentDoc: DocumentItem | null
  needsUpgradeDoc: DocumentItem | null
  canSubmitQuestions: boolean
  disabledReason: string | null
  isSidebarDrawerOpen: boolean
  drawerId: string
  menuButtonRef: React.RefObject<HTMLButtonElement | null>
  onOpenSidebarDrawer: () => void
  onOpenUpload: () => void
  onReviewPendingConsent: (document: DocumentItem) => void
  onQuestionChange: (value: string) => void
  onSubmitQuestion: (questionText?: string) => void
  onResetChat: () => void
}

export function ChatWorkspace({
  messages,
  questionInput,
  isGenerating,
  backendHealth,
  qdrantHealth,
  readyForQaCount,
  awaitingConsentDoc,
  needsUpgradeDoc,
  canSubmitQuestions,
  disabledReason,
  isSidebarDrawerOpen,
  drawerId,
  menuButtonRef,
  onOpenSidebarDrawer,
  onOpenUpload,
  onReviewPendingConsent,
  onQuestionChange,
  onSubmitQuestion,
  onResetChat,
}: ChatWorkspaceProps) {
  const threadEndRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, isGenerating])

  const pendingActionDoc = awaitingConsentDoc ?? needsUpgradeDoc

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col bg-[#171918]">
      {/* Minimal conversational header */}
      <header className="flex items-center justify-between gap-3 border-b border-[#F2F3EB]/8 px-4 py-3 sm:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <button
            ref={menuButtonRef}
            type="button"
            onClick={onOpenSidebarDrawer}
            aria-label="Open document library"
            aria-expanded={isSidebarDrawerOpen}
            aria-controls={drawerId}
            className="grid size-9 shrink-0 place-items-center rounded-xl border border-[#F2F3EB]/12 bg-[#212622] text-[#F2F3EB] transition-colors hover:border-[#BDE8CF]/45 lg:hidden"
          >
            <svg
              aria-hidden="true"
              viewBox="0 0 20 20"
              className="size-4"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
            >
              <path strokeLinecap="round" d="M3.5 5.5h13M3.5 10h13M3.5 14.5h13" />
            </svg>
          </button>

          <h1 className="truncate text-sm font-medium text-[#F2F3EB]">
            Aristos Workspace
          </h1>
        </div>

        <div className="flex items-center gap-2.5">
          <span className="hidden text-xs text-[#96A29A] sm:inline">
            {readyForQaCount > 0
              ? `${readyForQaCount} ${readyForQaCount === 1 ? 'document' : 'documents'} ready`
              : backendHealth === 'unavailable'
                ? 'Backend offline'
                : qdrantHealth === 'unavailable'
                  ? 'Search index offline'
                  : 'No documents ready'}
          </span>

          {messages.length > 0 ? (
            <button
              type="button"
              onClick={onResetChat}
              className="inline-flex min-h-8 items-center gap-1.5 rounded-xl border border-[#F2F3EB]/12 bg-[#212622] px-3 py-1.5 text-xs font-medium text-[#F2F3EB] transition-colors hover:border-[#BDE8CF]/45"
            >
              <svg
                aria-hidden="true"
                viewBox="0 0 16 16"
                className="size-3.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
              >
                <path strokeLinecap="round" d="M8 3.5v9M3.5 8h9" />
              </svg>
              <span>New chat</span>
            </button>
          ) : null}
        </div>
      </header>

      {/* Scrollable conversation or welcome screen */}
      <div className="aristos-scroll min-h-0 flex-1 px-4 py-6 sm:px-6">
        <div className="mx-auto flex min-h-full w-full max-w-3xl flex-col gap-6">
          {messages.length === 0 ? (
            <section
              aria-label="Welcome to Aristos"
              className="my-auto flex flex-col items-center py-6 text-center sm:py-10"
            >
              <div className="grid size-12 place-items-center rounded-2xl border border-[#BDE8CF]/25 bg-[#212622] text-[#BDE8CF]">
                <svg
                  aria-hidden="true"
                  viewBox="0 0 24 24"
                  className="size-6"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.7"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M12 4L4.5 19.5h3.1l1.7-3.6h5.4l1.7 3.6h3.1L12 4z"
                  />
                  <circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none" />
                </svg>
              </div>

              <h2 className="mt-5 text-2xl font-semibold tracking-tight text-[#F2F3EB] sm:text-3xl">
                Curiosity starts here.
              </h2>
              <p className="mt-2.5 max-w-lg text-base text-[#F2F3EB]/90">
                Find answers hiding in your engineering documents.
              </p>
              <p className="mt-1 text-sm text-[#96A29A]">
                Understand faster. Build with confidence.
              </p>

              {/* Friendly onboarding when no eligible documents exist */}
              {readyForQaCount === 0 ? (
                <div className="mt-7 w-full max-w-xl rounded-2xl border border-[#F2F3EB]/10 bg-[#212622]/75 p-5 text-left">
                  <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-[#F2F3EB]">
                        {backendHealth !== 'connected'
                          ? 'Waiting for your Aristos backend'
                          : pendingActionDoc
                            ? 'One step left before asking questions'
                            : 'Add a document to get started'}
                      </p>
                      <p className="mt-1 text-xs leading-relaxed text-[#96A29A]">
                        {backendHealth !== 'connected'
                          ? disabledReason
                          : pendingActionDoc
                            ? `"${pendingActionDoc.original_filename}" is waiting for your permission before it can be searched.`
                            : 'Upload a PDF, Markdown, or text document and approve Gemini processing to unlock grounded answers.'}
                      </p>
                    </div>

                    {backendHealth === 'connected' ? (
                      <div className="flex shrink-0 flex-wrap gap-2">
                        {pendingActionDoc ? (
                          <button
                            type="button"
                            onClick={() => onReviewPendingConsent(pendingActionDoc)}
                            className="inline-flex min-h-9 items-center justify-center rounded-xl bg-[#BDE8CF] px-4 py-2 text-xs font-semibold text-[#111312] transition-colors hover:bg-[#CEEFE0]"
                          >
                            Review permission
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={onOpenUpload}
                            className="inline-flex min-h-9 items-center justify-center rounded-xl bg-[#BDE8CF] px-4 py-2 text-xs font-semibold text-[#111312] transition-colors hover:bg-[#CEEFE0]"
                          >
                            Add document
                          </button>
                        )}
                      </div>
                    ) : null}
                  </div>
                </div>
              ) : null}

              {/* Three suggestion cards: Understand, Explore, Troubleshoot */}
              <div className="mt-8 grid w-full gap-3 text-left sm:grid-cols-3">
                {WELCOME_SUGGESTIONS.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    disabled={!canSubmitQuestions || isGenerating}
                    onClick={() => onSubmitQuestion(item.question)}
                    className="flex min-w-0 flex-col justify-between rounded-2xl border border-[#F2F3EB]/10 bg-[#212622]/65 p-4 transition-colors hover:border-[#BDE8CF]/45 hover:bg-[#212622] disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    <div>
                      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#BDE8CF]">
                        {item.category}
                      </span>
                      <p className="mt-1.5 text-sm font-medium text-[#F2F3EB]">
                        {item.title}
                      </p>
                      <p className="mt-1.5 break-words text-xs leading-relaxed text-[#96A29A]">
                        {item.question}
                      </p>
                    </div>
                  </button>
                ))}
              </div>
            </section>
          ) : (
            messages.map((message) => (
              <ChatMessage key={message.id} message={message} />
            ))
          )}
          <div ref={threadEndRef} />
        </div>
      </div>

      {/* Bottom question composer */}
      <QuestionComposer
        value={questionInput}
        isGenerating={isGenerating}
        canSubmitQuestions={canSubmitQuestions}
        disabledReason={disabledReason}
        readyForQaCount={readyForQaCount}
        onChange={onQuestionChange}
        onSubmit={() => onSubmitQuestion()}
      />
    </div>
  )
}
