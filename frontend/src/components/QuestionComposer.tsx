import { useId } from 'react'

interface QuestionComposerProps {
  value: string
  isGenerating: boolean
  canSubmitQuestions: boolean
  disabledReason: string | null
  readyForQaCount: number
  onChange: (value: string) => void
  onSubmit: () => void
}

const MAX_QUESTION_LENGTH = 2000

export function QuestionComposer({
  value,
  isGenerating,
  canSubmitQuestions,
  disabledReason,
  readyForQaCount,
  onChange,
  onSubmit,
}: QuestionComposerProps) {
  const textareaId = useId()
  const hintId = useId()

  const trimmed = value.trim()
  const canSubmit = canSubmitQuestions && trimmed.length > 0 && !isGenerating

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      if (canSubmit) {
        onSubmit()
      }
    }
  }

  const handleFormSubmit = (event: React.FormEvent) => {
    event.preventDefault()
    if (canSubmit) {
      onSubmit()
    }
  }

  return (
    <form
      onSubmit={handleFormSubmit}
      className="bg-[#171918] px-4 pb-4 pt-2 sm:px-6 sm:pb-6"
    >
      <div className="mx-auto max-w-3xl">
        <label htmlFor={textareaId} className="visually-hidden">
          Ask a question about your documents
        </label>

        <div className="rounded-2xl border border-[#F2F3EB]/12 bg-[#212622] px-3.5 py-3 shadow-sm transition-colors focus-within:border-[#BDE8CF]/55">
          <textarea
            id={textareaId}
            rows={2}
            maxLength={MAX_QUESTION_LENGTH}
            value={value}
            disabled={isGenerating}
            onChange={(event) => onChange(event.target.value)}
            onKeyDown={handleKeyDown}
            aria-describedby={hintId}
            placeholder={
              canSubmitQuestions
                ? 'Ask anything about your documents…'
                : disabledReason ?? 'Add and approve a document to start asking…'
            }
            className="block w-full resize-none bg-transparent px-1 py-0.5 text-[15px] leading-relaxed text-[#F2F3EB] placeholder:text-[#96A29A]/80 focus:outline-none disabled:opacity-60"
          />

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 pt-1">
            <p id={hintId} className="text-[11px] text-[#96A29A]">
              {canSubmitQuestions ? (
                <>
                  Searching {readyForQaCount}{' '}
                  {readyForQaCount === 1 ? 'document' : 'documents'} · Enter to send
                  {value.length > 0 ? ` · ${value.length}/${MAX_QUESTION_LENGTH}` : ''}
                </>
              ) : (
                <span className="text-[#E2BE7D]">
                  {disabledReason ?? 'Add a ready document to ask questions'}
                </span>
              )}
            </p>

            <button
              type="submit"
              disabled={!canSubmit}
              aria-label={isGenerating ? 'Sending question' : 'Send question'}
              className="inline-flex min-h-9 items-center gap-1.5 rounded-xl bg-[#BDE8CF] px-4 py-1.5 text-xs font-semibold text-[#111312] transition-colors hover:bg-[#CEEFE0] disabled:cursor-not-allowed disabled:opacity-40"
            >
              <span>{isGenerating ? 'Thinking…' : 'Ask'}</span>
              <svg
                aria-hidden="true"
                viewBox="0 0 20 20"
                className="size-3.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M4.5 10h11m0 0l-4-4m4 4l-4 4"
                />
              </svg>
            </button>
          </div>
        </div>
      </div>
    </form>
  )
}
