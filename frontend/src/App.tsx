import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import {
  ApiError,
  askQuestion,
  deleteDocument,
  fetchBackendHealth,
  fetchDocuments,
  fetchQdrantHealth,
  grantDocumentConsent,
  uploadDocument,
} from './api/aristosApi'
import { AppShell } from './components/AppShell'
import { ChatWorkspace } from './components/ChatWorkspace'
import { ConsentDialog } from './components/ConsentDialog'
import { DeleteConfirmDialog } from './components/DeleteConfirmDialog'
import { Sidebar } from './components/Sidebar'
import { UploadDialog } from './components/UploadDialog'
import type {
  BackendHealthState,
  ChatMessageItem,
  DocumentItem,
  QdrantHealthState,
} from './types/aristos'

function formatTimeLabel(): string {
  const now = new Date()
  return now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

export function App() {
  const drawerId = useId()
  const menuButtonRef = useRef<HTMLButtonElement>(null)
  const drawerCloseButtonRef = useRef<HTMLButtonElement>(null)

  const refreshSeqRef = useRef(0)
  const refreshAbortRef = useRef<AbortController | null>(null)
  const chatSessionSeqRef = useRef(0)
  const chatAbortRef = useRef<AbortController | null>(null)

  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(true)
  const [documentsError, setDocumentsError] = useState<string | null>(null)
  const [backendHealth, setBackendHealth] =
    useState<BackendHealthState>('checking')
  const [qdrantHealth, setQdrantHealth] =
    useState<QdrantHealthState>('checking')

  const [messages, setMessages] = useState<ChatMessageItem[]>([])
  const [questionInput, setQuestionInput] = useState('')
  const [isGenerating, setIsGenerating] = useState(false)

  const [isDrawerOpen, setIsDrawerOpen] = useState(false)
  const [isUploadOpen, setIsUploadOpen] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [uploadError, setUploadError] = useState<string | null>(null)

  const [consentTargetDocId, setConsentTargetDocId] = useState<string | null>(null)
  const [activeConsentDocId, setActiveConsentDocId] = useState<string | null>(null)
  const [consentError, setConsentError] = useState<string | null>(null)

  const [deleteTargetDocId, setDeleteTargetDocId] = useState<string | null>(null)
  const [activeDeleteDocId, setActiveDeleteDocId] = useState<string | null>(null)
  const [deleteError, setDeleteError] = useState<string | null>(null)

  const [statusBanner, setStatusBanner] = useState<{
    text: string
    tone: 'info' | 'error'
  } | null>(null)

  const refreshWorkspaceState = useCallback(async () => {
    refreshAbortRef.current?.abort()
    const controller = new AbortController()
    refreshAbortRef.current = controller
    const seq = ++refreshSeqRef.current

    setIsLoadingDocuments(true)
    setDocumentsError(null)
    setBackendHealth((prev) => (prev === 'connected' ? 'connected' : 'checking'))
    setQdrantHealth((prev) => (prev === 'connected' ? 'connected' : 'checking'))

    const [healthResult, qdrantResult, docsResult] = await Promise.allSettled([
      fetchBackendHealth(controller.signal),
      fetchQdrantHealth(controller.signal),
      fetchDocuments(controller.signal),
    ])

    if (controller.signal.aborted || seq !== refreshSeqRef.current) {
      return
    }

    const backendOk =
      healthResult.status === 'fulfilled' && healthResult.value.status === 'ok'
    setBackendHealth(backendOk ? 'connected' : 'unavailable')

    if (!backendOk) {
      setQdrantHealth('unknown')
    } else if (
      qdrantResult.status === 'fulfilled' &&
      qdrantResult.value.status === 'ok'
    ) {
      setQdrantHealth('connected')
    } else {
      setQdrantHealth('unavailable')
    }

    if (docsResult.status === 'fulfilled') {
      setDocuments(docsResult.value.documents)
      setDocumentsError(null)
    } else {
      const reason = docsResult.reason
      if (reason instanceof ApiError && reason.kind === 'aborted') {
        return
      }
      setDocumentsError(
        reason instanceof Error
          ? reason.message
          : 'Unable to load documents from the backend.',
      )
    }

    setIsLoadingDocuments(false)
  }, [])

  useEffect(() => {
    void refreshWorkspaceState()
    return () => {
      refreshAbortRef.current?.abort()
      chatAbortRef.current?.abort()
    }
  }, [refreshWorkspaceState])

  const readyForQaDocs = useMemo(
    () =>
      documents.filter(
        (doc) =>
          doc.status === 'ready' &&
          !doc.deletion_pending &&
          !doc.requires_generation_consent,
      ),
    [documents],
  )

  const awaitingConsentDoc = useMemo(
    () =>
      documents.find(
        (doc) => doc.status === 'awaiting_consent' && !doc.deletion_pending,
      ) ?? null,
    [documents],
  )

  const needsUpgradeDoc = useMemo(
    () =>
      documents.find(
        (doc) =>
          doc.status === 'ready' &&
          !doc.deletion_pending &&
          doc.requires_generation_consent,
      ) ?? null,
    [documents],
  )

  const consentTargetDoc = useMemo(
    () => documents.find((doc) => doc.id === consentTargetDocId) ?? null,
    [documents, consentTargetDocId],
  )

  const deleteTargetDoc = useMemo(
    () => documents.find((doc) => doc.id === deleteTargetDocId) ?? null,
    [documents, deleteTargetDocId],
  )

  const isGlobalBusy =
    isUploading || activeConsentDocId !== null || activeDeleteDocId !== null

  const chatDisabledReason = useMemo(() => {
    if (backendHealth === 'checking') {
      return 'Connecting to Aristos…'
    }
    if (backendHealth === 'unavailable') {
      return 'Backend unavailable. Start the FastAPI server to ask questions.'
    }
    if (qdrantHealth === 'unavailable') {
      return 'Search index unavailable. Start Qdrant to enable grounded answers.'
    }
    if (activeDeleteDocId !== null) {
      return 'Document removal in progress…'
    }
    if (readyForQaDocs.length === 0) {
      return 'Add a document and grant permission to start asking questions.'
    }
    return null
  }, [backendHealth, qdrantHealth, activeDeleteDocId, readyForQaDocs.length])

  const canSubmitQuestions =
    backendHealth === 'connected' &&
    qdrantHealth === 'connected' &&
    activeDeleteDocId === null &&
    readyForQaDocs.length > 0

  const handleOpenUpload = useCallback(() => {
    setIsDrawerOpen(false)
    setUploadError(null)
    setIsUploadOpen(true)
  }, [])

  const handleRequestConsent = useCallback((doc: DocumentItem) => {
    setIsDrawerOpen(false)
    setConsentError(null)
    setConsentTargetDocId(doc.id)
  }, [])

  const handleRequestDelete = useCallback((doc: DocumentItem) => {
    setIsDrawerOpen(false)
    setDeleteError(null)
    setDeleteTargetDocId(doc.id)
  }, [])

  const handleUploadFile = useCallback(
    async (file: File) => {
      if (isUploading) return
      setIsUploading(true)
      setUploadError(null)

      try {
        const result = await uploadDocument(file)
        await refreshWorkspaceState()
        setIsUploadOpen(false)
        setStatusBanner({
          text: `"${result.original_filename}" is uploaded. Review Gemini permission to prepare it for Q&A.`,
          tone: 'info',
        })
        if (result.status === 'awaiting_consent') {
          setConsentError(null)
          setConsentTargetDocId(result.id)
        }
      } catch (error) {
        if (error instanceof ApiError && error.kind === 'timeout') {
          await refreshWorkspaceState()
        }
        setUploadError(
          error instanceof Error ? error.message : 'Document upload failed.',
        )
      } finally {
        setIsUploading(false)
      }
    },
    [isUploading, refreshWorkspaceState],
  )

  const handleApproveConsent = useCallback(
    async (doc: DocumentItem) => {
      if (activeConsentDocId !== null) return
      const isLegacyUpgrade =
        doc.status === 'ready' && doc.requires_generation_consent

      setActiveConsentDocId(doc.id)
      setConsentError(null)

      try {
        const result = await grantDocumentConsent(doc.id, true)
        await refreshWorkspaceState()
        setConsentTargetDocId(null)
        setStatusBanner({
          text: isLegacyUpgrade
            ? `"${result.original_filename}" is now enabled for Q&A answers.`
            : `"${result.original_filename}" is ready for questions.`,
          tone: 'info',
        })
      } catch (error) {
        await refreshWorkspaceState()
        setConsentError(
          error instanceof Error
            ? error.message
            : 'Could not prepare this document right now.',
        )
      } finally {
        setActiveConsentDocId(null)
      }
    },
    [activeConsentDocId, refreshWorkspaceState],
  )

  const handleDeclineConsent = useCallback(
    (doc: DocumentItem) => {
      if (activeConsentDocId !== null) return
      setConsentTargetDocId(null)
      setConsentError(null)
      setStatusBanner({
        text: `Permission declined for "${doc.original_filename}". Nothing was sent to Gemini.`,
        tone: 'info',
      })
    },
    [activeConsentDocId],
  )

  const handleConfirmDelete = useCallback(
    async (doc: DocumentItem) => {
      if (activeDeleteDocId !== null) return
      setActiveDeleteDocId(doc.id)
      setDeleteError(null)

      // Invalidate current in-memory conversation and any pending chat request on confirmed deletion
      chatSessionSeqRef.current += 1
      chatAbortRef.current?.abort()
      setIsGenerating(false)
      setMessages([])

      try {
        await deleteDocument(doc.id)
        setDeleteTargetDocId(null)
        await refreshWorkspaceState()
        setStatusBanner({
          text: `Removed "${doc.original_filename}" and started a fresh chat.`,
          tone: 'info',
        })
      } catch (error) {
        await refreshWorkspaceState()
        const message =
          error instanceof Error
            ? error.message
            : 'Could not finish removing this document. Try again from the library.'
        setDeleteError(message)
        setStatusBanner({
          text: message,
          tone: 'error',
        })
      } finally {
        setActiveDeleteDocId(null)
      }
    },
    [activeDeleteDocId, refreshWorkspaceState],
  )

  const handleSubmitQuestion = useCallback(
    async (overrideQuestion?: string) => {
      const text = (overrideQuestion ?? questionInput).trim()
      if (!text || isGenerating || !canSubmitQuestions) return

      const sessionSeq = chatSessionSeqRef.current
      chatAbortRef.current?.abort()
      const controller = new AbortController()
      chatAbortRef.current = controller

      const timestamp = formatTimeLabel()
      const userMessageId = `msg-user-${Date.now()}`
      const assistantMessageId = `msg-assistant-${Date.now() + 1}`

      setQuestionInput('')
      setIsGenerating(true)

      setMessages((prev) => [
        ...prev,
        {
          id: userMessageId,
          role: 'user',
          content: text,
          createdAtLabel: timestamp,
        },
        {
          id: assistantMessageId,
          role: 'assistant',
          content: '',
          createdAtLabel: timestamp,
          isLoading: true,
        },
      ])

      try {
        const response = await askQuestion(text, 5, controller.signal)
        if (controller.signal.aborted || sessionSeq !== chatSessionSeqRef.current) {
          return
        }

        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMessageId
              ? {
                  ...msg,
                  content: response.answer,
                  status: response.status,
                  citations: response.citations,
                  isLoading: false,
                  createdAtLabel: formatTimeLabel(),
                }
              : msg,
          ),
        )
      } catch (error) {
        if (
          controller.signal.aborted ||
          sessionSeq !== chatSessionSeqRef.current ||
          (error instanceof ApiError && error.kind === 'aborted')
        ) {
          return
        }

        const errorMessage =
          error instanceof Error
            ? error.message
            : 'Failed to generate a grounded answer.'

        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMessageId
              ? {
                  ...msg,
                  isLoading: false,
                  errorMessage,
                  createdAtLabel: formatTimeLabel(),
                }
              : msg,
          ),
        )
        setQuestionInput((current) => (current.trim().length === 0 ? text : current))
      } finally {
        if (sessionSeq === chatSessionSeqRef.current) {
          setIsGenerating(false)
        }
      }
    },
    [canSubmitQuestions, isGenerating, questionInput],
  )

  const handleResetChat = useCallback(() => {
    chatSessionSeqRef.current += 1
    chatAbortRef.current?.abort()
    setIsGenerating(false)
    setMessages([])
  }, [])

  return (
    <>
      <AppShell
        drawerId={drawerId}
        isDrawerOpen={isDrawerOpen}
        onCloseDrawer={() => setIsDrawerOpen(false)}
        sidebar={
          <Sidebar
            documents={documents}
            isLoadingDocuments={isLoadingDocuments}
            documentsError={documentsError}
            backendHealth={backendHealth}
            qdrantHealth={qdrantHealth}
            isGlobalBusy={isGlobalBusy}
            activeConsentDocId={activeConsentDocId}
            activeDeleteDocId={activeDeleteDocId}
            onOpenUpload={handleOpenUpload}
            onRefresh={() => void refreshWorkspaceState()}
            onRequestConsent={handleRequestConsent}
            onRetryDocument={handleRequestConsent}
            onRequestDelete={handleRequestDelete}
          />
        }
        mobileDrawerSidebar={
          <Sidebar
            documents={documents}
            isLoadingDocuments={isLoadingDocuments}
            documentsError={documentsError}
            backendHealth={backendHealth}
            qdrantHealth={qdrantHealth}
            isGlobalBusy={isGlobalBusy}
            activeConsentDocId={activeConsentDocId}
            activeDeleteDocId={activeDeleteDocId}
            isMobileDrawer
            closeButtonRef={drawerCloseButtonRef}
            onCloseDrawer={() => setIsDrawerOpen(false)}
            onOpenUpload={handleOpenUpload}
            onRefresh={() => void refreshWorkspaceState()}
            onRequestConsent={handleRequestConsent}
            onRetryDocument={handleRequestConsent}
            onRequestDelete={handleRequestDelete}
          />
        }
      >
        <div className="flex h-full min-h-0 flex-col">
          {statusBanner ? (
            <div
              role={statusBanner.tone === 'error' ? 'alert' : 'status'}
              aria-live="polite"
              className={`flex items-center justify-between gap-3 border-b px-4 py-2 text-xs sm:px-6 ${
                statusBanner.tone === 'error'
                  ? 'border-[#E4898B]/30 bg-[#E4898B]/10 text-[#E4898B]'
                  : 'border-[#F2F3EB]/8 bg-[#212622] text-[#F2F3EB]'
              }`}
            >
              <span className="min-w-0 truncate">{statusBanner.text}</span>
              <button
                type="button"
                onClick={() => setStatusBanner(null)}
                aria-label="Dismiss notification"
                className="shrink-0 rounded-md px-2 py-0.5 text-[11px] text-[#96A29A] transition-colors hover:text-[#F2F3EB]"
              >
                Dismiss
              </button>
            </div>
          ) : null}

          <div className="min-h-0 flex-1">
            <ChatWorkspace
              messages={messages}
              questionInput={questionInput}
              isGenerating={isGenerating}
              backendHealth={backendHealth}
              qdrantHealth={qdrantHealth}
              readyForQaCount={readyForQaDocs.length}
              awaitingConsentDoc={awaitingConsentDoc}
              needsUpgradeDoc={needsUpgradeDoc}
              canSubmitQuestions={canSubmitQuestions}
              disabledReason={chatDisabledReason}
              isSidebarDrawerOpen={isDrawerOpen}
              drawerId={drawerId}
              menuButtonRef={menuButtonRef}
              onOpenSidebarDrawer={() => setIsDrawerOpen(true)}
              onOpenUpload={handleOpenUpload}
              onReviewPendingConsent={handleRequestConsent}
              onQuestionChange={setQuestionInput}
              onSubmitQuestion={(q) => void handleSubmitQuestion(q)}
              onResetChat={handleResetChat}
            />
          </div>
        </div>
      </AppShell>

      <UploadDialog
        open={isUploadOpen}
        isUploading={isUploading}
        uploadError={uploadError}
        onClose={() => setIsUploadOpen(false)}
        onUploadFile={(file) => void handleUploadFile(file)}
      />

      <ConsentDialog
        document={consentTargetDoc}
        isSubmitting={activeConsentDocId !== null}
        consentError={consentError}
        onClose={() => {
          if (activeConsentDocId === null) {
            setConsentTargetDocId(null)
            setConsentError(null)
          }
        }}
        onApprove={(doc) => void handleApproveConsent(doc)}
        onDecline={handleDeclineConsent}
      />

      <DeleteConfirmDialog
        document={deleteTargetDoc}
        isDeleting={activeDeleteDocId !== null}
        errorMessage={deleteError}
        onClose={() => {
          if (activeDeleteDocId === null) {
            setDeleteTargetDocId(null)
            setDeleteError(null)
          }
        }}
        onConfirmDelete={(doc) => void handleConfirmDelete(doc)}
      />
    </>
  )
}

export default App
