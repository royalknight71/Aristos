import { useEffect, useRef } from 'react'

interface AppShellProps {
  drawerId: string
  isDrawerOpen: boolean
  onCloseDrawer: () => void
  sidebar: React.ReactNode
  mobileDrawerSidebar: React.ReactNode
  children: React.ReactNode
}

export function AppShell({
  drawerId,
  isDrawerOpen,
  onCloseDrawer,
  sidebar,
  mobileDrawerSidebar,
  children,
}: AppShellProps) {
  const drawerRef = useRef<HTMLDialogElement>(null)
  const pressedOutsideRef = useRef(false)

  useEffect(() => {
    const dialog = drawerRef.current
    if (!dialog) return

    if (isDrawerOpen && !dialog.open) {
      dialog.showModal()
      const closeBtn = dialog.querySelector<HTMLButtonElement>(
        'button[aria-label="Close navigation sidebar"]',
      )
      closeBtn?.focus()
    } else if (!isDrawerOpen && dialog.open) {
      dialog.close()
    }
  }, [isDrawerOpen])

  useEffect(() => {
    const mediaQuery = window.matchMedia('(min-width: 1024px)')
    const handleMediaChange = (event: MediaQueryListEvent) => {
      if (event.matches && isDrawerOpen) {
        onCloseDrawer()
      }
    }
    mediaQuery.addEventListener('change', handleMediaChange)
    return () => {
      mediaQuery.removeEventListener('change', handleMediaChange)
    }
  }, [isDrawerOpen, onCloseDrawer])

  const isOutsideDrawer = (event: React.PointerEvent<HTMLDialogElement>) => {
    const dialog = drawerRef.current
    if (!dialog) return false
    const rect = dialog.getBoundingClientRect()
    return (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    )
  }

  return (
    <div className="h-[100dvh] w-full overflow-x-clip bg-[#171918] text-[#F2F3EB] lg:grid lg:grid-cols-[19.5rem_minmax(0,1fr)]">
      <a
        href="#main-workspace"
        className="visually-hidden fixed left-3 top-3 z-50 rounded-lg bg-[#BDE8CF] px-3 py-2 text-xs font-semibold text-[#111312] shadow-lg"
      >
        Skip to workspace
      </a>

      {/* Persistent desktop sidebar */}
      <aside
        aria-label="Document library"
        className="hidden h-full min-h-0 min-w-0 border-r border-[#F2F3EB]/8 bg-[#111312] lg:block"
      >
        {sidebar}
      </aside>

      {/* Collapsible tablet/mobile drawer */}
      <dialog
        ref={drawerRef}
        id={drawerId}
        aria-label="Document library"
        className="aristos-drawer lg:hidden"
        onClose={() => {
          if (drawerRef.current) {
            drawerRef.current.returnValue = ''
          }
          onCloseDrawer()
        }}
        onPointerDown={(e) => {
          pressedOutsideRef.current = isOutsideDrawer(e)
        }}
        onPointerUp={(e) => {
          if (pressedOutsideRef.current && isOutsideDrawer(e)) {
            drawerRef.current?.close()
          }
          pressedOutsideRef.current = false
        }}
      >
        <div className="h-full min-h-0 min-w-0">{mobileDrawerSidebar}</div>
      </dialog>

      {/* Main conversational workspace */}
      <main
        id="main-workspace"
        tabIndex={-1}
        className="h-full min-h-0 min-w-0 bg-[#171918] focus:outline-none"
      >
        {children}
      </main>
    </div>
  )
}
