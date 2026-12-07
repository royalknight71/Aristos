import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

// Ensure React Testing Library unmounts cleanly after each test
afterEach(() => {
  cleanup()
})

// Polyfill native <dialog> methods missing in jsdom
if (typeof HTMLDialogElement !== 'undefined') {
  HTMLDialogElement.prototype.showModal = function showModal() {
    this.setAttribute('open', '')
    Object.defineProperty(this, 'open', {
      configurable: true,
      get: () => true,
    })
  }

  HTMLDialogElement.prototype.close = function close(returnValue?: string) {
    if (returnValue !== undefined) {
      this.returnValue = returnValue
    }
    this.removeAttribute('open')
    Object.defineProperty(this, 'open', {
      configurable: true,
      get: () => false,
    })
    this.dispatchEvent(new Event('close'))
  }
}

// Polyfill window.matchMedia used by AppShell responsive drawer listener
if (typeof window !== 'undefined' && !window.matchMedia) {
  Object.defineProperty(window, 'matchMedia', {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  })
}

// Polyfill scrollIntoView used by ChatWorkspace and ChatMessage
if (typeof Element !== 'undefined' && !Element.prototype.scrollIntoView) {
  Element.prototype.scrollIntoView = vi.fn()
}
