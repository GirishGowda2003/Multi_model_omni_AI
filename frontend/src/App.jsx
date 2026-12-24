import { useState } from 'react'
import { Menu, X } from 'lucide-react'
import { AppProvider, useApp } from './context/AppContext'
import Sidebar from './components/Sidebar'
import ChatPage from './pages/ChatPage'
import DashboardPage from './pages/DashboardPage'
import TopicBotPage from './pages/TopicBotPage'
import ToolPage from './pages/ToolPage'
import DocumentsPage from './pages/DocumentsPage'
import SettingsPage from './pages/SettingsPage'

function Shell() {
  const { route } = useApp()
  const [menu, setMenu] = useState(false)
  const [showActivity, setShowActivity] = useState(false)
  const page = route.page === 'dashboard' ? <DashboardPage />
    : (route.page === 'topic-bot' || route.page === 'faqs') ? <TopicBotPage />
    : route.page === 'chat' ? <ChatPage showActivity={showActivity} setShowActivity={setShowActivity} />
    : route.page === 'documents' ? <DocumentsPage />
    : route.page === 'settings' ? <SettingsPage />
    : <ToolPage tool={route.page} />
  return (
    <div className="flex h-full">
      <div className="hidden w-64 shrink-0 border-r border-line lg:block"><Sidebar /></div>
      {menu && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <button className="absolute inset-0 bg-black/40" aria-label="Close menu" onClick={() => setMenu(false)} />
          <div className="absolute inset-y-0 left-0 w-72 max-w-[85%] border-r border-line">
            <Sidebar onNavigate={() => setMenu(false)} />
            <button className="absolute right-2 top-3 rounded p-1.5 text-muted" aria-label="Close menu" onClick={() => setMenu(false)}>
              <X className="size-4" />
            </button>
          </div>
        </div>
      )}
      <main className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center gap-2 border-b border-line bg-surface px-3 py-2 lg:hidden">
          <button aria-label="Open menu" onClick={() => setMenu(true)} className="rounded-lg p-1.5 hover:bg-raised">
            <Menu className="size-5" />
          </button>
          <span className="font-semibold">OmniAI</span>
        </div>
        <div className="min-h-0 flex-1">{page}</div>
      </main>
    </div>
  )
}

export default function App() { return <AppProvider><Shell /></AppProvider> }
