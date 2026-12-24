import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { KEY_STORAGE, api } from '../services/api'

const Ctx = createContext(null)
export const useApp = () => useContext(Ctx)

const VALID_PAGES = ['dashboard', 'chat', 'topic-bot', 'faqs', 'image', 'audio', 'video', 'documents', 'settings']

function applyTheme(pref) {
  const dark = pref === 'dark' || (pref === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches)
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
}

export function parseHash(hash) {
  const [, page = 'chat', id] = (hash || '').replace(/^#/, '').split('/')
  return { page: VALID_PAGES.includes(page) ? page : 'chat', id: id ? decodeURIComponent(id) : null }
}

export function AppProvider({ children }) {
  const [theme, setThemeState] = useState(() => localStorage.getItem('omni.theme') || 'system')
  const [apiKey, setApiKeyState] = useState(() => localStorage.getItem(KEY_STORAGE) || '')
  const [route, setRoute] = useState(() => parseHash(window.location.hash))
  const [conversations, setConversations] = useState([])
  const [convError, setConvError] = useState(null)
  const [topicBotOpen, setTopicBotOpen] = useState(false)
  const [activeTopic, setActiveTopic] = useState('General')
  const [pendingPrompt, setPendingPrompt] = useState(null)

  useEffect(() => { applyTheme(theme) }, [theme])
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const on = () => theme === 'system' && applyTheme('system')
    mq.addEventListener?.('change', on)
    return () => mq.removeEventListener?.('change', on)
  }, [theme])
  useEffect(() => {
    const on = () => setRoute(parseHash(window.location.hash))
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])

  const setTheme = (t) => { localStorage.setItem('omni.theme', t); setThemeState(t) }
  const setApiKey = (k) => { k ? localStorage.setItem(KEY_STORAGE, k) : localStorage.removeItem(KEY_STORAGE); setApiKeyState(k) }
  const navigate = useCallback((page, id) => {
    window.location.hash = id ? `#/${page}/${encodeURIComponent(id)}` : `#/${page}`
  }, [])

  const refreshConversations = useCallback(async (q) => {
    try { setConversations(await api.conversations(q)); setConvError(null) } catch (e) { setConvError(e) }
  }, [])
  useEffect(() => { refreshConversations() }, [refreshConversations, apiKey])

  const openTopicBot = useCallback((topic) => {
    if (topic && topic.trim()) setActiveTopic(topic.trim())
    navigate('chat')
  }, [navigate])

  const sendPromptToChat = useCallback((text) => {
    if (!text?.trim()) return
    setPendingPrompt(text.trim())
    navigate('chat')
  }, [navigate])

  const value = useMemo(() => ({
    theme, setTheme, apiKey, setApiKey, route, navigate,
    conversations, convError, refreshConversations,
    topicBotOpen, setTopicBotOpen, activeTopic, setActiveTopic, openTopicBot,
    pendingPrompt, setPendingPrompt, sendPromptToChat,
  }), [theme, apiKey, route, navigate, conversations, convError, refreshConversations, topicBotOpen, activeTopic, openTopicBot, pendingPrompt, sendPromptToChat])

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}
