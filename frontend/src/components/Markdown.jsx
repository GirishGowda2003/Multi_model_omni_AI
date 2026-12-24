import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

// react-markdown does not render raw HTML by default, so model/document text cannot inject markup.
export default function Markdown({ children }) {
  return (
    <div className="prose prose-omni prose-sm max-w-none sm:prose-base">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: (p) => <a {...p} target="_blank" rel="noopener noreferrer" /> }}>
        {children}
      </ReactMarkdown>
    </div>
  )
}
