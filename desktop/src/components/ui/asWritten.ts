/** Markdown helpers without the "@/" alias, so tests can load them in plain Node. */
import type { Options } from 'react-markdown'
import remarkGfm from 'remark-gfm'

interface Node {
  type: string
  children?: Node[]
}

/** A remark plugin: `std::vector<int>` keeps its `<int>`. It is shown as text, never as a tag. */
export function htmlAsText() {
  return (tree: Node) => {
    const visit = (node: Node): void => {
      if (node.type === 'html') node.type = 'text'
      node.children?.forEach(visit)
    }
    visit(tree)
  }
}

const usual: Options = { remarkPlugins: [remarkGfm], skipHtml: true }
const written: Options = { remarkPlugins: [remarkGfm, htmlAsText], skipHtml: true, disallowedElements: ['img'] }

/** How `Markdown` reads its text. `asWritten`: what looks like HTML is shown, and no picture is loaded. */
export const readingOptions = (asWritten?: boolean): Options => (asWritten ? written : usual)
