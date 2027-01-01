/** Markdown helpers without the "@/" alias, so tests can load them in plain Node. */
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
