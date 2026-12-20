/**
 * Tauri-safe, zero-dependency Markdown renderer.
 *
 * Security invariant:
 * - NEVER uses `dangerouslySetInnerHTML`.
 * - All raw HTML tags in `answer_markdown` are rendered strictly as escaped plain text.
 * - Renders inline `[filename - Page X]` citations as clickable buttons tied to `citations`,
 *   subtle `[1]` / `[2]` web source badges, headings, lists, fenced code blocks, and compact tables.
 */

import { Fragment, type ReactNode } from "react";
import type { Citation } from "../api/types";

interface SafeMarkdownProps {
  markdown: string;
  citations?: Citation[];
  onSelectCitation?: (citation: Citation) => void;
}

const INLINE_TOKEN_RE =
  /(\[[^\[\]]+\s-\s(?:Page|Trang)\s+\d+(?:\s*[-–]\s*\d+)?\]|\[\d{1,2}\]|`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/gi;

function findMatchingCitation(token: string, citations: Citation[]): Citation | undefined {
  const inner = token.slice(1, -1).trim();
  const match = inner.match(/^(.+?)\s+-\s+(?:Page|Trang)\s+(\d+)/i);
  if (!match) {
    return undefined;
  }
  const citedName = (match[1] ?? "").trim().toLowerCase();
  const pageNum = Number.parseInt(match[2] ?? "0", 10);
  return citations.find(
    (c) =>
      (c.filename.toLowerCase() === citedName || c.rel_path.toLowerCase().endsWith(citedName)) &&
      pageNum >= c.page_start &&
      pageNum <= c.page_end
  );
}

function isTableSeparatorLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|") || !trimmed.includes("-")) {
    return false;
  }
  const cells = trimmed
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
  return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

function renderInline(
  text: string,
  citations: Citation[],
  onSelectCitation?: (citation: Citation) => void
): ReactNode[] {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let keyIdx = 0;

  for (const match of text.matchAll(INLINE_TOKEN_RE)) {
    const token = match[0];
    const start = match.index ?? 0;
    if (start > lastIndex) {
      nodes.push(<Fragment key={`t-${keyIdx++}`}>{text.slice(lastIndex, start)}</Fragment>);
    }

    if (/^\[\d{1,2}\]$/.test(token)) {
      nodes.push(
        <span key={`wc-${keyIdx++}`} className="web-cite-ref mono">
          {token}
        </span>
      );
    } else if (token.startsWith("[") && token.endsWith("]")) {
      const matched = findMatchingCitation(token, citations);
      if (matched && onSelectCitation) {
        nodes.push(
          <button
            key={`c-${keyIdx++}`}
            type="button"
            className="citation-chip"
            onClick={() => onSelectCitation(matched)}
            title={`${matched.rel_path} · Page ${matched.page_start}`}
          >
            {token}
          </button>
        );
      } else {
        nodes.push(
          <span key={`c-${keyIdx++}`} className="citation-chip">
            {token}
          </span>
        );
      }
    } else if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={`code-${keyIdx++}`} className="md-inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={`b-${keyIdx++}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(<em key={`i-${keyIdx++}`}>{token.slice(1, -1)}</em>);
    } else {
      nodes.push(<Fragment key={`u-${keyIdx++}`}>{token}</Fragment>);
    }

    lastIndex = start + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(<Fragment key={`tail-${keyIdx++}`}>{text.slice(lastIndex)}</Fragment>);
  }
  return nodes;
}

export function SafeMarkdown({ markdown, citations = [], onSelectCitation }: SafeMarkdownProps) {
  const safeText = typeof markdown === "string" ? markdown : "";
  const lines = safeText.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const line = lines[i] ?? "";

    // Fenced code block
    if (line.trimStart().startsWith("```")) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !(lines[i] ?? "").trimStart().startsWith("```")) {
        codeLines.push(lines[i] ?? "");
        i += 1;
      }
      if (i < lines.length) {
        i += 1; // skip closing fence
      }
      blocks.push(
        <pre key={`pre-${blockKey++}`} className="md-code-block">
          <code>{codeLines.join("\n")}</code>
        </pre>
      );
      continue;
    }

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Markdown table (header row + separator row + 0..N body rows)
    if (line.includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1] ?? "")) {
      const headers = splitTableRow(line);
      i += 2; // skip header & separator
      const rows: string[][] = [];
      while (i < lines.length && (lines[i] ?? "").includes("|") && (lines[i] ?? "").trim() !== "") {
        rows.push(splitTableRow(lines[i] ?? ""));
        i += 1;
      }
      blocks.push(
        <div key={`tbl-${blockKey++}`} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {headers.map((cell, cIdx) => (
                  <th key={`th-${cIdx}`}>{renderInline(cell, citations, onSelectCitation)}</th>
                ))}
              </tr>
            </thead>
            {rows.length > 0 && (
              <tbody>
                {rows.map((row, rIdx) => (
                  <tr key={`tr-${rIdx}`}>
                    {headers.map((_, cIdx) => (
                      <td key={`td-${rIdx}-${cIdx}`}>
                        {renderInline(row[cIdx] ?? "", citations, onSelectCitation)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            )}
          </table>
        </div>
      );
      continue;
    }

    // Headings
    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const level = (headingMatch[1] ?? "#").length;
      const content = renderInline(headingMatch[2] ?? "", citations, onSelectCitation);
      if (level === 1) {
        blocks.push(<h1 key={`h-${blockKey++}`}>{content}</h1>);
      } else if (level === 2) {
        blocks.push(<h2 key={`h-${blockKey++}`}>{content}</h2>);
      } else {
        blocks.push(<h3 key={`h-${blockKey++}`}>{content}</h3>);
      }
      i += 1;
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items: ReactNode[] = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i] ?? "")) {
        const itemText = (lines[i] ?? "").replace(/^\s*[-*+]\s+/, "");
        items.push(
          <li key={`li-${i}`}>{renderInline(itemText, citations, onSelectCitation)}</li>
        );
        i += 1;
      }
      blocks.push(<ul key={`ul-${blockKey++}`}>{items}</ul>);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: ReactNode[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i] ?? "")) {
        const itemText = (lines[i] ?? "").replace(/^\s*\d+\.\s+/, "");
        items.push(
          <li key={`oli-${i}`}>{renderInline(itemText, citations, onSelectCitation)}</li>
        );
        i += 1;
      }
      blocks.push(<ol key={`ol-${blockKey++}`}>{items}</ol>);
      continue;
    }

    // Paragraph (collect consecutive plain lines)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      (lines[i] ?? "").trim() !== "" &&
      !(lines[i] ?? "").trimStart().startsWith("```") &&
      !/^#{1,3}\s+/.test(lines[i] ?? "") &&
      !/^\s*[-*+]\s+/.test(lines[i] ?? "") &&
      !/^\s*\d+\.\s+/.test(lines[i] ?? "") &&
      !((lines[i] ?? "").includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1] ?? ""))
    ) {
      paraLines.push(lines[i] ?? "");
      i += 1;
    }
    blocks.push(
      <p key={`p-${blockKey++}`}>
        {renderInline(paraLines.join(" "), citations, onSelectCitation)}
      </p>
    );
  }

  return <div className="md-body answer-body">{blocks}</div>;
}
