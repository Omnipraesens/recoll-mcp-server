#!/usr/bin/env python3
"""
Recoll MCP Server - Natural Language Interface to Indexed Filesystem

Provides Claude with access to your Recoll-indexed filesystem through MCP.
Supports natural language queries with semantic understanding.
"""

import os
import json
import asyncio
from datetime import datetime
from typing import Any, Sequence
from recoll import recoll
import re
import concurrent.futures
from pathlib import Path

try:
    import fitz  # PyMuPDF for PDF text extraction
except ImportError:
    fitz = None

from mcp.server.models import InitializationOptions
from mcp.server import NotificationOptions, Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    Resource,
    Tool,
    TextContent,
    ImageContent,
    EmbeddedResource,
)

# Set Recoll config directory
# Recoll 1.43+ uses $HOME/.recoll by default; override only if unset
os.environ.setdefault('RECOLL_CONFDIR', os.path.expanduser('~/.recoll'))

# Initialize Recoll database connection
try:
    db = recoll.connect()
except Exception as e:
    print(f"Warning: Could not connect to Recoll database: {e}", flush=True)
    db = None

# Create MCP server instance
server = Server("recoll-search")


def format_doc_result(doc: Any, include_preview: bool = True) -> dict:
    """Format a Recoll document result as a structured dict."""
    result = {
        "filename": doc.filename,
        "url": doc.url,
        "mimetype": doc.mimetype,
        "size": doc.fbytes,
        "mtime": doc.mtime,
        "mtime_readable": datetime.fromtimestamp(int(doc.mtime[1:])).strftime("%Y-%m-%d %H:%M:%S"),
    }

    if include_preview and hasattr(doc, 'abstract'):
        result["preview"] = doc.abstract[:300]

    return result


def _condense_text(text: str) -> str:
    """Remove formatting cruft, producing token-efficient plain text."""
    # Normalize line endings
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    lines = [line.rstrip() for line in text.split('\n')]
    # Collapse runs of blank lines to a single blank line
    result = []
    prev_blank = False
    for line in lines:
        if not line.strip():
            if not prev_blank:
                result.append('')
            prev_blank = True
        else:
            result.append(line)
            prev_blank = False
    return '\n'.join(result)


def _search_on_page(page_text: str, search_string: str, use_regex: bool) -> bool:
    """Check if a page's text contains the search string or regex match."""
    if use_regex:
        try:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(re.search, search_string, page_text, re.IGNORECASE)
                try:
                    return future.result(timeout=5) is not None
                except concurrent.futures.TimeoutError:
                    # On timeout, include the page to be safe rather than silently dropping it
                    return True
        except re.error:
            return True  # On bad regex, include the page to be safe
    else:
        return search_string.lower() in page_text.lower()


@server.list_tools()
async def handle_list_tools() -> list[Tool]:
    """List available Recoll search tools."""
    return [
        Tool(
            name="search_filesystem",
            description="""Search the indexed filesystem using the Recoll query syntax:
            keywords, Boolean operators (AND, OR, NOT), phrase searches ("exact phrase"),
            and wildcards (*, ?). Results are ranked by relevance or sorted by date.

            Examples:
            - "todo yubikey" - finds documents with both terms
            - "blog OR post" - finds documents with either term
            - '"exact phrase"' - finds exact phrase match
            - "python NOT django" - excludes documents with django
            """,
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query using Recoll syntax (keywords, Boolean operators, phrases)",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 20)",
                        "default": 20,
                    },
                    "include_preview": {
                        "type": "boolean",
                        "description": "Include content preview/abstract in results (default: true)",
                        "default": True,
                    },
                    "sort_by": {
                        "type": "string",
                        "description": "Sort order: 'relevance' (default), 'date_desc' (newest first), 'date_asc' (oldest first)",
                        "enum": ["relevance", "date_desc", "date_asc"],
                        "default": "relevance",
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="search_advanced",
            description="""Search files with combined filters: date range and file type.
            The query supports the full Recoll syntax including Boolean operators (AND, OR, NOT),
            phrase searches ("exact phrase"), and wildcards (*, ?) — just like search_filesystem.
            Use this when you need to narrow down by time period and/or document type.
            Examples:
            - "meeting notes" from last month, PDF only
            - "report" from 2024 to 2025, Markdown files
            - "photo" from "2025-01-01" to "2025-12-31", images
            """,
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query using Recoll syntax (keywords, Boolean operators, phrases, wildcards)",
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format (optional)",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format (optional)",
                    },
                    "filetype": {
                        "type": "string",
                        "description": "File type filter (e.g., 'pdf', 'markdown', 'text', 'image'). Empty string means all types (optional)",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results (default: 20)",
                        "default": 20,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="search_by_directory",
            description="""Search files within a specific directory path.
            Combines content search with path filtering. Useful when you know
            roughly where something lives but need to find a specific file.
            Path filtering is applied after the content query — results will
            be returned for all files whose paths start with the given directory.

            Examples:
            - Find files in ~/Documents about 'meeting notes'
            - Search ~/Projects for files mentioning 'api key'
            """,
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Content search query using Recoll syntax (keywords, Boolean operators, phrases)",
                    },
                    "directory": {
                        "type": "string",
                        "description": "Directory path to search within (e.g., /home/nitro/Documents). Use absolute paths for reliable matching.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 20)",
                        "default": 20,
                    },
                    "include_preview": {
                        "type": "boolean",
                        "description": "Include content preview/abstract in results (default: true)",
                        "default": True,
                    },
                },
                "required": ["query", "directory"],
            },
        ),
        Tool(
            name="get_document_content",
            description="""Retrieve the full content of a document by its file URL.
            Use this after a search to get the complete text of a specific document.
            For PDF documents, text is extracted and condensed to save tokens.
            Optionally search for specific content and only return matching pages.
            Using the specific content search feature wherever possible is strongly recommended.
            """,
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "File URL from search results (file:///path/to/file)",
                    },
                    "search_string": {
                        "type": "string",
                        "description": "If provided, only content from pages/lines containing this string will be returned. Case-insensitive. For PDFs, filters pages; for text files, filters lines. Useful for narrowing down large documents.",
                    },
                    "use_regex": {
                        "type": "boolean",
                        "description": "If true, search_string is interpreted as a Python regex pattern (re.IGNORECASE flag enabled). If false, plain substring matching is used.",
                        "default": False,
                    },
                },
                "required": ["url"],
            },
        ),
        Tool(
            name="read_documents_batch",
            description="""Read the content of multiple documents by their file URLs.
            More efficient than calling get_document_content repeatedly.
            Each document's content is truncated to save tokens (50k chars for PDFs, 10k for text).
            Use search_string to filter all documents in the batch simultaneously
            — only content matching the filter will be returned for each document.
            """,
            inputSchema={
                "type": "object",
                "properties": {
                    "urls": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Array of file:// URLs from search results (max 10). Documents beyond 10 will be listed but not read.",
                    },
                    "search_string": {
                        "type": "string",
                        "description": "Optional: Only return content containing this string. Case-insensitive for plain text; regex mode available via use_regex.",
                    },
                    "use_regex": {
                        "type": "boolean",
                        "description": "If true, search_string is interpreted as a Python regex pattern (default: false)",
                        "default": False,
                    },
                },
                "required": ["urls"],
            },
        ),
        Tool(
            name="list_recent_files",
            description="""List recently modified files in the index.
            Useful for seeing what's been recently updated.
            """,
            inputSchema={
                "type": "object",
                "properties": {
                    "days": {
                        "type": "integer",
                        "description": "Number of days back to search (default: 7)",
                        "default": 7,
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results (default: 20)",
                        "default": 20,
                    },
                },
            },
        ),
        Tool(
            name="get_index_stats",
            description="""Get statistics about the Recoll index: total files, file type breakdown,
            and index age. Useful for understanding what the index contains.
            """,
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


def _get_index_stats() -> dict:
    """Get statistics about the Recoll index."""
    stats = {}

    # Total document count
    q_all = db.query()
    n_total = q_all.execute("*")
    stats["total_files"] = n_total

    # Count by mime type — sample first 10000 and count
    mime_counts: dict[str, int] = {}
    types_seen: dict[str, int] = {}
    q_mime = db.query()
    n_mime = q_mime.execute("*")
    for i in range(min(n_mime, 10000)):
        doc = q_mime.fetchone()
        mtype = doc.get("mimetype") or "unknown"
        # Group into broad categories
        if mtype.startswith("text/html") or mtype in ("text/htm", "text/xhtml"):
            cat = "html"
        elif mtype.startswith("text/"):
            cat = "text"
        elif mtype.startswith("image/"):
            cat = "image"
        elif mtype.startswith("audio/"):
            cat = "audio"
        elif mtype.startswith("video/"):
            cat = "video"
        elif mtype.startswith("application/pdf"):
            cat = "pdf"
        elif "python" in mtype or mtype == "text/x-python":
            cat = "code"
        elif "javascript" in mtype or "js" in mtype:
            cat = "code"
        elif "markdown" in mtype:
            cat = "markdown"
        elif "json" in mtype:
            cat = "json"
        elif "xml" in mtype:
            cat = "xml"
        else:
            cat = "other"
        types_seen[cat] = types_seen.get(cat, 0) + 1
        mime_counts[mtype] = mime_counts.get(mtype, 0) + 1

    stats["file_types"] = dict(sorted(types_seen.items(), key=lambda x: -x[1]))

    # Check oldest and newest file in index
    try:
        q_oldest = db.query()
        q_oldest.sortby(field="mtime", ascending=True)
        n_old = q_oldest.execute("*")
        if n_old > 0:
            oldest = q_oldest.fetchone()
            newest_q = db.query()
            newest_q.sortby(field="mtime", ascending=False)
            newest_q.execute("*")
            newest = newest_q.fetchone()
            stats["index_date_range"] = {
                "oldest_file": oldest.filename,
                "oldest_mtime": oldest.mtime,
                "newest_file": newest.filename,
                "newest_mtime": newest.mtime,
            }
    except Exception:
        pass

    # Top-level directories (sample first 5000)
    dir_counts: dict[str, int] = {}
    q_dirs = db.query()
    n_dirs = q_dirs.execute("*")
    for i in range(min(n_dirs, 5000)):
        doc = q_dirs.fetchone()
        url = doc.url
        if url.startswith("file://"):
            path = url[7:]
            parts = path.strip("/").split("/")
            if len(parts) >= 2:
                top_dir = parts[0] + "/" + parts[1]
                dir_counts[top_dir] = dir_counts.get(top_dir, 0) + 1

    stats["top_directories"] = dict(sorted(dir_counts.items(), key=lambda x: -x[1])[:15])

    return stats


def _get_documents_by_urls(urls: list[str], search_string: str | None = None, use_regex: bool = False) -> list[dict]:
    """Read multiple documents by URL. Shared by get_document_content and read_documents_batch."""
    results = []
    for url in urls:
        if url.startswith("file://"):
            filepath = url[7:]
        else:
            filepath = url

        if not os.path.isfile(filepath):
            results.append({
                "url": url,
                "error": f"File not found: {filepath}",
            })
            continue

        is_pdf = filepath.lower().endswith(".pdf")
        doc_result = {
            "url": url,
            "filepath": filepath,
            "filename": os.path.basename(filepath),
        }

        try:
            if is_pdf:
                if fitz is None:
                    doc_result["error"] = "PyMuPDF not installed"
                    results.append(doc_result)
                    continue

                pdf_doc = fitz.open(filepath)
                total_pages = len(pdf_doc)
                page_texts = []
                for page_num in range(total_pages):
                    page = pdf_doc.load_page(page_num)
                    text = page.get_text("text")
                    text = _condense_text(text)
                    if search_string:
                        if _search_on_page(text, search_string, use_regex):
                            page_texts.append(f"--- Page {page_num + 1} ---\n{text}")
                    else:
                        page_texts.append(f"--- Page {page_num + 1} ---\n{text}")
                pdf_doc.close()

                content = "\n\n".join(page_texts)
                max_chars = 50000
                truncated = len(content) > max_chars
                if truncated:
                    content = content[:max_chars]

                doc_result.update({
                    "type": "pdf",
                    "total_pages": total_pages,
                    "pages_returned": len(page_texts),
                    "content": content,
                    "truncated": truncated,
                })
            else:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    raw_content = f.read()
                content = _condense_text(raw_content)

                if search_string:
                    lines = content.split("\n")
                    matching_lines = [line for line in lines if _search_on_page(line, search_string, use_regex)]
                    content = "\n".join(matching_lines)

                max_chars = 10000
                truncated = len(content) > max_chars
                if truncated:
                    content = content[:max_chars]

                doc_result.update({
                    "type": "text",
                    "content": content,
                    "truncated": truncated,
                })
        except Exception as e:
            doc_result["error"] = str(e)

        results.append(doc_result)

    return results

@server.call_tool()
async def handle_call_tool(name: str, arguments: dict) -> Sequence[TextContent]:
    """Handle tool calls for Recoll searches."""

    if db is None:
        return [TextContent(
            type="text",
            text="Error: Recoll database not available. Check configuration."
        )]

    try:
        if name == "search_filesystem":
            query_str = arguments["query"]
            max_results = arguments.get("max_results", 20)
            include_preview = arguments.get("include_preview", True)
            sort_by = arguments.get("sort_by", "relevance")

            query = db.query()
            if sort_by == "date_desc":
                query.sortby(field="mtime", ascending=False)
            elif sort_by == "date_asc":
                query.sortby(field="mtime", ascending=True)
            nres = query.execute(query_str)

            results = []
            for i in range(min(max_results, nres)):
                doc = query.fetchone()
                results.append(format_doc_result(doc, include_preview))

            return [TextContent(
                type="text",
                text=json.dumps({
                    "query": query_str,
                    "total_results": nres,
                    "returned_results": len(results),
                    "results": results
                }, indent=2)
            )]

        elif name == "search_advanced":
            query_str = arguments["query"]
            max_results = arguments.get("max_results", 20)
            start_date = arguments.get("start_date")
            end_date = arguments.get("end_date")
            filetype = arguments.get("filetype", "")

            # Build filter string
            filter_parts = []
            if start_date or end_date:
                date_part = f"date:{start_date or ''}/{end_date or ''}"
                filter_parts.append(date_part)
            if filetype:
                filter_parts.append(f"mime:{filetype}")

            full_query = query_str
            if filter_parts:
                full_query += " " + " ".join(filter_parts)
            query = db.query()
            nres = query.execute(full_query)

            results = []
            for i in range(min(max_results, nres)):
                doc = query.fetchone()
                results.append(format_doc_result(doc))

            return [TextContent(
                type="text",
                text=json.dumps({
                    "query": full_query,
                    "total_results": nres,
                    "returned_results": len(results),
                    "results": results
                }, indent=2)
            )]

        elif name == "get_document_content":
            url = arguments["url"]
            search_string = arguments.get("search_string")
            use_regex = arguments.get("use_regex", False)

            docs = _get_documents_by_urls([url], search_string, use_regex)
            if not docs:
                return [TextContent(type="text", text=json.dumps({"error": "No document found"}, indent=2))]

            # _get_documents_by_urls returns a list; unwrap the single result
            doc_data = docs[0]
            if doc_data.get("error"):
                return [TextContent(
                    type="text",
                    text=json.dumps(doc_data, indent=2)
                )]

            return [TextContent(
                type="text",
                text=json.dumps(doc_data, indent=2)
            )]

        elif name == "search_by_directory":
            query_str = arguments["query"]
            directory = arguments["directory"]
            max_results = arguments.get("max_results", 20)
            include_preview = arguments.get("include_preview", True)

            # Normalize directory path — ensure it doesn't have trailing slash
            dir_norm = directory.rstrip("/")
            dir_url_prefix = "file://" + dir_norm

            query = db.query()
            nres = query.execute(query_str)

            results = []
            for i in range(nres):
                if len(results) >= max_results:
                    break
                doc = query.fetchone()
                doc_url = doc.url
                if doc_url.startswith(dir_url_prefix):
                    results.append(format_doc_result(doc, include_preview))

            return [TextContent(
                type="text",
                text=json.dumps({
                    "query": query_str,
                    "directory": directory,
                    "total_matching": nres,
                    "filtered_to_directory": len(results),
                    "results": results,
                }, indent=2)
            )]

        elif name == "read_documents_batch":
            urls = arguments["urls"]
            search_string = arguments.get("search_string")
            use_regex = arguments.get("use_regex", False)

            if len(urls) > 10:
                skipped = len(urls) - 10
                urls = urls[:10]
            else:
                skipped = 0

            docs = _get_documents_by_urls(urls, search_string, use_regex)

            return [TextContent(
                type="text",
                text=json.dumps({
                    "requested_count": len(urls) + skipped,
                    "returned_count": len(docs),
                    "skipped_count": skipped,
                    "documents": docs,
                }, indent=2)
            )]

        elif name == "list_recent_files":
            days = arguments.get("days", 7)
            max_results = arguments.get("max_results", 20)

            # Search for files modified in last N days
            query = db.query()
            nres = query.execute(f"date:{days}d/")

            results = []
            for i in range(min(max_results, nres)):
                doc = query.fetchone()
                results.append(format_doc_result(doc))

            return [TextContent(
                type="text",
                text=json.dumps({
                    "days": days,
                    "total_results": nres,
                    "returned_results": len(results),
                    "results": results
                }, indent=2)
            )]

        elif name == "get_index_stats":
            stats = _get_index_stats()
            return [TextContent(
                type="text",
                text=json.dumps(stats, indent=2)
            )]

        else:
            return [TextContent(
                type="text",
                text=f"Unknown tool: {name}"
            )]

    except Exception as e:
        return [TextContent(
            type="text",
            text=f"Error executing search: {str(e)}"
        )]


async def main():
    """Run the Recoll MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="recoll-search",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())
