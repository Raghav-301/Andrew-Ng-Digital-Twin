import React, { useState } from 'react';
import { ExternalLink, ChevronDown, ChevronUp, FileText, Newspaper, Table as TableIcon } from 'lucide-react';
import { GroundedChunk } from '@/lib/types';

interface CitationCardProps {
  chunk: GroundedChunk;
  index: number;
}

export const CitationCard: React.FC<CitationCardProps> = ({ chunk, index }) => {
  const [isExpanded, setIsExpanded] = useState(false);
  const isPaper = chunk.doc_type === 'paper';

  return (
    <div className="glass-panel rounded-xl p-4 my-3 text-sm text-slate-200 border border-slate-700/60 shadow-lg hover:border-slate-600 transition-all">
      {/* Header Badge & Title */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
            [{index + 1}] Citation
          </span>
          <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium ${
            isPaper 
              ? 'bg-indigo-500/15 text-indigo-300 border border-indigo-500/30' 
              : 'bg-teal-500/15 text-teal-300 border border-teal-500/30'
          }`}>
            {isPaper ? <FileText className="w-3 h-3" /> : <Newspaper className="w-3 h-3" />}
            {isPaper ? 'Research Paper' : 'The Batch Letter'}
          </span>
          {chunk.page_number && (
            <span className="text-xs text-slate-400">Page {chunk.page_number}</span>
          )}
        </div>

        {chunk.source_url && (
          <a
            href={chunk.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs text-emerald-400 hover:text-emerald-300 hover:underline shrink-0"
          >
            <span>View Source</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        )}
      </div>

      {/* Publication Title */}
      <h4 className="font-semibold text-slate-100 mt-2 text-base leading-snug">
        {chunk.title}
      </h4>

      {chunk.heading && (
        <p className="text-xs text-slate-400 mt-0.5 italic">
          Section: {chunk.heading}
        </p>
      )}

      {/* Quoted Excerpt */}
      <div className="mt-2.5 p-3 rounded-lg bg-slate-900/60 border border-slate-800 text-slate-300 font-mono text-xs leading-relaxed">
        <p className={isExpanded ? '' : 'line-clamp-3'}>
          "{chunk.content}"
        </p>
      </div>

      {/* Table Render (if present) */}
      {chunk.table_json && (
        <div className="mt-3 p-2 rounded bg-slate-950/80 border border-slate-800 overflow-x-auto text-xs">
          <div className="flex items-center gap-1.5 text-xs text-emerald-400 font-medium mb-1.5">
            <TableIcon className="w-3.5 h-3.5" />
            <span>Structured Data Table</span>
          </div>
          <pre className="text-[11px] text-slate-400">
            {JSON.stringify(chunk.table_json, null, 2)}
          </pre>
        </div>
      )}

      {/* Expand/Collapse Button */}
      <div className="mt-2 flex justify-end">
        <button
          onClick={() => setIsExpanded(!isExpanded)}
          className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200 transition-colors"
        >
          {isExpanded ? (
            <>
              <span>Collapse</span>
              <ChevronUp className="w-3.5 h-3.5" />
            </>
          ) : (
            <>
              <span>Expand Surrounding Passage</span>
              <ChevronDown className="w-3.5 h-3.5" />
            </>
          )}
        </button>
      </div>
    </div>
  );
};

